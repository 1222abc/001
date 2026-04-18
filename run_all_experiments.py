#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
联邦多模态蒸馏实验 - 完整训练流程

执行顺序:
1. 主实验 (Ours) - 双向蒸馏
2. FedAvg 基线
3. FedProx 基线

结果保存目录:
- results/          (主实验)
- results_fedavg/   (FedAvg)
- results_fedprox/  (FedProx)
"""
import os
import sys
import subprocess
from datetime import datetime


def print_header(text):
    """打印标题"""
    print("\n" + "=" * 70)
    print(text.center(70))
    print("=" * 70 + "\n")


def print_section(text):
    """打印节标题"""
    print("\n" + "-" * 70)
    print(text)
    print("-" * 70)


def run_script(script_path, name):
    """运行 Python 脚本"""
    print_section(f"[运行] {name}")
    print(f"脚本路径：{script_path}")
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 检查脚本是否存在
    if not os.path.exists(script_path):
        print(f"[错误] 脚本不存在：{script_path}")
        return False

    # 运行脚本
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=os.environ.copy()
        )

        if result.returncode != 0:
            print(f"\n[错误] {name} 运行失败！退出码：{result.returncode}")
            return False

        print(f"\n[完成] {name} 训练完成")
        print(f"结束时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return True

    except FileNotFoundError as e:
        print(f"[错误] 无法执行脚本：{e}")
        return False
    except KeyboardInterrupt:
        print(f"\n[中断] 用户取消了 {name} 的运行")
        return False
    except Exception as e:
        print(f"[错误] 发生未知错误：{e}")
        return False


def main():
    """主函数"""
    print_header("联邦多模态蒸馏实验 - 完整训练流程")

    print("实验顺序:")
    print("  1. 主实验 (Ours) - 双向蒸馏")
    print("  2. FedAvg 基线")
    print("  3. FedProx 基线")
    print()
    print("结果保存目录:")
    print("  - results/          (主实验)")
    print("  - results_fedavg/   (FedAvg)")
    print("  - results_fedprox/  (FedProx)")
    print()
    print("=" * 70)

    # 获取脚本所在目录
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 定义实验列表
    experiments = [
        {
            "script": os.path.join(base_dir, "train_fed_server.py"),
            "name": "主实验 (Ours) - 双向蒸馏"
        },
        {
            "script": os.path.join(base_dir, "experiments", "scripts", "train_fedavg.py"),
            "name": "FedAvg 基线"
        },
        {
            "script": os.path.join(base_dir, "experiments", "scripts", "train_fedprox.py"),
            "name": "FedProx 基线"
        }
    ]

    # 运行实验
    start_time = datetime.now()
    print(f"总开始时间：{start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    failed_experiments = []

    for i, exp in enumerate(experiments, 1):
        print_header(f"[{i}/{len(experiments)}] {exp['name']}")

        success = run_script(exp["script"], exp["name"])

        if not success:
            failed_experiments.append(exp["name"])
            print(f"\n[警告] {exp['name']} 运行失败，继续下一个实验...")
        else:
            print(f"\n[成功] {exp['name']} 完成")

    # 总结
    end_time = datetime.now()
    duration = end_time - start_time

    print_header("所有实验完成")

    print(f"总开始时间：{start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总结束时间：{end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时：{duration}")
    print()

    if failed_experiments:
        print("[警告] 以下实验运行失败:")
        for name in failed_experiments:
            print(f"  - {name}")
        print()
        print("请检查错误信息后重新运行失败的实验。")
    else:
        print("[成功] 所有实验均完成!")

    print()
    print("结果查看:")
    print("  - 主实验：   results/")
    print("  - FedAvg:    results_fedavg/")
    print("  - FedProx:   results_fedprox/")
    print()
    print("TensorBoard 查看命令:")
    print("  tensorboard --logdir ./results;./results_fedavg;./results_fedprox")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
