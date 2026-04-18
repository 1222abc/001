import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.ablation_runner import run_ablation
from experiments.configs import config_ablation_no_self_attention_fusion as exp_cfg


if __name__ == "__main__":
    run_ablation(exp_cfg)

