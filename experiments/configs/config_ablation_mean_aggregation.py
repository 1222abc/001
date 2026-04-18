from experiments.configs.config_ablation_base import *

EXPERIMENT_NAME = "ablation_mean_aggregation"
ABLATION_NAME = "Mean Aggregation Instead of Robust Aggregation"
DESCRIPTION = "Replace robust median soft-weighting with plain mean aggregation for client logits."

LOG_DIR = "./results_ablation/mean_aggregation/logs"
CHECKPOINT_DIR = "./results_ablation/mean_aggregation/checkpoints"

AGGREGATION_MODE = "mean"

