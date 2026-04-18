from experiments.configs.config_ablation_base import *

EXPERIMENT_NAME = "ablation_w_o_reverse_learning"
ABLATION_NAME = "w/o Reverse Learning"
DESCRIPTION = "Disable client-to-global absorption loss by setting server beta to 0.0."

LOG_DIR = "./results_ablation/w_o_reverse_learning/logs"
CHECKPOINT_DIR = "./results_ablation/w_o_reverse_learning/checkpoints"

SERVER_BETA = 0.0

