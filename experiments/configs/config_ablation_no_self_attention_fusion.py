from experiments.configs.config_ablation_base import *

EXPERIMENT_NAME = "ablation_w_o_self_attention_fusion"
ABLATION_NAME = "w/o Self-Attention Fusion"
DESCRIPTION = "Replace the attention-based global model with a direct CLIP feature concatenation MLP."

LOG_DIR = "./results_ablation/w_o_self_attention_fusion/logs"
CHECKPOINT_DIR = "./results_ablation/w_o_self_attention_fusion/checkpoints"

GLOBAL_MODEL_VARIANT = "no_attention"

