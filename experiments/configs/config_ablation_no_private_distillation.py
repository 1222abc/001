from experiments.configs.config_ablation_base import *

EXPERIMENT_NAME = "ablation_w_o_private_distillation"
ABLATION_NAME = "w/o Private Distillation"
DESCRIPTION = "Disable teacher-guided distillation on private client data while keeping public-stage distillation."

LOG_DIR = "./results_ablation/w_o_private_distillation/logs"
CHECKPOINT_DIR = "./results_ablation/w_o_private_distillation/checkpoints"

USE_PRIVATE_DISTILLATION = False
PRIVATE_LOGIT_DISTILL_WEIGHT = 0.0
PRIVATE_ALIGN_WEIGHT = 0.0

