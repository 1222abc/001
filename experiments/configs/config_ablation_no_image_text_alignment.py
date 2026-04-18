from experiments.configs.config_ablation_base import *

EXPERIMENT_NAME = "ablation_w_o_image_text_alignment"
ABLATION_NAME = "w/o Image-Text Alignment"
DESCRIPTION = "Remove image-text alignment loss from both public and private stages."

LOG_DIR = "./results_ablation/w_o_image_text_alignment/logs"
CHECKPOINT_DIR = "./results_ablation/w_o_image_text_alignment/checkpoints"

PUBLIC_ALIGN_WEIGHT = 0.0
PRIVATE_ALIGN_WEIGHT = 0.0

