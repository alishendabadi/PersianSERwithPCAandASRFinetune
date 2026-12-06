import torch
import transformers
import os
from utils.models import *
import sys

DATA_SET = "aut"
EPOCHS = 30

#RUNNING_ENV = "colab" if "google.colab" in sys.modules else "local" # Must be either "local" or "colab"
try:
    import google.colab  # noqa: F401  triggers the lazy import
    RUNNING_ENV = "colab"
except ImportError:
    RUNNING_ENV = "local"
    
PERSIAN_FT_CHECKPOINT = True #If True you must use a persian finetuned whisper model
CHECKPOINTS = (
    "../whisper-small"                          if not PERSIAN_FT_CHECKPOINT and RUNNING_ENV == "local" else
    "../whisper-small-persian-finetuned"                if PERSIAN_FT_CHECKPOINT     and RUNNING_ENV == "local" else
    "openai/whisper-small"                      if not PERSIAN_FT_CHECKPOINT and RUNNING_ENV == "colab" else
    "alishendi/whisper-small-persian-finetuned" if PERSIAN_FT_CHECKPOINT     and RUNNING_ENV == "colab" else
    None
)
# CHECKPOINTS = "../whisper-small"

ARCHITECTURE = QKVMultiheadPoolingSER
LOSS_FUNCTION_CLASS = torch.nn.CrossEntropyLoss

OPTIMIZING_CLASS = torch.optim.AdamW
LR = 1e-3

SCHEDULING_CLASS = transformers.get_cosine_schedule_with_warmup

LAYER = 12
REPRESENTATION_CONFIG = {"model": CHECKPOINTS,
                        "layer": LAYER,
                        "path": f"../features/{os.path.basename(CHECKPOINTS)}",
                        "data_set": DATA_SET}


MODEL_EMBEDDING_DIM = 512
TRAIN_BATCH_SIZE = 16
TEST_BATCH_SIZE = 16
NUMBER_OF_FOLDS = 10 if DATA_SET == "shemo" else 5
HEAD = 6
HIDDEN = 4
DROPOUT = 0.3
USE_PCA = True

# Floating-point precision for the model and all input tensors.
# torch.float32  — full precision (default, compatible everywhere)
# torch.float16  — half precision (faster on CUDA, lower VRAM; not recommended on CPU)
FLOATING_POINT = torch.float32
