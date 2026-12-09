"""Central settings for the Bone Fracture Detection project (Team C13)."""
import os

# Folder that contains train/ val/ test/ (each with 'fractured' and 'not fractured' subfolders).
# Kaggle dataset: bmadushanirodrigo/fracture-multi-region-x-ray-data
RAW_DATA_DIR = os.environ.get(
    "RAW_DATA_DIR",
    "/kaggle/input/fracture-multi-region-x-ray-data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification",
)
PROCESSED_DIR = os.environ.get("PROCESSED_DIR", "data/processed")   # DnCNN + CLAHE output
OUT_DIR = os.environ.get("OUT_DIR", "outputs")                        # models, plots, metrics

IMG_SIZE = 224
CLASS_NAMES = ["fractured", "not fractured"]   # ImageFolder sorts folders alphabetically

# DnCNN
DNCNN_DEPTH = 10
DNCNN_NOISE_SIGMA = 15 / 255.0
DNCNN_EPOCHS = 5
DNCNN_WEIGHTS = os.path.join(OUT_DIR, "dncnn.pth")

# CLAHE
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)

# Classifier
CONVNEXT_NAME = "convnext_tiny"
SWIN_NAME = "swin_tiny_patch4_window7_224"
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4
WEIGHT_DECAY = 0.05
SEED = 42
