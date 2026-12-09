import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import config as C

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((C.IMG_SIZE, C.IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize((C.IMG_SIZE, C.IMG_SIZE)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def loaders(root=C.PROCESSED_DIR, bs=C.BATCH_SIZE, workers=2):
    ds = {s: datasets.ImageFolder(f"{root}/{s}", train_tf if s == "train" else eval_tf)
          for s in ("train", "val", "test")}
    return ({s: DataLoader(d, batch_size=bs, shuffle=(s == "train"), num_workers=workers, pin_memory=True)
             for s, d in ds.items()}, ds["train"].classes)
