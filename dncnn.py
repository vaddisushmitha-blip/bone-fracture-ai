"""DnCNN: learns to remove noise from X-rays.
X-rays have no clean/noisy pairs, so we ADD Gaussian noise to training images
and teach the network to predict that noise (residual learning). Output = input - predicted noise.
Run:  python dncnn.py
"""
import glob, os, random
import cv2, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import config as C


class DnCNN(nn.Module):
    def __init__(self, depth=C.DNCNN_DEPTH, channels=64):
        super().__init__()
        layers = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                       nn.BatchNorm2d(channels), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(channels, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):                 # x: (B,1,H,W) in [0,1]
        return x - self.net(x)            # subtract predicted noise


class NoisyPatches(Dataset):
    def __init__(self, files, patch=64, per_image=4):
        self.files, self.patch, self.per_image = files, patch, per_image

    def __len__(self):
        return len(self.files) * self.per_image

    def __getitem__(self, i):
        img = cv2.imread(self.files[i // self.per_image], cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.zeros((C.IMG_SIZE, C.IMG_SIZE), np.uint8)
        img = cv2.resize(img, (C.IMG_SIZE, C.IMG_SIZE)).astype(np.float32) / 255.0
        y, x = random.randint(0, C.IMG_SIZE - self.patch), random.randint(0, C.IMG_SIZE - self.patch)
        clean = torch.from_numpy(img[y:y + self.patch, x:x + self.patch]).unsqueeze(0)
        noisy = (clean + torch.randn_like(clean) * C.DNCNN_NOISE_SIGMA).clamp(0, 1)
        return noisy, clean


def train():
    os.makedirs(C.OUT_DIR, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = [f for f in glob.glob(os.path.join(C.RAW_DATA_DIR, "train", "*", "*"))
             if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    print(f"DnCNN training on {len(files)} images, device={dev}")
    dl = DataLoader(NoisyPatches(files), batch_size=64, shuffle=True, num_workers=2)
    model = DnCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    loss_fn = nn.MSELoss()
    for ep in range(C.DNCNN_EPOCHS):
        model.train(); total = 0
        for noisy, clean in dl:
            noisy, clean = noisy.to(dev), clean.to(dev)
            loss = loss_fn(model(noisy), clean)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(noisy)
        mse = total / len(dl.dataset)
        print(f"epoch {ep+1}/{C.DNCNN_EPOCHS}  MSE={mse:.6f}  PSNR={10*np.log10(1/mse):.2f} dB")
    torch.save(model.state_dict(), C.DNCNN_WEIGHTS)
    print("saved", C.DNCNN_WEIGHTS)


def load_dncnn(device="cpu"):
    m = DnCNN()
    m.load_state_dict(torch.load(C.DNCNN_WEIGHTS, map_location=device))
    return m.to(device).eval()


if __name__ == "__main__":
    train()
