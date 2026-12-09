"""Train a model.  python train.py --arch fusion   (also: --arch convnext / --arch swin for comparison)"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn
import config as C
from dataset import loaders
from model import FusionNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="fusion", choices=["fusion", "convnext", "swin"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    a = ap.parse_args()
    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    os.makedirs(C.OUT_DIR, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dl, classes = loaders()
    print("classes:", classes, "| train:", len(dl["train"].dataset), "val:", len(dl["val"].dataset))
    model = FusionNet(a.arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    hist, best = [], 0.0
    for ep in range(a.epochs):
        t0 = time.time(); model.train(); tl = tc = n = 0
        for x, y in dl["train"]:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                out = model(x); loss = loss_fn(out, y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); n += len(y)
        sched.step()
        model.eval(); vl = vc = vn = 0
        with torch.no_grad():
            for x, y in dl["val"]:
                x, y = x.to(dev), y.to(dev)
                out = model(x); vl += loss_fn(out, y).item() * len(y)
                vc += (out.argmax(1) == y).sum().item(); vn += len(y)
        row = dict(epoch=ep + 1, train_loss=tl / n, train_acc=tc / n, val_loss=vl / vn, val_acc=vc / vn)
        hist.append(row)
        print(f"[{a.arch}] ep {ep+1}/{a.epochs} train_acc={row['train_acc']:.4f} val_acc={row['val_acc']:.4f} ({time.time()-t0:.0f}s)")
        if row["val_acc"] > best:
            best = row["val_acc"]
            torch.save({"state": model.state_dict(), "arch": a.arch, "classes": classes},
                       os.path.join(C.OUT_DIR, f"best_{a.arch}.pth"))
    json.dump(hist, open(os.path.join(C.OUT_DIR, f"history_{a.arch}.json"), "w"), indent=1)
    print("best val acc:", best)


if __name__ == "__main__":
    main()
