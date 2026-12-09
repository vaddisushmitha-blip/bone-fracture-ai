"""Test-set evaluation: accuracy, precision, recall, F1, confusion matrix, ROC, training curves.
python evaluate.py --arch fusion"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, seaborn as sns, torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
import config as C
from dataset import loaders
from model import FusionNet


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arch", default="fusion"); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(C.OUT_DIR, f"best_{a.arch}.pth"), map_location=dev)
    model = FusionNet(ck["arch"], pretrained=False).to(dev); model.load_state_dict(ck["state"]); model.eval()
    dl, classes = loaders()
    fi = classes.index("fractured")
    ys, ps, scores = [], [], []
    with torch.no_grad():
        for x, y in dl["test"]:
            pr = torch.softmax(model(x.to(dev)), 1).cpu()
            ys += y.tolist(); ps += pr.argmax(1).tolist(); scores += pr[:, fi].tolist()
    ys, ps = np.array(ys), np.array(ps)
    yt, yp = (ys == fi).astype(int), (ps == fi).astype(int)   # positive class = fractured
    m = dict(arch=a.arch, accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp),
             recall=recall_score(yt, yp), f1=f1_score(yt, yp), auc=roc_auc_score(yt, scores))
    print(json.dumps(m, indent=1)); print(classification_report(ys, ps, target_names=classes, digits=4))
    json.dump(m, open(os.path.join(C.OUT_DIR, f"metrics_{a.arch}.json"), "w"), indent=1)

    plt.figure(figsize=(4.5, 4))
    sns.heatmap(confusion_matrix(ys, ps), annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix ({a.arch})"); plt.tight_layout()
    plt.savefig(os.path.join(C.OUT_DIR, f"cm_{a.arch}.png"), dpi=200); plt.close()

    fpr, tpr, _ = roc_curve(yt, scores)
    plt.figure(figsize=(4.5, 4)); plt.plot(fpr, tpr, label=f"AUC = {m['auc']:.4f}"); plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title(f"ROC ({a.arch})"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(C.OUT_DIR, f"roc_{a.arch}.png"), dpi=200); plt.close()

    hp = os.path.join(C.OUT_DIR, f"history_{a.arch}.json")
    if os.path.exists(hp):
        h = json.load(open(hp)); e = [r["epoch"] for r in h]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ax[0].plot(e, [r["train_acc"] for r in h], label="train"); ax[0].plot(e, [r["val_acc"] for r in h], label="val"); ax[0].set_title("Accuracy")
        ax[1].plot(e, [r["train_loss"] for r in h], label="train"); ax[1].plot(e, [r["val_loss"] for r in h], label="val"); ax[1].set_title("Loss")
        for x in ax: x.set_xlabel("Epoch"); x.legend()
        plt.tight_layout(); plt.savefig(os.path.join(C.OUT_DIR, f"curves_{a.arch}.png"), dpi=200); plt.close()
    print("plots saved in", C.OUT_DIR)


if __name__ == "__main__":
    main()
