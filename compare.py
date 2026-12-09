"""Builds the comparison table for your report: ConvNeXt vs Swin vs Fusion vs base paper."""
import json, os
import pandas as pd
import config as C

rows = []
for a in ["convnext", "swin", "fusion"]:
    p = os.path.join(C.OUT_DIR, f"metrics_{a}.json")
    if os.path.exists(p):
        m = json.load(open(p))
        rows.append({"Model": {"convnext": "ConvNeXt-Tiny", "swin": "Swin-Tiny", "fusion": "ConvNeXt + Swin (Proposed)"}[a],
                     **{k.capitalize(): round(m[k] * 100, 2) for k in ["accuracy", "precision", "recall", "f1"]}})
rows.append({"Model": "DLCVM-MBFDC (Base paper, AEJ 2025)", "Accuracy": 97.85, "Precision": 97.89, "Recall": 97.85, "F1": 97.85})
df = pd.DataFrame(rows); print(df.to_string(index=False))
df.to_csv(os.path.join(C.OUT_DIR, "comparison.csv"), index=False)
