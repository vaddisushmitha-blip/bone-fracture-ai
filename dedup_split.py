"""Fix data leakage: the Kaggle dataset has the SAME images in train and test.
This script pools train+val+test, finds exact copies (MD5) and flipped/rotated copies
(perceptual hash over 8 flips/rotations), keeps each group of copies inside ONE split,
removes exact duplicates and images whose copies carry both labels,
then makes a new 80/10/10 split (same class balance).
Run:  python dedup_split.py   -> writes DEDUP_DIR/{train,val,test}/{class}/...
"""
import glob, hashlib, json, os, random
from collections import defaultdict
import numpy as np
from PIL import Image
import config as C

SRC = C.RAW_DATA_DIR
DST = os.environ.get("DEDUP_DIR", "data/dedup")
RATIOS = (0.8, 0.1, 0.1)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def dhash_all_views(p):
    im = Image.open(p).convert("L")
    keys = []
    for k in range(4):
        r = im.rotate(90 * k, expand=True)
        for v in (r, r.transpose(Image.FLIP_LEFT_RIGHT)):
            a = np.asarray(v.resize((9, 8)), dtype=np.int16)
            keys.append(np.packbits((a[:, 1:] > a[:, :-1]).flatten()).tobytes().hex())
    return min(keys)   # same value for an image and its flips/90-degree rotations


class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def main():
    files = sorted(f for f in glob.glob(os.path.join(SRC, "*", "*", "*"))
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    labels, md5s, dh, ok = [], [], [], []
    for i, f in enumerate(files):
        try:
            d = dhash_all_views(f)
        except Exception:
            continue                      # unreadable image
        ok.append(f); labels.append(os.path.basename(os.path.dirname(f)))
        md5s.append(md5(f)); dh.append(d)
        if i % 2000 == 0:
            print(f"hashing {i}/{len(files)}")
    files = ok
    n = len(files)
    dsu = DSU(n)
    for key in (md5s, dh):
        first = {}
        for i, k in enumerate(key):
            if k in first: dsu.union(i, first[k])
            else: first[k] = i
    groups = defaultdict(list)
    for i in range(n):
        groups[dsu.find(i)].append(i)

    kept, conflict_imgs, exact_dupes = [], 0, 0
    for g in groups.values():
        labs = {labels[i] for i in g}
        if len(labs) > 1:                 # same picture labelled fractured AND not fractured
            conflict_imgs += len(g); continue
        seen, members = set(), []
        for i in g:
            if md5s[i] in seen: exact_dupes += 1; continue
            seen.add(md5s[i]); members.append(i)
        kept.append((labs.pop(), members))

    rng = random.Random(C.SEED)
    split_of = {}
    for cls in sorted({c for c, _ in kept}):
        gs = [m for c, m in kept if c == cls]
        rng.shuffle(gs)
        total = sum(len(m) for m in gs); run = 0
        for m in gs:
            frac = run / total
            s = "train" if frac < RATIOS[0] else ("val" if frac < RATIOS[0] + RATIOS[1] else "test")
            for i in m: split_of[i] = s
            run += len(m)

    counts = defaultdict(int)
    for i, s in split_of.items():
        f = files[i]
        dst = os.path.join(DST, s, labels[i], f"{i:05d}_{os.path.basename(f)}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst): os.symlink(os.path.abspath(f), dst)
        counts[f"{s}/{labels[i]}"] += 1

    report = {"original_images": len(ok), "exact_duplicates_removed": exact_dupes,
              "conflicting_label_images_removed": conflict_imgs,
              "duplicate_groups": sum(1 for _, m in kept if len(m) > 1),
              "final_images": len(split_of), "split_counts": dict(sorted(counts.items()))}
    os.makedirs(C.OUT_DIR, exist_ok=True)
    json.dump(report, open(os.path.join(C.OUT_DIR, "dedup_report.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))
    print("New leak-free dataset ->", os.path.abspath(DST))


if __name__ == "__main__":
    main()
