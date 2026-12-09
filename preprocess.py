"""Preprocessing pipeline: grayscale -> resize -> normalize -> DnCNN denoise -> CLAHE.
Saves cleaned images to PROCESSED_DIR so training is fast.
Run (after dncnn.py):  python preprocess.py
"""
import glob, os
import cv2, numpy as np, torch
import config as C

_clahe = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_GRID)


def preprocess_image(gray_uint8, dncnn=None, device="cpu"):
    """gray_uint8: HxW uint8. Returns dict of every stage (for the report) and final uint8 image."""
    resized = cv2.resize(gray_uint8, (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_AREA)
    norm = resized.astype(np.float32) / 255.0
    if dncnn is not None:
        with torch.no_grad():
            t = torch.from_numpy(norm)[None, None].to(device)
            denoised = dncnn(t).clamp(0, 1)[0, 0].cpu().numpy()
    else:
        denoised = norm
    den_u8 = (denoised * 255).astype(np.uint8)
    enhanced = _clahe.apply(den_u8)
    return {"resized": resized, "denoised": den_u8, "enhanced": enhanced}


def run():
    from dncnn import load_dncnn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dncnn = load_dncnn(dev)
    files = [f for f in glob.glob(os.path.join(C.RAW_DATA_DIR, "*", "*", "*"))
             if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    bad = 0
    for i, f in enumerate(files):
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            bad += 1; continue
        out = preprocess_image(img, dncnn, dev)["enhanced"]
        rel = os.path.relpath(f, C.RAW_DATA_DIR)
        dst = os.path.join(C.PROCESSED_DIR, os.path.splitext(rel)[0] + ".png")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cv2.imwrite(dst, out)
        if i % 500 == 0:
            print(f"{i}/{len(files)}")
    print(f"done: {len(files)-bad} images, {bad} unreadable skipped -> {C.PROCESSED_DIR}")


if __name__ == "__main__":
    run()
