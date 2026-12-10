"""Streamlit web interface.  streamlit run app.py
Needs outputs/dncnn.pth and outputs/best_fusion.pth (download them from Kaggle after training)."""
import io
import cv2, numpy as np, streamlit as st, torch
from PIL import Image
import config as C
from dataset import eval_tf
from dncnn import load_dncnn
from model import FusionNet, gradcam, locate, overlay
from preprocess import preprocess_image

st.set_page_config(page_title="Bone Fracture Detection", layout="wide")


# Model files live on Google Drive (too big for GitHub). Paste the share links here.
DRIVE_LINKS = {
    "best_fusion.pth": "https://drive.google.com/file/d/1zgt3BIjOFJvYgMPAM7mCbjgkLFAHUBXA/view?usp=sharing",
}


@st.cache_resource
def download_weights():
    import os, gdown
    os.makedirs(C.OUT_DIR, exist_ok=True)
    for name, link in DRIVE_LINKS.items():
        path = os.path.join(C.OUT_DIR, name)
        if not os.path.exists(path):
            gdown.download(link, path, quiet=False)


@st.cache_resource
def load_models():
    download_weights()
    import os
    if os.path.exists("dncnn.pth"):          # small DnCNN file kept in the GitHub repo root
        C.DNCNN_WEIGHTS = "dncnn.pth"
    ck = torch.load(f"{C.OUT_DIR}/best_fusion.pth", map_location="cpu", weights_only=False, mmap=True)
    m = FusionNet(ck["arch"], pretrained=False); m.load_state_dict(ck["state"]); m.eval()
    classes = ck["classes"]
    del ck
    import gc; gc.collect()
    return load_dncnn("cpu"), m, classes


REGIONS = {"Hand": "a hand", "Finger": "fingers", "Wrist": "a wrist", "Forearm": "a forearm",
           "Elbow": "an elbow", "Shoulder": "a shoulder", "Hip / Pelvis": "a hip and pelvis", "Knee": "a knee",
           "Leg": "a lower leg", "Ankle": "an ankle", "Foot": "a foot", "Spine": "a spine", "Chest": "a chest"}


@st.cache_resource
def load_xray_checker():
    """CLIP model (open_clip ViT-B-32) used only to check: is this image an X-ray or not?"""
    import open_clip
    clip, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    xray = ["an x-ray image of human bones", "a medical radiograph of a hand",
            "a medical radiograph of a leg or foot", "an x-ray of a wrist or arm"]
    other = ["a black and white photo of a person", "a black and white photo of a street or landscape",
             "a photo of an object", "a screenshot or document with text", "a drawing or cartoon",
             "a colour photograph", "a photo of a hand", "a CT or MRI scan"]
    with torch.no_grad():
        t = clip.encode_text(tok(xray + other))
        t = t / t.norm(dim=-1, keepdim=True)
        r = clip.encode_text(tok([f"an x-ray of {d}" for d in REGIONS.values()]))
        r = r / r.norm(dim=-1, keepdim=True)
    # text part is not needed any more -> free its memory (free Streamlit plan has little RAM)
    for part in ("transformer", "token_embedding", "ln_final"):
        if hasattr(clip, part):
            delattr(clip, part)
    import gc; gc.collect()
    return clip, pre, t, len(xray), r


def looks_like_xray(rgb):
    """Returns (is_xray, xray_probability, region_name, region_probability)."""
    if rgb.astype(np.float32).std() < 15:          # blank / single-colour image
        return False, 0.0, None, 0.0
    clip, pre, t, n, r = load_xray_checker()
    with torch.no_grad():
        v = clip.encode_image(pre(Image.fromarray(rgb)).unsqueeze(0))
        v = v / v.norm(dim=-1, keepdim=True)
        p = (100 * v @ t.T).softmax(-1)[0]
        pr = (100 * v @ r.T).softmax(-1)[0]
    k = int(pr.argmax())
    return float(p[:n].sum()) >= 0.5, float(p[:n].sum()), list(REGIONS)[k], float(pr[k])


st.title("Multi-Region Bone Fracture Detection")
st.caption("Research prototype by Team C13. Not a medical diagnosis.")
region_choice = st.selectbox("Bone region", ["Auto-detect"] + list(REGIONS))
up = st.file_uploader("Upload an X-ray image", type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "avif", "jfif"])

if up:
    try:
        rgb = np.array(Image.open(up).convert("RGB"))
    except Exception:
        st.error("This image could not be opened. Please save it as PNG or JPG and upload again.")
        st.stop()
    ok, xp, auto_region, rp = looks_like_xray(rgb)
    if not ok:
        st.image(rgb, caption="Uploaded image", width=300)
        st.error("Invalid image: this does not look like an X-ray. Please upload a bone X-ray image.")
        st.stop()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dncnn, model, classes = load_models()
    if region_choice == "Auto-detect":
        region = f"{auto_region} (auto-detected, {rp*100:.0f}%" + (", low confidence)" if rp < 0.4 else ")")
    else:
        region = f"{region_choice} (selected by user)"
    stages = preprocess_image(gray, dncnn)
    x = eval_tf(Image.fromarray(stages["enhanced"])).unsqueeze(0)
    fi = classes.index("fractured")
    cam, idx, probs = gradcam(model, x, class_idx=fi)
    is_frac = probs[fi] >= 0.5
    conf = probs[fi] if is_frac else 1 - probs[fi]
    vis = overlay(stages["enhanced"], cam)
    box = locate(cam) if is_frac else None
    if box:
        x0, y0, w, h = box
        vis = cv2.rectangle(vis.copy(), (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 2)

    c = st.columns(4)
    c[0].image(stages["resized"], caption="Original (resized)")
    c[1].image(stages["denoised"], caption="DnCNN denoised")
    c[2].image(stages["enhanced"], caption="CLAHE enhanced")
    c[3].image(vis, caption="Grad-CAM + location")

    status = "FRACTURED" if is_frac else "NORMAL"
    (st.error if is_frac else st.success)(f"Result: {status}  |  Confidence: {conf*100:.2f}%")
    st.write(f"**Bone region:** {region}")
    if box:
        st.write(f"**Suspected fracture area (pixels, 224x224 image):** x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]}")

    report = (f"BONE FRACTURE ANALYSIS REPORT\n\nBone region: {region}\nResult: {status}\n"
              f"Confidence: {conf*100:.2f}%\nFracture probability: {probs[fi]*100:.2f}%\n"
              f"Suspected area: {box if box else 'N/A'}\n\nModel: ConvNeXt-Tiny + Swin-Tiny feature fusion\n"
              f"Preprocessing: Resize, Normalize, DnCNN, CLAHE\nExplainability: Grad-CAM\n\n"
              "Disclaimer: research prototype, not a substitute for a radiologist.\n")
    st.download_button("Download report", report, file_name="fracture_report.txt")
    buf = io.BytesIO(); Image.fromarray(vis).save(buf, "PNG")
    st.download_button("Download heatmap", buf.getvalue(), file_name="gradcam.png")
