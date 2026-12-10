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
from xray_check import looks_like_xray

st.set_page_config(page_title="Bone Fracture Detection", layout="wide")


@st.cache_resource
def load_models():
    ck = torch.load(f"{C.OUT_DIR}/best_fusion.pth", map_location="cpu")
    m = FusionNet(ck["arch"], pretrained=False); m.load_state_dict(ck["state"]); m.eval()
    return load_dncnn("cpu"), m, ck["classes"]


st.title("Multi-Region Bone Fracture Detection")
st.caption("Research prototype by Team C13. Not a medical diagnosis.")
region = st.selectbox("Bone region (optional)", ["Not specified", "Hand", "Finger", "Wrist", "Arm", "Leg", "Foot"])
up = st.file_uploader("Upload an X-ray image", type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "avif", "jfif"])

if up:
    dncnn, model, classes = load_models()
    try:
        pil = Image.open(up); pil.load()
    except Exception:
        st.error("This image could not be opened. Please save it as PNG or JPG and upload again.")
        st.stop()
    ok, why = looks_like_xray(pil)
    if not ok:
        st.image(pil, caption="Uploaded image", width=300)
        st.error(f"INVALID IMAGE: {why} Please upload a bone X-ray.")
        st.stop()
    gray = np.array(pil.convert("L"))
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
