"""
app.py — Dog Emotion Recognition Web App
─────────────────────────────────────────
Usage:
    streamlit run app.py -- --checkpoint ./checkpoints/best_model.pt
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import streamlit as st
from PIL import Image

from model import DogEmotionModel
from utils import get_inference_transform


# ── Emotion metadata ──────────────────────────────────────────────────────────

EMOTION_META = {
    "happy":   {"emoji": "😄", "color": "#FFD700", "desc": "Tail wagging, bright eyes, relaxed body"},
    "sad":     {"emoji": "😢", "color": "#6495ED", "desc": "Drooping ears, low tail, slow movement"},
    "angry":   {"emoji": "😠", "color": "#FF4500", "desc": "Bared teeth, stiff body, growling posture"},
    "relaxed": {"emoji": "😌", "color": "#90EE90", "desc": "Soft eyes, loose body, calm breathing"},
}


# ── Model loader (cached) ─────────────────────────────────────────────────────

@st.cache_resource
def load_model_cached(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    classes = ckpt.get("classes", list(ckpt.get("class_to_idx", {}).keys()))
    model = DogEmotionModel(num_classes=len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes, device


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(model, image: Image.Image, classes, device):
    transform = get_inference_transform()
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0].cpu()
    pred_idx  = probs.argmax().item()
    pred_label = classes[pred_idx]
    return pred_label, {classes[i]: float(probs[i]) for i in range(len(classes))}


# ── UI ────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="🐶 Dog Emotion Detector",
        page_icon="🐶",
        layout="centered",
    )

    # ── Sidebar — config ──────────────────────────────────────────────────────
    st.sidebar.title("⚙️ Settings")
    checkpoint_path = st.sidebar.text_input(
        "Checkpoint path",
        value="./checkpoints/best_model.pt",
    )
    confidence_threshold = st.sidebar.slider(
        "Confidence threshold", 0.0, 1.0, 0.5, 0.05,
        help="Below this, show a 'low confidence' warning"
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model:** EfficientNet-B0")
    st.sidebar.markdown("**Emotions:** Happy · Sad · Angry · Relaxed")

    # ── Header ────────────────────────────────────────────────────────────────
    st.title("🐶 Dog Emotion Detector")
    st.markdown("Upload a photo of your dog and the model will predict their emotion!")

    # ── Load model ────────────────────────────────────────────────────────────
    if not Path(checkpoint_path).exists():
        st.warning(
            f"⚠️ No checkpoint found at `{checkpoint_path}`. "
            "Train the model first with `python train.py`, then reload this page."
        )
        st.stop()

    with st.spinner("Loading model…"):
        model, classes, device = load_model_cached(checkpoint_path)
    st.success(f"✅ Model loaded  |  Device: **{device}**  |  Classes: **{', '.join(classes)}**")

    # ── Upload ────────────────────────────────────────────────────────────────
    uploaded = st.file_uploader(
        "Choose a dog image", type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded image", use_column_width=True)

        with col2:
            with st.spinner("Analysing…"):
                pred_label, probs = predict(model, image, classes, device)

            meta = EMOTION_META.get(pred_label, {"emoji": "🐶", "color": "#ccc", "desc": ""})
            top_conf = probs[pred_label]

            # Result card
            st.markdown(
                f"""
                <div style="
                    background:{meta['color']}22;
                    border:2px solid {meta['color']};
                    border-radius:12px;
                    padding:20px;
                    text-align:center;
                ">
                    <div style="font-size:60px">{meta['emoji']}</div>
                    <div style="font-size:28px;font-weight:bold;text-transform:capitalize">
                        {pred_label}
                    </div>
                    <div style="color:#555;font-size:14px;margin-top:6px">
                        {meta['desc']}
                    </div>
                    <div style="margin-top:12px;font-size:18px">
                        Confidence: <b>{top_conf*100:.1f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if top_conf < confidence_threshold:
                st.warning("⚠️ Low confidence — the model is unsure about this image.")

        # ── Probability bars ──────────────────────────────────────────────────
        st.markdown("### 📊 Probability Breakdown")
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        for label, prob in sorted_probs:
            m = EMOTION_META.get(label, {"emoji": "🐶", "color": "#888"})
            bar_color = m["color"]
            bar_pct   = prob * 100
            st.markdown(
                f"""
                <div style="margin-bottom:8px">
                    <div style="display:flex;justify-content:space-between;margin-bottom:2px">
                        <span>{m['emoji']} <b style="text-transform:capitalize">{label}</b></span>
                        <span>{bar_pct:.1f}%</span>
                    </div>
                    <div style="background:#eee;border-radius:8px;height:16px;overflow:hidden">
                        <div style="background:{bar_color};width:{bar_pct}%;height:100%;border-radius:8px;transition:width 0.3s"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Batch mode ────────────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📂 Batch Predict (multiple images)"):
        batch_files = st.file_uploader(
            "Upload multiple images", type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True, key="batch"
        )
        if batch_files:
            results = []
            for f in batch_files:
                img = Image.open(f).convert("RGB")
                label, probs_b = predict(model, img, classes, device)
                results.append({
                    "filename": f.name,
                    "emotion":  label,
                    "confidence": f"{probs_b[label]*100:.1f}%",
                    **{c: f"{p*100:.1f}%" for c, p in probs_b.items()},
                })

            import pandas as pd
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)

            csv = df.to_csv(index=False).encode()
            st.download_button("⬇️ Download CSV", csv, "dog_emotions.csv", "text/csv")


if __name__ == "__main__":
    main()
