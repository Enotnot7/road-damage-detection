import os
import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

# Path absolut ke folder tempat app.py ini berada.
# Ini penting supaya "best.pt" selalu ketemu, walau app.py
# ada di dalam subfolder repo (bukan di root).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Deteksi & Segmentasi Kerusakan Jalan (YOLOv11-Seg)",
    page_icon="🛣️",
    layout="wide",
)

# =========================================================
# MODUL KLASIFIKASI TINGKAT KEPARAHAN (Rule-Based)
# Sama persis dengan cell 14 di notebook Colab
# =========================================================
SEVERITY_THRESHOLDS = {
    "pothole": {"ringan": 0.5, "sedang": 2.0},
    "crack": {"ringan": 0.3, "sedang": 1.5},
    "default": {"ringan": 0.5, "sedang": 2.0},
}

SEVERITY_COLORS = {
    "Ringan": (76, 175, 80),
    "Sedang": (255, 193, 7),
    "Berat": (244, 67, 54),
}


def mask_area_percent(mask, image_shape):
    total_pixels = image_shape[0] * image_shape[1]
    mask_pixels = int(np.sum(mask > 0))
    return (mask_pixels / total_pixels) * 100.0


def classify_severity(area_percent, damage_class="default"):
    key = damage_class.lower() if damage_class.lower() in SEVERITY_THRESHOLDS else "default"
    th = SEVERITY_THRESHOLDS[key]
    if area_percent < th["ringan"]:
        return "Ringan"
    elif area_percent < th["sedang"]:
        return "Sedang"
    else:
        return "Berat"


def summarize_detections(detections):
    if not detections:
        return {
            "total_instance": 0,
            "per_class": {},
            "per_severity": {"Ringan": 0, "Sedang": 0, "Berat": 0},
            "severity_keseluruhan": "Tidak ada kerusakan terdeteksi",
        }
    severity_rank = {"Ringan": 1, "Sedang": 2, "Berat": 3}
    per_class, per_severity, worst = {}, {"Ringan": 0, "Sedang": 0, "Berat": 0}, "Ringan"
    for d in detections:
        per_class[d["class"]] = per_class.get(d["class"], 0) + 1
        per_severity[d["severity"]] += 1
        if severity_rank[d["severity"]] > severity_rank[worst]:
            worst = d["severity"]
    return {
        "total_instance": len(detections),
        "per_class": per_class,
        "per_severity": per_severity,
        "severity_keseluruhan": worst,
    }


# =========================================================
# LOAD MODEL (di-cache biar tidak di-reload tiap interaksi)
# =========================================================
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


model = load_model()
CLASS_NAMES = model.names


# =========================================================
# FUNGSI UTAMA: DETEKSI + OVERLAY MASK + SEVERITY
# =========================================================
def process_image(image, conf_threshold):
    # Pastikan gambar RGB (buang alpha channel kalau ada, PNG transparan dsb.)
    if image.shape[-1] == 4:
        image = image[:, :, :3]

    h, w = image.shape[:2]
    results = model.predict(image, conf=conf_threshold, verbose=False)[0]
    overlay = image.copy()
    detections = []

    if results.masks is not None:
        masks = results.masks.data.cpu().numpy()
        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)

        for i in range(len(masks)):
            mask_resized = cv2.resize(masks[i], (w, h))
            damage_class = CLASS_NAMES[cls_ids[i]]
            area_pct = mask_area_percent(mask_resized, (h, w))
            severity = classify_severity(area_pct, damage_class)
            color = SEVERITY_COLORS[severity]

            colored_mask = np.zeros_like(overlay)
            colored_mask[mask_resized > 0.5] = color
            overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.45, 0)

            x1, y1, x2, y2 = boxes[i].astype(int)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{damage_class} | {severity} | {area_pct:.2f}% | {confs[i]:.2f}"
            cv2.putText(
                overlay, label, (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
            )

            detections.append({
                "class": damage_class,
                "area_percent": round(area_pct, 2),
                "severity": severity,
                "confidence": round(float(confs[i]), 2),
            })

    summary = summarize_detections(detections)
    return overlay, summary, detections


# =========================================================
# UI STREAMLIT
# =========================================================
st.title("🛣️ Deteksi & Segmentasi Kerusakan Jalan (YOLOv11-Seg)")
st.caption("Upload gambar jalan untuk mendeteksi kerusakan (pothole/crack) beserta tingkat keparahannya.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload Gambar Jalan")
    uploaded_file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"])
    conf_threshold = st.slider("Confidence Threshold", min_value=0.1, max_value=0.9, value=0.25, step=0.01)
    run_button = st.button("🔍 Deteksi & Analisis", type="primary", use_container_width=True)

with col2:
    st.subheader("Hasil Deteksi + Mask + Severity")
    result_placeholder = st.empty()

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(pil_image)

    with col1:
        st.image(pil_image, caption="Gambar Asli", use_container_width=True)

    if run_button:
        with st.spinner("Memproses deteksi..."):
            overlay, summary, detections = process_image(image_np, conf_threshold)

        with col2:
            st.image(overlay, caption="Hasil Deteksi", use_container_width=True)

        st.markdown("---")

        if summary["total_instance"] == 0:
            st.info("Tidak ada kerusakan terdeteksi pada gambar ini.")
        else:
            st.markdown(
                f"**Total instance kerusakan terdeteksi:** {summary['total_instance']}  \n"
                f"**Tingkat keparahan keseluruhan:** {summary['severity_keseluruhan']}"
            )

            colA, colB = st.columns(2)
            with colA:
                st.markdown("**Rincian per kelas:**")
                for cls, count in summary["per_class"].items():
                    st.markdown(f"- {cls}: {count} instance")
            with colB:
                st.markdown("**Rincian per severity:**")
                for sev, count in summary["per_severity"].items():
                    st.markdown(f"- {sev}: {count} instance")

            st.markdown("**Detail Deteksi:**")
            st.dataframe(
                [
                    {
                        "Kelas": d["class"],
                        "Severity": d["severity"],
                        "Luas Area (%)": d["area_percent"],
                        "Confidence": d["confidence"],
                    }
                    for d in detections
                ],
                use_container_width=True,
            )
else:
    st.info("Silakan upload gambar jalan terlebih dahulu di panel kiri.")
