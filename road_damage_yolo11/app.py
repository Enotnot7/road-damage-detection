import html
import io
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageOps
import folium
from fpdf import FPDF
import pandas as pd
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation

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
# Persentil 33 dan 66 luas area per kelas pada data training
# (severity_thresholds.json dari notebook tesRD)
# =========================================================
SEVERITY_THRESHOLDS = {
    "pothole": {"ringan": 0.573, "sedang": 2.32},
    "crack-long": {"ringan": 0.847, "sedang": 1.426},
    "crack-trans": {"ringan": 0.764, "sedang": 1.938},
    "crack-alligator": {"ringan": 14.941, "sedang": 27.847},
    "default": {"ringan": 1.01, "sedang": 3.53},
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
@st.cache_data(max_entries=20, show_spinner=False)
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
st.html("""
<style>
.block-container{max-width:1080px;padding-top:4rem}
.hero{position:relative;overflow:hidden;border-radius:28px;padding:3rem 3rem 5.5rem;color:#fff;
 background:radial-gradient(circle at 85% 10%,#3b4252 0,#171a21 60%)}
.hero h1{color:#fff;font-size:clamp(2rem,5vw,3.6rem);line-height:1.08;font-weight:800;padding:0;margin:0 0 1rem;max-width:15ch}
.hero p{color:#c9ced8;max-width:52ch;margin:0;font-size:1.05rem}
.road{position:absolute;left:0;right:0;bottom:0;height:56px;background:#0b0d11;border-top:3px solid #e5e7eb}
.road:after{content:"";position:absolute;left:0;right:0;top:24px;height:6px;
 background:repeating-linear-gradient(90deg,#FBBF24 0 48px,transparent 48px 80px);animation:jalan 1.6s linear infinite}
@keyframes jalan{to{background-position:-80px 0}}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem;margin:.5rem 0 1rem}
.card{border-radius:18px;padding:1.25rem;background:rgba(127,127,127,.09);border-top:5px solid var(--c,#F59E0B)}
.card b{display:block;font-size:1.15rem;margin-bottom:.25rem}
.card big{display:block;font-size:2.4rem;font-weight:800;color:var(--c,#F59E0B)}
[data-testid="stImage"] img,[data-testid="stCameraInput"] video{border-radius:18px}
[data-testid="stFileUploaderDropzone"]{padding:2.5rem 1.5rem;border:2px dashed #F59E0B;border-radius:18px}
@media (prefers-reduced-motion:reduce){.road:after{animation:none}}
</style>
<div class="hero">
<h1>Deteksi kerusakan jalan dari satu foto</h1>
<p>Model YOLOv11-Seg menandai area rusak, mengukur luasnya pada gambar, lalu menentukan tingkat keparahannya.</p>
<div class="road"></div>
</div>
""")


def kartu(isi):
    st.html('<div class="grid">' + "".join(
        f'<div class="card" style="--c:{warna}">{teks}</div>' for warna, teks in isi) + "</div>")


# =========================================================
# LOKASI & PETA
# =========================================================
WARNA_PETA = {"Ringan": "#4CAF50", "Sedang": "#FFC107", "Berat": "#F44336"}
KOLOM = ["waktu", "nama", "lat", "lon", "sumber", "keparahan", "jumlah", "luas", "jenis"]
st.session_state.setdefault("laporan", [])


# =========================================================
# PRIORITAS (SAW) DAN SARAN PENANGANAN
# =========================================================
BAHAYA = {"pothole": 3, "Crack-alligator": 2, "Crack-long": 1, "Crack-trans": 1}
SARAN = {
    "pothole": "Lubang: P5 penambalan lubang.",
    "Crack-alligator": "Retak kulit buaya: ukur lebar retak. Di bawah 2 mm P2 laburan aspal setempat, di atas 2 mm P5 penambalan.",
    "Crack-long": "Retak memanjang: ukur lebar retak. Di bawah 2 mm P2 laburan aspal setempat, di atas 2 mm P4 pengisian retak.",
    "Crack-trans": "Retak melintang: ukur lebar retak. Di bawah 2 mm P2 laburan aspal setempat, di atas 2 mm P4 pengisian retak.",
}
ACUAN = "Kode perbaikan mengacu pada Manual Bina Marga No. 001-02/M/BM/2011."
BOBOT_AWAL = {"Keparahan": 40, "Luas kerusakan": 25, "Jenis": 20, "Jumlah": 10, "Umur laporan": 5}


def saran_penanganan(kelas):
    return " ".join(SARAN[k] for k in SARAN if k in kelas) or "Periksa di lapangan."


def hitung_saw(df, bobot):
    """SAW: tiap kriteria (benefit) dibagi nilai maksimumnya, lalu dikali bobot."""
    sekarang = pd.Timestamp(datetime.now(ZoneInfo("Asia/Jakarta"))).tz_localize(None)
    umur = (sekarang - pd.to_datetime(df.waktu, errors="coerce")).dt.days.fillna(0).clip(lower=0) + 1
    x = pd.DataFrame({
        "Keparahan": df.keparahan.map({"Ringan": 1, "Sedang": 2, "Berat": 3}),
        "Luas kerusakan": df.luas,
        "Jenis": [max([v for k, v in BAHAYA.items() if k in str(j)], default=0) for j in df.jenis],
        "Jumlah": df.jumlah,
        "Umur laporan": umur,
    }, index=df.index).astype(float)
    total = sum(bobot.values()) or 1
    poin = (x / x.max().replace(0, 1)) * pd.Series(bobot) / total * 100
    return poin.round(1)


def halaman_dashboard():
    st.subheader("Dashboard dan prioritas perbaikan")
    data = st.session_state.laporan
    if not data:
        st.info("Belum ada riwayat. Simpan titik dari menu Deteksi, atau muat CSV di menu Peta.")
        return
    df = pd.DataFrame(data).reindex(columns=KOLOM).fillna({"luas": 0, "jenis": ""})
    kartu([
        ("#60A5FA", f"Laporan<big>{len(df)}</big>"),
        ("#A78BFA", f"Total kerusakan<big>{int(df.jumlah.sum())}</big>"),
        ("#F44336", f"Lokasi berat<big>{int((df.keparahan == 'Berat').sum())}</big>"),
    ])

    with st.expander("Atur bobot kriteria"):
        bobot = {k: st.slider(k, 0, 100, v) for k, v in BOBOT_AWAL.items()}
        st.caption("Bobot dinormalkan ke 100%. Nilai awal adalah asumsi, sesuaikan dengan dasar yang kamu pakai.")

    poin = hitung_saw(df, bobot)
    antre = df.assign(skor=poin.sum(axis=1).round(1)).sort_values(["skor", "waktu"], ascending=[False, True])
    antre.insert(0, "prioritas", range(1, len(antre) + 1))
    antre["saran"] = [saran_penanganan(str(j)) for j in antre.jenis]
    antre["peta"] = [f"https://www.google.com/maps?q={a},{b}" for a, b in zip(antre.lat, antre.lon)]

    st.markdown("#### Antrean perbaikan (metode SAW)")
    st.dataframe(
        antre[["prioritas", "nama", "skor", "keparahan", "jumlah", "luas", "saran", "peta"]],
        width="stretch", hide_index=True,
        column_config={
            "skor": st.column_config.ProgressColumn("Skor", min_value=0, max_value=100, format="%.1f"),
            "luas": st.column_config.NumberColumn("Luas (%)", format="%.2f"),
            "saran": st.column_config.TextColumn("Saran penanganan", width="large"),
            "peta": st.column_config.LinkColumn("Peta", display_text="Buka"),
        },
    )
    st.caption(f"Skor bersifat relatif terhadap laporan yang sedang dimuat. {ACUAN}")
    st.download_button("Unduh antrean (CSV)", antre.to_csv(index=False),
                       "antrean_perbaikan.csv", "text/csv", type="primary")

    st.markdown("#### Asal skor tiap lokasi")
    st.bar_chart(poin.loc[antre.index].set_axis(
        [f"{n}. {nama}" for n, nama in zip(antre.prioritas, antre.nama)]), horizontal=True, x_label="Poin")


def gps_dari_foto(berkas):
    """Ambil koordinat GPS dari metadata EXIF foto, None kalau tidak ada."""
    try:
        g = Image.open(berkas).getexif().get_ifd(0x8825)
        derajat = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat, lon = derajat(g[2]), derajat(g[4])
        lat, lon = (-lat if g[1] == "S" else lat), (-lon if g[3] == "W" else lon)
        return (lat, lon) if (lat or lon) and abs(lat) <= 90 and abs(lon) <= 180 else None
    except Exception:
        return None
    finally:
        berkas.seek(0)


def buat_peta(titik=None, zoom=17):
    return folium.Map(location=titik or [-2.5, 118], zoom_start=zoom if titik else 4)


def pin(peta, titik, warna, teks):
    folium.CircleMarker(titik, radius=10, color="#111", weight=2, fill=True,
                        fill_color=warna, fill_opacity=0.95, popup=teks).add_to(peta)


def halaman_peta():
    st.subheader("Peta kerusakan")
    with st.expander("Muat laporan yang pernah disimpan (CSV)"):
        berkas = st.file_uploader("File CSV", type="csv", label_visibility="collapsed")
        if berkas and st.button("Muat"):
            try:
                df = pd.read_csv(berkas).reindex(columns=KOLOM).fillna({"luas": 0, "jenis": ""}).dropna()
                df = df[df.keparahan.isin(WARNA_PETA) & df.lat.between(-90, 90) & df.lon.between(-180, 180)]
                lama = st.session_state.laporan
                st.session_state.laporan = lama + [r for r in df.to_dict("records") if r not in lama]
            except (KeyError, ValueError, TypeError):
                st.error("Format CSV tidak cocok. Pakai file hasil unduhan dari halaman ini.")
    data = st.session_state.laporan
    if not data:
        st.info("Belum ada titik. Deteksi satu foto, lalu simpan lokasinya.")
        return
    kartu([(WARNA_PETA[s], f"{s}<big>{sum(d['keparahan'] == s for d in data)}</big>") for s in WARNA_PETA])
    peta = buat_peta([data[-1]["lat"], data[-1]["lon"]])
    for d in data:
        pin(peta, [d["lat"], d["lon"]], WARNA_PETA[d["keparahan"]],
            html.escape(f"{d['nama']} | {d['keparahan']} | {d['jumlah']} kerusakan | {d['waktu']}"))
    if len(data) > 1:
        peta.fit_bounds([[d["lat"], d["lon"]] for d in data], max_zoom=17)
    st_folium(peta, height=480, use_container_width=True, returned_objects=[], key="peta_semua")
    df = pd.DataFrame(data).reindex(columns=KOLOM)
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Unduh laporan (CSV)", df.to_csv(index=False), "laporan_kerusakan.csv",
                       "text/csv", type="primary")
    st.caption("Titik tersimpan selama halaman ini terbuka. Unduh CSV sebelum menutup atau me-refresh.")


def form_lokasi(berkas, summary, dari_kamera, detections):
    st.subheader("Tandai lokasi")
    kunci = berkas.file_id
    if dari_kamera:
        pilihan, awal = ["GPS perangkat", "Klik di peta"], 0
    else:
        pilihan = ["GPS foto", "Klik di peta"]
        awal = 0 if gps_dari_foto(berkas) else 1
    sumber = st.radio("Sumber lokasi", pilihan, index=awal, horizontal=True, key=f"src{kunci}")
    titik = None
    if sumber == "GPS foto":
        titik = gps_dari_foto(berkas)
        if not titik:
            st.warning("Foto ini tidak menyimpan data GPS. Pilih sumber lain.")
    elif sumber == "GPS perangkat":
        st.caption("Pakai hanya kalau kamu masih berdiri di lokasi foto. Izinkan akses lokasi.")
        hasil = get_geolocation(component_key=f"geo{kunci}")
        if hasil and "coords" in hasil:
            titik = (hasil["coords"]["latitude"], hasil["coords"]["longitude"])
            st.caption(f"Akurasi sekitar {hasil['coords']['accuracy']:.0f} meter.")
        else:
            st.info("Menunggu lokasi. Kalau tidak muncul, cek izin lokasi di browser.")
    else:
        titik = st.session_state.get(f"klik{kunci}")

    warna = WARNA_PETA[summary["severity_keseluruhan"]]
    peta = buat_peta(list(titik) if titik else None)
    if titik:
        pin(peta, list(titik), warna, "Lokasi foto")
    klik = st_folium(peta, height=360, use_container_width=True,
                     returned_objects=["last_clicked"], key=f"pilih{kunci}{sumber}")
    if sumber == "Klik di peta" and klik and klik.get("last_clicked"):
        baru = (klik["last_clicked"]["lat"], klik["last_clicked"]["lng"])
        if baru != titik:
            st.session_state[f"klik{kunci}"] = baru
            st.rerun()

    nama = st.text_input("Nama jalan / patokan", key=f"nama{kunci}")
    sudah = st.session_state.get(f"ok{kunci}", False)
    if st.button("Sudah tersimpan" if sudah else "Simpan ke peta", type="primary",
                 disabled=sudah or not titik, width="stretch"):
        st.session_state[f"data{kunci}"] = {
            "waktu": datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y-%m-%d %H:%M"),
            "nama": nama.strip() or "Tanpa nama",
            "lat": round(titik[0], 6), "lon": round(titik[1], 6), "sumber": sumber,
            "keparahan": summary["severity_keseluruhan"], "jumlah": summary["total_instance"],
            "luas": round(sum(d["area_percent"] for d in detections), 2),
            "jenis": ", ".join(sorted(summary["per_class"])),
        }
        st.session_state.laporan.append(st.session_state[f"data{kunci}"])
        st.session_state[f"ok{kunci}"] = True
        st.rerun()


def halaman_performa():
    ckpt = getattr(model, "ckpt", None) or {}
    akhir, riwayat = ckpt.get("train_metrics") or {}, ckpt.get("train_results") or {}
    st.subheader("Performa model")
    if not akhir:
        st.warning("File model ini tidak menyimpan data evaluasi.")
        return
    jenis = st.segmented_control(
        "Jenis penilaian", ["Segmentasi (mask)", "Deteksi (box)"],
        default="Segmentasi (mask)", width="stretch", label_visibility="collapsed",
    ) or "Segmentasi (mask)"
    k = "M" if "mask" in jenis else "B"
    nilai = lambda nama: akhir[f"metrics/{nama}({k})"]
    p, r = nilai("precision"), nilai("recall")
    angka = lambda x: f"{x * 100:.1f}%".replace(".", ",")
    kartu([
        ("#60A5FA", f"Precision<big>{angka(p)}</big>Dari semua yang ditandai, sebanyak ini benar."),
        ("#4CAF50", f"Recall<big>{angka(r)}</big>Dari semua kerusakan asli, sebanyak ini ditemukan."),
        ("#F59E0B", f"F1<big>{angka(2 * p * r / (p + r))}</big>Keseimbangan precision dan recall."),
        ("#A78BFA", f"mAP@0.5<big>{angka(nilai('mAP50'))}</big>Skor rata-rata pada IoU 0,5."),
        ("#F472B6", f"mAP@0.5:0.95<big>{angka(nilai('mAP50-95'))}</big>Penilaian yang lebih ketat."),
    ])
    st.caption("Diambil langsung dari file model, diukur pada data validasi (bukan data test).")

    if riwayat:
        st.markdown("#### Proses belajar model")
        epoch = riwayat["epoch"]
        t1, t2 = st.tabs(["Skor per epoch", "Loss segmentasi"])
        t1.line_chart(pd.DataFrame(
            {n: riwayat[f"metrics/{n}({k})"] for n in ["precision", "recall", "mAP50", "mAP50-95"]},
            index=epoch), x_label="Epoch", y_label="Skor")
        t2.line_chart(pd.DataFrame(
            {"Training": riwayat["train/seg_loss"], "Validasi": riwayat["val/seg_loss"]},
            index=epoch), x_label="Epoch", y_label="Loss (makin kecil makin baik)")

    if set(CLASS_NAMES.values()) == set(NAMA_KELAS):
        st.markdown("#### Per jenis kerusakan")
        kelas = ["Crack-alligator", "Crack-long", "Crack-trans", "pothole"]
        skor = [76.3, 71.6, 60.3, 55.9] if k == "M" else [75.4, 74.5, 66.6, 56.1]
        label = [NAMA_KELAS[c] for c in kelas]
        kiri, kanan = st.columns(2)
        kiri.caption("mAP@0.5 (%)")
        kiri.bar_chart(pd.DataFrame({"mAP@0.5": skor}, index=label), horizontal=True)
        kanan.caption("Jumlah objek pada data validasi (226 gambar)")
        kanan.bar_chart(pd.DataFrame({"Objek": [109, 125, 47, 51]}, index=label), horizontal=True)

    for nama, judul in [("BoxPR_curve.png", "Kurva Precision-Recall (box)"),
                        ("MaskPR_curve.png", "Kurva Precision-Recall (mask)"),
                        ("confusion_matrix_conf038.png", "Confusion matrix (confidence 0,38)")]:
        jalur = os.path.join(BASE_DIR, nama)
        if os.path.exists(jalur):
            st.image(jalur, caption=judul, width="stretch")


# =========================================================
# LAPORAN PDF
# =========================================================
NAMA_KELAS = {"pothole": "Lubang", "Crack-alligator": "Retak kulit buaya",
              "Crack-long": "Retak memanjang", "Crack-trans": "Retak melintang"}


def buat_pdf(asli, hasil, summary, detections, lokasi, pelapor, catatan, conf):
    """Susun laporan A4 dan kembalikan sebagai bytes."""
    aman = lambda t: str(t).encode("latin-1", "replace").decode("latin-1")
    sekarang = datetime.now(ZoneInfo("Asia/Jakarta"))
    nomor = f"LKJ-{sekarang:%Y%m%d-%H%M%S}"
    warna = {"Ringan": (76, 175, 80), "Sedang": (255, 193, 7), "Berat": (244, 67, 54)}

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def baris(teks, ukuran=10, gaya="", tinggi=5.5, **opsi):
        pdf.set_font("Helvetica", gaya, ukuran)
        pdf.multi_cell(0, tinggi, aman(teks), new_x="LMARGIN", new_y="NEXT", **opsi)

    def judul(teks):
        pdf.ln(3)
        baris(teks, 12, "B", 7)

    # Kepala laporan dengan marka jalan
    pdf.set_fill_color(23, 26, 33)
    pdf.rect(0, 0, 210, 34, "F")
    pdf.set_fill_color(251, 191, 36)
    for x in range(0, 210, 20):
        pdf.rect(x, 31, 12, 1.4, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_y(8)
    baris("LAPORAN KERUSAKAN JALAN", 18, "B", 9)
    baris(f"No. {nomor}  |  Dibuat {sekarang:%d-%m-%Y %H:%M} WIB", 9)
    pdf.set_text_color(23, 26, 33)
    pdf.set_y(40)

    parah = summary["severity_keseluruhan"]
    pdf.set_fill_color(*warna[parah])
    pdf.set_text_color(*((255, 255, 255) if parah == "Berat" else (23, 26, 33)))
    baris(f"Tingkat keparahan: {parah.upper()}  |  {summary['total_instance']} kerusakan", 13, "B", 11,
          fill=True, align="C")
    pdf.set_text_color(23, 26, 33)

    judul("Lokasi")
    if lokasi:
        baris(f"{lokasi['nama']}\nKoordinat: {lokasi['lat']}, {lokasi['lon']}\n"
              f"Sumber lokasi: {lokasi['sumber']}  |  Ditandai: {lokasi['waktu']} WIB")
        pdf.set_text_color(29, 78, 216)
        pdf.cell(0, 6, "Buka di Google Maps", link=f"https://www.google.com/maps?q={lokasi['lat']},{lokasi['lon']}",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(23, 26, 33)
    else:
        baris("Lokasi belum ditandai.")
    baris(f"Pelapor: {pelapor or '-'}")
    if catatan:
        baris(f"Catatan: {catatan}")

    judul("Dokumentasi (kiri: foto asli, kanan: hasil deteksi)")
    atas, terbawah = pdf.get_y(), pdf.get_y()
    for x, gambar in ((10, asli), (107, hasil)):
        kecil = gambar.copy()
        kecil.thumbnail((1200, 1200))
        berkas = io.BytesIO()
        kecil.save(berkas, "JPEG", quality=85)
        skala = min(93 / kecil.width, 90 / kecil.height)
        pdf.image(berkas, x=x, y=atas, w=kecil.width * skala, h=kecil.height * skala)
        terbawah = max(terbawah, atas + kecil.height * skala)
    pdf.set_y(terbawah + 2)

    judul("Rincian deteksi")
    pdf.set_fill_color(255, 255, 255)
    pdf.set_font("Helvetica", "", 9)
    with pdf.table(col_widths=(10, 50, 30, 35, 30), text_align="CENTER") as tabel:
        tabel.row(["No", "Jenis", "Keparahan", "Luas di foto (%)", "Confidence"])
        for i, d in enumerate(detections, 1):
            tabel.row([str(i), aman(NAMA_KELAS.get(d["class"], d["class"])), d["severity"],
                       f"{d['area_percent']:.2f}", f"{d['confidence']:.2f}"])

    judul("Saran penanganan")
    baris(f"{saran_penanganan(summary['per_class'])} {ACUAN}", 9, "", 4.6)

    judul("Metode dan keterbatasan")
    baris(f"Dideteksi otomatis dengan model YOLOv11-Seg (confidence threshold {conf:.2f}). "
          "Tingkat keparahan dihitung dari persentase luas kerusakan pada foto, bukan ukuran fisik di lapangan, "
          "sehingga dipengaruhi jarak dan sudut pengambilan. Hasil ini merupakan penyaringan awal dan "
          "perlu diverifikasi petugas di lokasi.", 8, "", 4.2)
    return bytes(pdf.output())


def bagian_pdf(kunci, asli, hasil, summary, detections, conf):
    st.subheader("Laporan PDF")
    lokasi = st.session_state.get(f"data{kunci}")
    if not lokasi:
        st.info("Simpan lokasi ke peta dulu supaya alamat titik ikut masuk ke laporan.")
    pelapor = st.text_input("Nama pelapor (opsional)")
    catatan = st.text_area("Catatan (opsional)", max_chars=400,
                           placeholder="Contoh: dekat sekolah, rawan untuk pengendara motor")
    st.download_button(
        "Unduh laporan PDF" if lokasi else "Unduh PDF tanpa lokasi",
        buat_pdf(asli, hasil, summary, detections, lokasi, pelapor.strip(), catatan.strip(), conf),
        file_name=f"laporan_jalan_{datetime.now(ZoneInfo('Asia/Jakarta')):%Y%m%d_%H%M}.pdf",
        mime="application/pdf", type="primary", width="stretch",
    )


menu = st.segmented_control("Menu", ["Deteksi", "Peta", "Dashboard", "Performa model"], default="Deteksi",
                            label_visibility="collapsed", width="stretch")

if menu == "Dashboard":
    halaman_dashboard()
    st.stop()

if menu == "Peta":
    halaman_peta()
    st.stop()

if menu == "Performa model":
    halaman_performa()
    st.stop()

st.subheader("Mulai analisis")
kiri, kanan = st.columns([3, 2], gap="large")

with kanan:
    with st.container(border=True):
        sumber = st.segmented_control(
            "Sumber foto", ["Upload", "Kamera"], default="Upload", width="stretch",
        )
        conf_threshold = st.slider(
            "Confidence threshold", min_value=0.1, max_value=0.9, value=0.25, step=0.01,
            help="Turunkan kalau ada kerusakan yang terlewat.",
        )

with kiri:
    if sumber == "Kamera":
        file_foto = st.camera_input("Arahkan ke jalan, lalu ambil foto")
    else:
        file_foto = st.file_uploader("Foto jalan", type=["jpg", "jpeg", "png"])

if file_foto is None:
    st.subheader("Cara kerja")
    kartu([
        ("#F59E0B", "<b>1. Ambil foto</b>Upload gambar atau jepret langsung dari kamera."),
        ("#F59E0B", "<b>2. Segmentasi</b>Model menandai bentuk area yang rusak."),
        ("#F59E0B", "<b>3. Penilaian</b>Luas area menentukan tingkat keparahan."),
    ])
    st.subheader("Batas tingkat keparahan")
    st.caption("Persentase luas satu kerusakan terhadap luas foto, dihitung dari persentil 33 dan 66 data training.")
    st.table([
        {"Jenis": nama,
         "Ringan": f"di bawah {SEVERITY_THRESHOLDS[k.lower()]['ringan']}%",
         "Sedang": f"{SEVERITY_THRESHOLDS[k.lower()]['ringan']}% sampai di bawah {SEVERITY_THRESHOLDS[k.lower()]['sedang']}%",
         "Berat": f"mulai {SEVERITY_THRESHOLDS[k.lower()]['sedang']}%"}
        for k, nama in NAMA_KELAS.items()
    ])
    st.stop()

pil_image = ImageOps.exif_transpose(Image.open(file_foto)).convert("RGB")

with st.spinner("Memproses deteksi..."):
    overlay, summary, detections = process_image(np.array(pil_image), conf_threshold)

st.subheader("Hasil analisis")
if summary["total_instance"]:
    per = summary["per_severity"]
    kartu([
        ("#60A5FA", f"Total kerusakan<big>{summary['total_instance']}</big>"),
        ("#4CAF50", f"Ringan<big>{per['Ringan']}</big>"),
        ("#FFC107", f"Sedang<big>{per['Sedang']}</big>"),
        ("#F44336", f"Berat<big>{per['Berat']}</big>"),
    ])
else:
    st.info("Tidak ada kerusakan terdeteksi. Coba turunkan confidence threshold.")

a, b = st.columns(2)
a.image(pil_image, caption="Foto asli", width="stretch")
b.image(overlay, caption="Hasil deteksi", width="stretch")

if detections:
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
        width="stretch",
    )
    hasil = io.BytesIO()
    Image.fromarray(overlay).save(hasil, format="PNG")
    st.download_button(
        "Simpan hasil deteksi", hasil.getvalue(), file_name="hasil_deteksi.png",
        mime="image/png", type="primary", width="stretch",
    )

if detections:
    form_lokasi(file_foto, summary, sumber == "Kamera", detections)
    bagian_pdf(file_foto.file_id, pil_image, Image.fromarray(overlay), summary, detections, conf_threshold)
