"""
==============================================================================
DASHBOARD DETEKSI PENIPUAN KARTU KREDIT
Kelompok 3 - Analitik Big Data - Universitas Sriwijaya 2026
==============================================================================
Sumber data : folder 05_dashboard_data/ yang dihasilkan oleh
              analisis_fraud_kelompok3.py
Jalankan    : streamlit run app.py
==============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

# ──────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Deteksi Fraud — Kelompok 3",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sesuaikan BASE_DIR dengan lokasi folder proyek Anda
BASE_DIR = os.environ.get(
    "BASE_DIR",
    "/content/drive/MyDrive/BigData_Kelompok3",   # default Colab
)
DASH_DIR = os.path.join(BASE_DIR, "05_dashboard_data")
REPORT_DIR = os.path.join(BASE_DIR, "06_reports")
MODEL_DIR = os.path.join(BASE_DIR, "04_models")

WARNA_SAH   = "#4C72B0"
WARNA_FRAUD = "#DD5143"
WARNA_MODEL = {
    "M0_Dummy":                 "#999999",
    "M1_LogReg_balanced":       "#4C72B0",
    "M2_RF_balanced_subsample": "#55A868",
    "M3_LogReg_SMOTE":          "#C44E52",
}
SUMBER = "Sumber: Credit Card Fraud Detection (MLG-ULB, Kaggle) — diolah Kelompok 3"

plt.rcParams.update({
    "figure.dpi": 100,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "font.size": 9,
})


# ──────────────────────────────────────────────────────────────────────────
# PEMUAT DATA (dengan cache agar dashboard responsif)
# ──────────────────────────────────────────────────────────────────────────
def baca_tabel(path_tanpa_ext):
    """Baca .parquet kalau ada, kalau tidak .csv."""
    for ext, fn in [(".parquet", pd.read_parquet), (".csv", pd.read_csv)]:
        p = path_tanpa_ext + ext
        if os.path.exists(p):
            return fn(p)
    raise FileNotFoundError(path_tanpa_ext)


@st.cache_data(show_spinner="Memuat data dashboard …")
def muat_semua():
    data = {
        "kpi":           pd.read_csv(os.path.join(DASH_DIR, "eda_kpi.csv")).iloc[0],
        "amount_stats":  pd.read_csv(os.path.join(DASH_DIR, "eda_amount_stats.csv"), index_col=0),
        "time_agg":      pd.read_csv(os.path.join(DASH_DIR, "eda_time_agg.csv")),
        "corr":          pd.read_csv(os.path.join(DASH_DIR, "eda_corr_class.csv"), index_col=0),
        "split":         pd.read_csv(os.path.join(DASH_DIR, "split_info.csv")),
        "metrics_val":   pd.read_csv(os.path.join(DASH_DIR, "metrics_validation.csv"), index_col=0),
        "metrics_test":  pd.read_csv(os.path.join(DASH_DIR, "metrics_test.csv")).set_index("model"),
        "pr_curves":     pd.read_csv(os.path.join(DASH_DIR, "pr_curves_test.csv")),
        "predictions":   baca_tabel(os.path.join(DASH_DIR, "predictions_test")),
        "transaksi":     baca_tabel(os.path.join(DASH_DIR, "transaksi_dashboard")),
    }
    rf_fi_path = os.path.join(DASH_DIR, "rf_feature_importance.csv")
    data["rf_fi"] = pd.read_csv(rf_fi_path, index_col=0).squeeze("columns") if os.path.exists(rf_fi_path) else None
    cfg_path = os.path.join(MODEL_DIR, "model_config.json")
    data["config"] = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    return data


# ──────────────────────────────────────────────────────────────────────────
# SIDEBAR — NAVIGASI & INFO
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.title("💳 Dashboard Fraud")
st.sidebar.caption("Kelompok 3 — Analitik Big Data UNSRI 2026")
halaman = st.sidebar.radio("Halaman", ["🔎 Eksplorasi Transaksi", "📊 Evaluasi Model", "ℹ Tentang"])

if not os.path.isdir(DASH_DIR):
    st.error(
        f"Folder dashboard tidak ditemukan:\n`{DASH_DIR}`\n\n"
        "Jalankan `analisis_fraud_kelompok3.py` lebih dulu atau sesuaikan variabel "
        "lingkungan `BASE_DIR` sebelum membuka Streamlit."
    )
    st.stop()

D = muat_semua()


# ══════════════════════════════════════════════════════════════════════════
# HALAMAN 1 — EKSPLORASI TRANSAKSI
# ══════════════════════════════════════════════════════════════════════════
if halaman.startswith("🔎"):
    st.title("🔎 Eksplorasi Transaksi")
    st.caption(SUMBER)

    df = D["transaksi"].copy()
    amt_min, amt_max = float(df["Amount"].min()), float(df["Amount"].max())
    bin_h = D["config"].get("time_bin_hours", 6)

    # ─── Filter ───────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### Filter — Eksplorasi")
        filter_class = st.multiselect(
            "Kelas", options=[0, 1],
            default=[0, 1],
            format_func=lambda x: "Sah (0)" if x == 0 else "Penipuan (1)",
        )
        rentang_amount = st.slider(
            "Rentang Amount",
            min_value=amt_min, max_value=amt_max,
            value=(amt_min, min(amt_max, 2000.0)),
            step=10.0,
        )
        intervals = sorted(df["interval_time"].unique())
        interval_sel = st.select_slider(
            f"Interval {bin_h} jam",
            options=intervals,
            value=(intervals[0], intervals[-1]),
        )
        st.caption("Filter hanya mempengaruhi halaman ini.")

    mask = (
        df["Class"].isin(filter_class)
        & df["Amount"].between(*rentang_amount)
        & df["interval_time"].between(*interval_sel)
    )
    dff = df[mask]
    n_sub = len(dff)
    if n_sub == 0:
        st.warning("Tidak ada baris yang cocok dengan filter — longgarkan filter di sidebar.")
        st.stop()

    # ─── KPI ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transaksi (filter)", f"{n_sub:,}", delta=f"dari {len(df):,} total")
    c2.metric("Transaksi sah", f"{int((dff['Class']==0).sum()):,}")
    c3.metric("Transaksi penipuan", f"{int((dff['Class']==1).sum()):,}")
    fr = dff["Class"].mean() * 100 if n_sub else 0
    c4.metric("Fraud rate (filter)", f"{fr:.3f} %",
              delta=f"dataset penuh: {D['kpi']['fraud_rate_pct']:.3f} %")

    st.divider()

    # ─── Distribusi kelas ─────────────────────────────────────────────────
    st.subheader("Distribusi kelas")
    kelas = dff["Class"].value_counts().reindex([0, 1], fill_value=0)
    col1, col2 = st.columns([1.2, 1])
    with col1:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        lbl = ["Sah (0)", "Penipuan (1)"]
        warna = [WARNA_SAH, WARNA_FRAUD]
        for ax, scale in zip(axes, ["linear", "log"]):
            bars = ax.bar(lbl, kelas.values, color=warna)
            ax.set_yscale(scale)
            ax.set_title(f"Jumlah per kelas ({scale})")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
            for b, v in zip(bars, kelas.values):
                ax.text(b.get_x()+b.get_width()/2, v, f"{v:,}", ha="center",
                        va="bottom", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
    with col2:
        tabel = pd.DataFrame({
            "Kelas": lbl,
            "Jumlah": kelas.values,
            "Persentase": [f"{v/n_sub*100:.3f}%" for v in kelas.values],
        })
        st.dataframe(tabel, hide_index=True, use_container_width=True)
        st.info(
            "Panel kanan memakai skala log agar kelas penipuan terlihat. "
            "Jika akurasi 99,8% terlihat tinggi, itu semata karena mayoritas kelas sah."
        )

    st.divider()

    # ─── Amount per kelas ─────────────────────────────────────────────────
    st.subheader("Perbandingan Amount per kelas")
    amount_sah = dff.loc[dff["Class"] == 0, "Amount"]
    amount_frd = dff.loc[dff["Class"] == 1, "Amount"]

    col1, col2 = st.columns([1.3, 1])
    with col1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        bp = axes[0].boxplot([amount_sah + 1, amount_frd + 1], patch_artist=True,
                              showfliers=True,
                              flierprops=dict(marker=".", markersize=2, alpha=0.3))
        for patch, c in zip(bp["boxes"], [WARNA_SAH, WARNA_FRAUD]):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        axes[0].set_xticks([1, 2]); axes[0].set_xticklabels(["Sah (0)", "Penipuan (1)"])
        axes[0].set_yscale("log"); axes[0].set_ylabel("Amount + 1 (log)")
        axes[0].set_title("Sebaran Amount")

        maxv = max(amount_sah.max(), amount_frd.max() if len(amount_frd) else 1) + 1
        bins = np.logspace(0, np.log10(maxv), 40)
        for s, c, lbl in [(amount_sah, WARNA_SAH, "Sah"), (amount_frd, WARNA_FRAUD, "Penipuan")]:
            if len(s):
                axes[1].hist(s + 1, bins=bins, color=c, alpha=0.6, density=True, label=lbl)
        axes[1].set_xscale("log"); axes[1].set_xlabel("Amount + 1 (log)")
        axes[1].set_ylabel("Kepadatan"); axes[1].set_title("Histogram Amount")
        axes[1].legend()
        fig.tight_layout()
        st.pyplot(fig)
    with col2:
        stats = pd.DataFrame({
            "Sah (0)":      amount_sah.describe(percentiles=[.25, .5, .75]),
            "Penipuan (1)": amount_frd.describe(percentiles=[.25, .5, .75]) if len(amount_frd) else np.nan,
        }).round(2)
        st.dataframe(stats, use_container_width=True)
        st.caption("Satuan Amount mengikuti dataset (bukan rupiah). "
                   "Nilai digeser +1 agar 0 dapat ditampilkan pada skala log; "
                   "tidak ada baris yang dihapus.")

    st.divider()

    # ─── Tren waktu relatif ───────────────────────────────────────────────
    st.subheader(f"Volume dan fraud rate per interval {bin_h} jam")
    agg = (dff.groupby("interval_time")
              .agg(total=("Class", "size"), fraud=("Class", "sum"))
              .reset_index())
    agg["fraud_rate_pct"] = np.where(agg["total"] > 0, agg["fraud"]/agg["total"]*100, 0)
    agg["label"] = agg["interval_time"].apply(lambda i: f"{int(i)*bin_h}–{(int(i)+1)*bin_h} j")

    fig, ax1 = plt.subplots(figsize=(11, 3.4))
    ax1.bar(agg["label"], agg["total"], color=WARNA_SAH, alpha=0.75, label="Total transaksi")
    ax1.set_ylabel("Jumlah transaksi", color=WARNA_SAH)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.set_xlabel(f"Interval {bin_h} jam sejak transaksi pertama (waktu relatif)")
    ax2 = ax1.twinx()
    ax2.plot(agg["label"], agg["fraud_rate_pct"], color=WARNA_FRAUD, marker="o",
             lw=2, label="Fraud rate (%)")
    ax2.set_ylabel("Fraud rate (%)", color=WARNA_FRAUD)
    ax2.spines["right"].set_visible(True)
    for x, y, n in zip(agg["label"], agg["fraud_rate_pct"], agg["fraud"]):
        if n > 0:
            ax2.annotate(f"{int(n)}", (x, y), xytext=(0, 6),
                         textcoords="offset points", ha="center",
                         fontsize=7, color=WARNA_FRAUD)
    ax1.set_xticklabels(agg["label"], rotation=45, ha="right")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, loc="upper left", frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Time adalah selisih detik dari transaksi pertama — bukan jam kalender / zona waktu.")

    st.divider()

    # ─── Korelasi fitur dengan Class ──────────────────────────────────────
    st.subheader("Fitur PCA dengan korelasi terbesar terhadap Class")
    corr_df = D["corr"].copy().sort_values("abs_r", ascending=False)
    top_k = st.slider("Jumlah fitur teratas", 5, 20, 10)
    col1, col2 = st.columns([1, 1.15])
    with col1:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        plot_df = corr_df.head(top_k).iloc[::-1]
        ax.barh(plot_df.index, plot_df["pearson_r"],
                color=[WARNA_FRAUD if v > 0 else WARNA_SAH for v in plot_df["pearson_r"]])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Korelasi Pearson dengan Class")
        ax.set_title(f"{top_k} fitur teratas (|r|)")
        fig.tight_layout()
        st.pyplot(fig)
    with col2:
        top_feats = corr_df.head(top_k).index.tolist()
        cm = dff[top_feats + ["Class"]].corr()
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.columns)
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, f"{cm.iloc[i,j]:.2f}", ha="center", va="center",
                        fontsize=6, color="white" if abs(cm.iloc[i,j])>0.5 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Heatmap korelasi")
        fig.tight_layout()
        st.pyplot(fig)
    st.caption("V1–V28 adalah komponen PCA; nama fitur tidak ditafsirkan sebagai perilaku asli nasabah. Korelasi ≠ sebab-akibat.")


# ══════════════════════════════════════════════════════════════════════════
# HALAMAN 2 — EVALUASI MODEL
# ══════════════════════════════════════════════════════════════════════════
elif halaman.startswith("📊"):
    st.title("📊 Evaluasi Model")
    st.caption(SUMBER)

    mt = D["metrics_test"].copy()
    best = D["config"].get("best_model", mt.drop(index="M0_Dummy")["AP"].idxmax() if "M0_Dummy" in mt.index else mt["AP"].idxmax())
    thr_map = D["config"].get("thresholds", {})

    st.markdown(
        f"**Model terpilih (dari AP validasi):** `{best}` · "
        f"ambang = **{thr_map.get(best, 0.5):.4f}** · "
        f"n uji = {int(mt.iloc[0][['TP','FP','TN','FN']].sum()):,}"
    )

    # ─── Tabel perbandingan ──────────────────────────────────────────────
    st.subheader("Perbandingan model (data uji)")
    tampil = mt[["AP", "precision", "recall", "F1", "accuracy", "threshold",
                 "TP", "FP", "FN", "TN"]].copy()
    tampil.insert(0, "★", ["✓" if m == best else "" for m in tampil.index])
    st.dataframe(
        tampil.style.format({
            "AP": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}",
            "F1": "{:.4f}", "accuracy": "{:.4f}", "threshold": "{:.4f}",
            "TP": "{:,}", "FP": "{:,}", "FN": "{:,}", "TN": "{:,}",
        }).background_gradient(subset=["AP", "F1"], cmap="Greens"),
        use_container_width=True,
    )

    # ─── Bar chart metrik ────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("AP per model")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        warna = [WARNA_MODEL.get(m, "#888") for m in mt.index]
        bars = ax.bar(mt.index, mt["AP"], color=warna)
        for b, v in zip(bars, mt["AP"]):
            ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.3f}",
                    ha="center", fontsize=8)
        ax.set_ylabel("Average Precision"); ax.set_ylim(0, 1.05)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        fig.tight_layout()
        st.pyplot(fig)
    with col2:
        st.subheader("Precision / Recall / F1")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = np.arange(len(mt)); w = 0.25
        for i, met in enumerate(["precision", "recall", "F1"]):
            ax.bar(x + (i-1)*w, mt[met], w, label=met)
        ax.set_xticks(x); ax.set_xticklabels(mt.index, rotation=15, ha="right")
        ax.set_ylim(0, 1.1); ax.legend(ncol=3, frameon=False)
        fig.tight_layout()
        st.pyplot(fig)

    st.divider()

    # ─── Kurva PR ────────────────────────────────────────────────────────
    st.subheader("Kurva precision–recall (data uji)")
    pr = D["pr_curves"]
    prev = float(D["kpi"]["fraud_rate_pct"]) / 100
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in mt.index:
        sub = pr[pr["model"] == name]
        ax.step(sub["recall"], sub["precision"], where="post",
                color=WARNA_MODEL.get(name, "#888"),
                lw=2.3 if name == best else 1.3,
                label=f"{name} (AP = {mt.loc[name,'AP']:.3f})")
        ax.scatter(mt.loc[name, "recall"], mt.loc[name, "precision"],
                   color=WARNA_MODEL.get(name, "#888"), s=50, zorder=5,
                   edgecolor="black")
    ax.axhline(prev, ls="--", color="gray", lw=1,
               label=f"Acuan prevalensi fraud ({prev*100:.3f}%)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Titik = posisi model pada ambang yang dipilih di validasi. AP dihitung dengan "
               "average_precision_score, bukan integrasi trapezoidal.")

    st.divider()

    # ─── Confusion matrix + ringkasan FP/FN per model ────────────────────
    st.subheader("Confusion matrix (pilih model)")
    pilih = st.selectbox("Model:", mt.index.tolist(),
                         index=list(mt.index).index(best))
    r = mt.loc[pilih]
    cm_arr = np.array([[int(r["TN"]), int(r["FP"])],
                       [int(r["FN"]), int(r["TP"])]])
    col1, col2 = st.columns([1, 1.1])
    with col1:
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        ax.imshow(np.log10(cm_arr + 1), cmap="Blues")
        nama = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{nama[i][j]}\n{cm_arr[i,j]:,}",
                        ha="center", va="center", fontsize=11,
                        color="white" if np.log10(cm_arr[i,j]+1) > 2.5 else "black")
        ax.set_xticks([0,1]); ax.set_xticklabels(["Prediksi sah", "Prediksi penipuan"])
        ax.set_yticks([0,1]); ax.set_yticklabels(["Aktual sah", "Aktual penipuan"])
        ax.spines[:].set_visible(False)
        ax.set_title(f"{pilih}\nambang = {r['threshold']:.4f}")
        fig.tight_layout()
        st.pyplot(fig)
    with col2:
        tp, fp, fn, tn = int(r["TP"]), int(r["FP"]), int(r["FN"]), int(r["TN"])
        total_fraud = tp + fn
        total_sah = tn + fp
        c1, c2 = st.columns(2)
        c1.metric("Fraud terdeteksi (TP)", f"{tp}",
                  delta=f"dari {total_fraud} fraud · recall {r['recall']*100:.1f}%")
        c2.metric("Fraud lolos (FN)", f"{fn}",
                  delta=f"{fn/total_fraud*100:.1f}% dari fraud", delta_color="inverse")
        c3, c4 = st.columns(2)
        c3.metric("Alarm palsu (FP)", f"{fp:,}",
                  delta=f"{fp/total_sah*100:.3f}% dari transaksi sah",
                  delta_color="inverse")
        c4.metric("Sah terdeteksi benar (TN)", f"{tn:,}")
        st.info(
            f"**Precision {r['precision']*100:.1f}%** → dari {tp+fp} transaksi yang ditandai fraud, "
            f"{tp} benar-benar fraud. **F1 = {r['F1']:.4f}**."
        )

    # ─── Feature importance RF ──────────────────────────────────────────
    if D["rf_fi"] is not None:
        st.divider()
        st.subheader("Pentingnya fitur — Random Forest (M2)")
        top_fi = D["rf_fi"].sort_values(ascending=False).head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top_fi.index, top_fi.values, color="#55A868")
        ax.set_xlabel("Impurity-based importance")
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Importance bersifat deskriptif terhadap model, bukan sebab-akibat.")


# ══════════════════════════════════════════════════════════════════════════
# HALAMAN 3 — TENTANG
# ══════════════════════════════════════════════════════════════════════════
else:
    st.title("ℹ Tentang Proyek")
    st.markdown(f"""
    **Mata kuliah:** Analitik Big Data
    **Dosen pengampu:** Danny Matthew Saputra, S.T., M.Sc.
    **Kelompok 3 — Sistem Komputer, Fakultas Ilmu Komputer, Universitas Sriwijaya (2026)**

    ### Dataset
    Credit Card Fraud Detection — Machine Learning Group ULB, via Kaggle
    <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>

    Dataset memuat 284.807 transaksi pemegang kartu di Eropa selama dua hari pada
    September 2013. Sebanyak 492 transaksi (±0,172%) berlabel penipuan. Fitur V1–V28
    adalah komponen hasil PCA; arti aslinya tidak diketahui.

    ### Alur analisis
    1. Audit kualitas data (struktur, duplikat, nilai ekstrem).
    2. Pembersihan terdokumentasi (duplikat identik dihapus, outlier **tidak** dihapus).
    3. Pembagian stratified 60 % latih / 20 % validasi / 20 % uji.
    4. Pipeline anti data leakage (scaler + SMOTE **hanya** di dalam fold latih).
    5. Model: M0 Dummy, M1 LogReg balanced, M2 Random Forest balanced_subsample, M3 LogReg + SMOTE.
    6. Metrik utama: **Average Precision (AP)**; pelengkap: precision, recall, F1.
    7. Ambang keputusan dipilih dari F1 maksimum pada validasi; evaluasi akhir sekali di data uji.

    ### Keterbatasan
    - Data hanya 2 hari — belum mewakili perilaku transaksi masa kini.
    - V1–V28 adalah hasil PCA — interpretasi bisnis tidak dapat dilakukan.
    - Dashboard ini menampilkan hasil analisis historis, **bukan sistem pemantauan transaksi bank real-time**.
    - Hasil adalah pola/korelasi, bukan bukti sebab-akibat.

    ### Konfigurasi run
    ```json
    {json.dumps(D["config"], indent=2, ensure_ascii=False)[:1500]}
    ```

    *{SUMBER}*
    """)
