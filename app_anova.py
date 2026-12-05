from io import BytesIO
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from anova_engine import (
    detect_numeric_response_columns,
    export_results_excel,
    get_sample_data,
    load_clean_excel,
    load_raw_excel,
    pivot_wide_to_long,
    run_anova_ral_rak,
    run_batch_anova,
)

st.set_page_config(
    page_title="Analisis ANOVA (RAL & RAK)",
    page_icon="🌿",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(120deg, #1b4332 0%, #2d6a4f 55%, #40916c 100%);
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 14px rgba(27, 67, 50, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #d8f3dc;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #d8e6df;
        border-left: 5px solid #2d6a4f;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .kpi-card.accent-amber {
        border-left-color: #d97706;
    }
    .kpi-card.accent-blue {
        border-left-color: #0284c7;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #52606d;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #102a43;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        margin-top: 0.25rem;
        font-weight: 600;
    }
    .badge-sig {
        color: #15803d;
        background: #dcfce7;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        display: inline-block;
    }
    .badge-nonsig {
        color: #92400e;
        background: #fef3c7;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        display: inline-block;
    }
    .interp-box {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 5px solid #16a34a;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        color: #14532d;
        margin-top: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🌿 Analisis Sidik Ragam (ANOVA) — RAL & RAK</h1>
        <p>Otomatisasi pembersihan Excel/CSV, uji asumsi singkat, multi-variabel, uji lanjut (Tukey HSD, BNT/LSD, Duncan), dan ekspor laporan.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

source_label = "Data Contoh Bawaan"

with st.sidebar:
    st.header("⚙️ Pengaturan Analisis")
    design = st.radio("Rancangan Percobaan", ["RAL", "RAK"], horizontal=True)
    alpha = st.selectbox("Taraf Nyata (α)", [0.05, 0.01], index=0)
    posthoc_method = st.selectbox(
        "Metode Uji Lanjut",
        ["Tukey HSD", "BNT / LSD", "Duncan"],
        index=0,
    )
    data_layout = st.radio(
        "Struktur Tabel Data",
        ["Kolom Rapi (Long)", "Tabel Matriks (Wide)"],
        help="Pilih 'Tabel Matriks (Wide)' jika perlakuan atau ulangan tersebar di banyak kolom.",
    )
    show_raw_top = st.checkbox("Tampilkan Data Mentah di atas hasil", value=False)

    st.divider()
    uploaded = st.file_uploader("📂 Upload File (.xlsx atau .csv)", type=["xlsx", "csv"])
    if uploaded is not None:
        if uploaded.name.lower().endswith(".csv"):
            uploaded.seek(0)
            raw_df = pd.read_csv(uploaded)
            df = raw_df.copy()
            source_label = f"File CSV: {uploaded.name}"
        else:
            xl = pd.ExcelFile(uploaded)
            selected_sheet = st.selectbox("Pilih Sheet Excel", xl.sheet_names)
            raw_df = load_raw_excel(uploaded, sheet_name=selected_sheet)
            df = load_clean_excel(uploaded, sheet_name=selected_sheet)
            source_label = f"Excel: {uploaded.name} — Sheet: {selected_sheet}"
    else:
        st.info("Belum ada file diunggah — memakai data contoh.")
        raw_df = get_sample_data(design)
        df = raw_df.copy()

with st.expander(f"📋 Data Mentah ({source_label}) — {raw_df.shape[0]} baris × {raw_df.shape[1]} kolom", expanded=show_raw_top):
    st.dataframe(raw_df, use_container_width=True, hide_index=True)

columns = list(df.columns)
melted_df = None

if data_layout == "Tabel Matriks (Wide)":
    st.subheader("🔄 Konversi Tabel Matriks ke Format Analisis")
    w1, w2 = st.columns(2)
    with w1:
        id_col = st.selectbox(
            "Kolom Label Baris (Kelompok / Ulangan / Perlakuan)",
            columns,
            index=0,
        )
    other_cols = [c for c in columns if c != id_col]
    with w2:
        val_cols = st.multiselect(
            "Pilih Kolom Nilai Angka yang Digabung",
            other_cols,
            default=other_cols,
        )

    melted_df = pivot_wide_to_long(
        df=df,
        id_col=id_col,
        value_cols=val_cols,
        var_name="Faktor_Kolom",
        value_name="Nilai_Respon",
    )

    m1, m2, m3 = st.columns(3)
    m_opts = [id_col, "Faktor_Kolom"]
    with m1:
        treatment_col = st.selectbox("Kolom Perlakuan", m_opts, index=0)
    with m2:
        response_col = "Nilai_Respon"
        st.text_input("Kolom Variabel Respon (Angka)", value=response_col, disabled=True)
    with m3:
        block_col = None
        if design == "RAK":
            rem_opts = [c for c in m_opts if c != treatment_col]
            block_col = st.selectbox(
                "Kolom Kelompok / Blok",
                rem_opts,
                index=0 if rem_opts else None,
            )
    df_to_analyze = melted_df
    batch_candidates = ["Nilai_Respon"]
else:
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        default_trt = 0
        for cand in ["Perlakuan", "Treatment", "Perlakuan_Utama"]:
            if cand in columns:
                default_trt = columns.index(cand)
                break
        treatment_col = st.selectbox("Kolom Perlakuan", columns, index=default_trt)

    with col_b:
        num_cands = [c for c in columns if c != treatment_col]
        default_resp_idx = 0
        for cand in ["Hasil_Panen_tha", "Hasil", "Respon", "Tinggi_Tanaman_cm", "Y", "Nilai"]:
            if cand in num_cands:
                default_resp_idx = num_cands.index(cand)
                break
        response_col = st.selectbox(
            "Kolom Variabel Respon (Angka)",
            num_cands if num_cands else columns,
            index=default_resp_idx if num_cands else 0,
        )

    with col_c:
        block_col = None
        if design == "RAK":
            cand_blocks = [c for c in columns if c not in [treatment_col, response_col]]
            default_blk = 0
            for cand in ["Kelompok", "Blok", "Block", "Ulangan"]:
                if cand in cand_blocks:
                    default_blk = cand_blocks.index(cand)
                    break
            block_col = st.selectbox(
                "Kolom Kelompok / Blok",
                cand_blocks,
                index=default_blk if cand_blocks else None,
            )
    df_to_analyze = df
    excluded_from_batch = [treatment_col] + ([block_col] if block_col else [])
    batch_candidates = detect_numeric_response_columns(df, exclude_cols=excluded_from_batch)
    if response_col not in batch_candidates and response_col != treatment_col:
        batch_candidates = [response_col] + batch_candidates

try:
    res = run_anova_ral_rak(
        df=df_to_analyze,
        design=design,
        treatment_col=treatment_col,
        response_col=response_col,
        block_col=block_col,
        alpha=alpha,
        posthoc_method=posthoc_method,
    )

    if res["warnings"]:
        for w_msg in res["warnings"]:
            st.warning(f"⚠️ {w_msg}")

    p_val = res["p_treat"]
    p_display = "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"
    status_html = (
        '<span class="kpi-sub badge-sig">✓ Berpengaruh Nyata</span>'
        if res["is_sig"]
        else '<span class="kpi-sub badge-nonsig">• Tidak Berpengaruh Nyata</span>'
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">Rancangan</div>
                <div class="kpi-value">{design}</div>
                <div class="kpi-sub" style="color:#2d6a4f;">α = {alpha}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="kpi-card accent-blue">
                <div class="kpi-label">Jumlah Perlakuan</div>
                <div class="kpi-value">{len(res["summary_df"])}</div>
                <div class="kpi-sub" style="color:#0284c7;">N = {len(res["clean_df"])} unit</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="kpi-card">
                <div class="kpi-label">F Hitung Perlakuan</div>
                <div class="kpi-value">{res["f_treat"]:.2f}</div>
                <div class="kpi-sub" style="color:#52606d;">F₀.₀₅ = {res["f_crit_05"]:.2f}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="kpi-card {'accent-amber' if not res['is_sig'] else ''}">
                <div class="kpi-label">p-value Perlakuan</div>
                <div class="kpi-value">{p_display}</div>
                {status_html}
            </div>""",
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            f"""<div class="kpi-card accent-blue">
                <div class="kpi-label">KK (CV %)</div>
                <div class="kpi-value">{res["kk_pct"]:.2f}%</div>
                <div class="kpi-sub" style="color:#52606d;">Rataan: {res["grand_mean"]:.2f}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 ANOVA & Ringkasan",
        "📈 Rata-rata & Uji Lanjut",
        "📑 Multi-Variabel",
        "📁 Data & Unduh",
    ])

    batch_df = None

    with tab1:
        st.subheader("Tabel Sidik Ragam (ANOVA)")
        st.dataframe(res["anova_df"], use_container_width=True, hide_index=True)

        st.subheader("🧪 Uji Asumsi Singkat")
        a_cols = st.columns(2)
        assump = res["assumptions"]
        with a_cols[0]:
            icon_sw = "✅" if assump["shapiro_ok"] else "⚠️"
            st.info(
                f"{icon_sw} **Normalitas Residual (Shapiro-Wilk):** {assump['shapiro_status']} "
                f"(p = {assump['shapiro_p']}, α = {alpha})"
            )
        with a_cols[1]:
            icon_lev = "✅" if assump["levene_ok"] else "⚠️"
            st.info(
                f"{icon_lev} **Homogenitas Ragam (Levene):** {assump['levene_status']} "
                f"(p = {assump['levene_p']}, α = {alpha})"
            )

        st.subheader("Interpretasi Singkat")
        st.markdown(f'<div class="interp-box">{res["kesimpulan"]}</div>', unsafe_allow_html=True)

        st.subheader("📝 Teks Siap Salin untuk Laporan / Pembahasan")
        st.caption(f"Disusun otomatis berdasarkan uji lanjut {res['posthoc_method']} — tinggal salin ke dokumen laporan.")
        st.code(res["teks_laporan"], language=None)

    with tab2:
        st.subheader(f"Rata-rata per Perlakuan & Notasi ({res['posthoc_method']})")
        st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)

        st.markdown("**🎨 Kustomisasi Cepat Grafik**")
        g1, g2, g3 = st.columns(3)
        with g1:
            orient = st.radio("Orientasi Batang", ["Vertikal", "Horizontal"], horizontal=True)
        with g2:
            sort_mode = st.selectbox("Urutan Batang", ["Tertinggi → Terendah", "Urutan Data Asli"], index=0)
        with g3:
            custom_y_label = st.text_input("Label / Satuan Sumbu Respon", value=response_col)

        s_df = res["summary_df"].copy()
        if sort_mode == "Urutan Data Asli":
            orig_order = list(dict.fromkeys(res["clean_df"][treatment_col].astype(str)))
            order_rank = {name: idx for idx, name in enumerate(orig_order)}
            s_df["_ord"] = s_df["Perlakuan"].map(lambda x: order_rank.get(str(x), 999))
            s_df = s_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

        labels = s_df["Perlakuan"].astype(str).tolist()
        means = s_df["Rata-rata"].astype(float).tolist()
        errs = s_df["SE (pooled)"].astype(float).tolist()
        notations = s_df["Notasi"].astype(str).tolist()
        max_mean_val = max(means) if means else 0.0
        colors = [
            "#2d6a4f" if abs(m_val - max_mean_val) < 1e-9 else "#52b788"
            for m_val in means
        ]

        fig, ax = plt.subplots(figsize=(8, 4.3))
        max_top = max([m + e for m, e in zip(means, errs)] or [1.0])

        if orient == "Horizontal":
            y_pos = list(range(len(labels)))
            bars = ax.barh(
                y_pos, means, xerr=errs, capsize=4,
                color=colors, edgecolor="#1b4332", linewidth=0.9,
            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_title(
                f"Rata-rata {custom_y_label} per Perlakuan ({design} — {res['posthoc_method']})",
                fontsize=11.5, fontweight="bold", color="#1b4332",
            )
            ax.set_xlabel(custom_y_label, fontsize=10)
            ax.set_ylabel(treatment_col, fontsize=10)
            ax.set_xlim(0, max_top * 1.22 if max_top > 0 else 1.0)
            ax.grid(axis="x", linestyle="--", alpha=0.35)

            for bar, m_val, e_val, note in zip(bars, means, errs, notations):
                ax.text(
                    m_val + e_val + (max_top * 0.02),
                    bar.get_y() + bar.get_height() / 2,
                    f"{m_val:.2f} {note}",
                    ha="left", va="center",
                    fontsize=9.5, fontweight="bold", color="#102a43",
                )
        else:
            bars = ax.bar(
                labels, means, yerr=errs, capsize=5,
                color=colors, edgecolor="#1b4332", linewidth=0.9,
            )
            ax.set_title(
                f"Rata-rata {custom_y_label} per Perlakuan ({design} — {res['posthoc_method']})",
                fontsize=11.5, fontweight="bold", color="#1b4332",
            )
            ax.set_xlabel(treatment_col, fontsize=10)
            ax.set_ylabel(custom_y_label, fontsize=10)
            ax.set_ylim(0, max_top * 1.18 if max_top > 0 else 1.0)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

            for bar, m_val, e_val, note in zip(bars, means, errs, notations):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    m_val + e_val + (max_top * 0.025),
                    f"{m_val:.2f} {note}",
                    ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color="#102a43",
                )

        plt.tight_layout()
        st.pyplot(fig)

        img_buf = BytesIO()
        fig.savefig(img_buf, format="png", dpi=300, bbox_inches="tight")
        img_buf.seek(0)
        plt.close(fig)

        st.download_button(
            label="🖼️ Unduh Grafik PNG (300 DPI)",
            data=img_buf.getvalue(),
            file_name=f"grafik_{design.lower()}_{res['posthoc_method'].lower().replace(' ', '_').replace('/', '_')}.png",
            mime="image/png",
        )

        st.subheader(f"Detail Pasangan Uji Lanjut ({res['posthoc_method']})")
        st.dataframe(res["tukey_df"], use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("📑 Rekap Multi-Variabel Respon Sekaligus")
        selected_batch = st.multiselect(
            "Pilih Kolom Variabel Respon yang Ingin Direkap",
            options=batch_candidates,
            default=batch_candidates,
        )
        if selected_batch:
            batch_df = run_batch_anova(
                df=df_to_analyze,
                design=design,
                treatment_col=treatment_col,
                response_cols=selected_batch,
                block_col=block_col,
                alpha=alpha,
                posthoc_method=posthoc_method,
            )
            st.dataframe(batch_df, use_container_width=True, hide_index=True)
        else:
            st.info("Pilih minimal satu variabel respon untuk melihat rekap multi-variabel.")

    with tab4:
        st.subheader("1. Data Mentah Excel / Sumber")
        st.caption(source_label)
        st.dataframe(raw_df, use_container_width=True, hide_index=True)

        if melted_df is not None:
            st.subheader("2. Hasil Konversi Format Panjang (Long)")
            st.dataframe(melted_df, use_container_width=True, hide_index=True)

        st.subheader("3. Data Bersih yang Dianalisis")
        st.dataframe(res["clean_df"], use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            xlsx_bytes = export_results_excel(res, raw_df=raw_df, batch_df=batch_df)
            st.download_button(
                label="⬇️ Unduh Laporan Lengkap (.xlsx)",
                data=xlsx_bytes,
                file_name=f"hasil_anova_{design.lower()}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with d2:
            csv_bytes = res["anova_df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📄 Unduh Tabel ANOVA (.csv)",
                data=csv_bytes,
                file_name=f"tabel_anova_{design.lower()}.csv",
                mime="text/csv",
            )

except Exception as e:
    st.error(f"Terjadi kendala saat menghitung: {e}")