from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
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
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    .hero-banner {
        background: linear-gradient(125deg, #143628 0%, #1f513b 52%, #2d6a4f 100%);
        padding: 1.45rem 1.75rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.15rem;
        box-shadow: 0 8px 24px rgba(20, 54, 40, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(6px);
        color: #e9f5ee;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.015em;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.92rem;
        color: #d8f3dc;
        line-height: 1.45;
    }

    .step-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.1rem;
    }
    .step-pill {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.7rem 0.95rem;
        display: flex;
        align-items: center;
        gap: 0.7rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .step-num {
        width: 26px;
        height: 26px;
        border-radius: 8px;
        background: #eaf4ee;
        color: #1b4332;
        font-weight: 700;
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .step-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #1e293b;
        line-height: 1.2;
    }
    .step-desc {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.1rem;
    }

    .section-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .section-head {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.65rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2d6a4f;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        height: 100%;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(15, 23, 42, 0.06);
    }
    .kpi-card.accent-amber {
        border-top-color: #d97706;
    }
    .kpi-card.accent-blue {
        border-top-color: #0284c7;
    }
    .kpi-card.accent-teal {
        border-top-color: #0d9488;
    }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        margin-top: 0.35rem;
        font-weight: 600;
        color: #475569;
    }
    .badge-sig {
        color: #166534;
        background: #dcfce7;
        border: 1px solid #bbf7d0;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        display: inline-block;
        font-size: 0.74rem;
    }
    .badge-nonsig {
        color: #92400e;
        background: #fef3c7;
        border: 1px solid #fde68a;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        display: inline-block;
        font-size: 0.74rem;
    }

    .assump-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .assump-card.ok {
        background: #f0fdf4;
        border-color: #bbf7d0;
    }
    .assump-card.warn {
        background: #fffbeb;
        border-color: #fde68a;
    }
    .assump-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #334155;
        margin-bottom: 0.25rem;
    }
    .assump-val {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
    }
    .assump-note {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.2rem;
    }

    .interp-box {
        background: linear-gradient(90deg, #f0fdf4 0%, #f7fee7 100%);
        border: 1px solid #bbf7d0;
        border-left: 5px solid #16a34a;
        border-radius: 12px;
        padding: 0.95rem 1.2rem;
        color: #14532d;
        margin-top: 0.5rem;
        margin-bottom: 0.85rem;
        font-size: 0.93rem;
        line-height: 1.5;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: #f1f5f9;
        padding: 0.3rem;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.45rem 0.9rem;
        font-weight: 600;
        font-size: 0.86rem;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: #1b4332 !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "ui_reset_counter" not in st.session_state:
    st.session_state.ui_reset_counter = 0

rk = st.session_state.ui_reset_counter
source_label = "Data Contoh Bawaan"

with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Analisis")
    design = st.radio(
        "Rancangan Percobaan",
        ["RAL", "RAK"],
        horizontal=True,
        key=f"design_{rk}",
        help="RAL: Rancangan Acak Lengkap | RAK: Rancangan Acak Kelompok",
    )
    alpha = st.selectbox(
        "Taraf Nyata (α)",
        [0.05, 0.01],
        index=0,
        key=f"alpha_{rk}",
    )
    posthoc_method = st.selectbox(
        "Metode Uji Lanjut",
        ["Tukey HSD", "BNT / LSD", "Duncan"],
        index=0,
        key=f"posthoc_{rk}",
    )
    data_layout = st.radio(
        "Struktur Tabel Data",
        ["Kolom Rapi (Long)", "Tabel Matriks (Wide)"],
        key=f"layout_{rk}",
        help="Pilih 'Tabel Matriks (Wide)' jika perlakuan atau ulangan tersebar di banyak kolom.",
    )
    show_raw_top = st.checkbox("Tampilkan Data Mentah di atas hasil", value=False, key=f"raw_top_{rk}")

    st.divider()
    st.markdown("### 📂 Sumber Data")
    uploaded = st.file_uploader(
        "Upload File (.xlsx atau .csv)",
        type=["xlsx", "csv"],
        key=f"uploader_{rk}",
    )
    if uploaded is not None:
        if uploaded.name.lower().endswith(".csv"):
            uploaded.seek(0)
            raw_df = pd.read_csv(uploaded)
            df = raw_df.copy()
            source_label = f"File CSV: {uploaded.name}"
        else:
            xl = pd.ExcelFile(uploaded)
            selected_sheet = st.selectbox("Pilih Sheet Excel", xl.sheet_names, key=f"sheet_{rk}")
            raw_df = load_raw_excel(uploaded, sheet_name=selected_sheet)
            df = load_clean_excel(uploaded, sheet_name=selected_sheet)
            source_label = f"Excel: {uploaded.name} — Sheet: {selected_sheet}"
    else:
        st.caption("Memakai dataset contoh bawaan. Unggah file `.xlsx` atau `.csv` untuk analisis data sendiri.")
        raw_df = get_sample_data(design)
        df = raw_df.copy()

    st.divider()
    if st.button("🔄 Reset Pengaturan UI", use_container_width=True):
        st.session_state.ui_reset_counter += 1
        st.rerun()

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-eyebrow">Rancangan Percobaan Agronomi • {design} • α = {alpha}</div>
        <h1>🌿 Analisis Sidik Ragam (ANOVA) — RAL & RAK</h1>
        <p>Pemetaan data otomatis, uji asumsi residual & ragam, uji lanjut ({posthoc_method}), grafik publikasi, dan ekspor Excel multi-sheet.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="step-strip">
        <div class="step-pill">
            <div class="step-num">1</div>
            <div>
                <div class="step-title">Data & Faktor</div>
                <div class="step-desc">Pilih sumber data & tentukan kolom</div>
            </div>
        </div>
        <div class="step-pill">
            <div class="step-num">2</div>
            <div>
                <div class="step-title">ANOVA & Uji Lanjut</div>
                <div class="step-desc">Cek sidik ragam, asumsi & notasi huruf</div>
            </div>
        </div>
        <div class="step-pill">
            <div class="step-num">3</div>
            <div>
                <div class="step-title">Grafik & Ekspor</div>
                <div class="step-desc">Unduh PNG 300 DPI & laporan .xlsx</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander(
    f"📋 Pratinjau Data Mentah ({source_label}) — {raw_df.shape[0]} baris × {raw_df.shape[1]} kolom",
    expanded=show_raw_top,
):
    st.dataframe(raw_df, use_container_width=True, hide_index=True)

columns = list(df.columns)
melted_df = None

st.markdown('<div class="section-card"><div class="section-head">🧭 Pemetaan Kolom Analisis</div>', unsafe_allow_html=True)

if data_layout == "Tabel Matriks (Wide)":
    w1, w2 = st.columns(2)
    with w1:
        id_col = st.selectbox(
            "Kolom Label Baris (Kelompok / Ulangan / Perlakuan)",
            columns,
            index=0,
            key=f"id_col_{rk}",
        )
    other_cols = [c for c in columns if c != id_col]
    with w2:
        val_cols = st.multiselect(
            "Pilih Kolom Nilai Angka yang Digabung",
            other_cols,
            default=other_cols,
            key=f"val_cols_{rk}",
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
        treatment_col = st.selectbox("Kolom Perlakuan", m_opts, index=0, key=f"wide_trt_{rk}")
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
                key=f"wide_blk_{rk}",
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
        treatment_col = st.selectbox("Kolom Perlakuan", columns, index=default_trt, key=f"long_trt_{rk}")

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
            key=f"long_resp_{rk}",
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
                key=f"long_blk_{rk}",
            )
    df_to_analyze = df
    excluded_from_batch = [treatment_col] + ([block_col] if block_col else [])
    batch_candidates = detect_numeric_response_columns(df, exclude_cols=excluded_from_batch)
    if response_col not in batch_candidates and response_col != treatment_col:
        batch_candidates = [response_col] + batch_candidates

st.markdown("</div>", unsafe_allow_html=True)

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
                <div class="kpi-sub" style="color:#2d6a4f;">Taraf nyata α = {alpha}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="kpi-card accent-blue">
                <div class="kpi-label">Perlakuan & Unit</div>
                <div class="kpi-value">{len(res["summary_df"])} Perl.</div>
                <div class="kpi-sub" style="color:#0284c7;">N = {len(res["clean_df"])} unit bersih</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="kpi-card accent-teal">
                <div class="kpi-label">F Hitung Perlakuan</div>
                <div class="kpi-value">{res["f_treat"]:.2f}</div>
                <div class="kpi-sub">F₀.₀₅ = {res["f_crit_05"]:.2f} · F₀.₀₁ = {res["f_crit_01"]:.2f}</div>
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
                <div class="kpi-sub">Rataan umum: {res["grand_mean"]:.2f}</div>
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
        st.markdown('<div class="section-card"><div class="section-head">📋 Tabel Sidik Ragam (ANOVA)</div>', unsafe_allow_html=True)
        st.dataframe(res["anova_df"], use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-head">🧪 Uji Asumsi Singkat</div>', unsafe_allow_html=True)
        a_cols = st.columns(2)
        assump = res["assumptions"]
        sw_cls = "ok" if assump["shapiro_ok"] else "warn"
        lev_cls = "ok" if assump["levene_ok"] else "warn"
        with a_cols[0]:
            icon_sw = "✅" if assump["shapiro_ok"] else "⚠️"
            st.markdown(
                f"""<div class="assump-card {sw_cls}">
                    <div class="assump-title">{icon_sw} Normalitas Residual (Shapiro-Wilk)</div>
                    <div class="assump-val">{assump['shapiro_status']}</div>
                    <div class="assump-note">p-value = {assump['shapiro_p']} (taraf α = {alpha})</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with a_cols[1]:
            icon_lev = "✅" if assump["levene_ok"] else "⚠️"
            st.markdown(
                f"""<div class="assump-card {lev_cls}">
                    <div class="assump-title">{icon_lev} Homogenitas Ragam (Levene)</div>
                    <div class="assump-val">{assump['levene_status']}</div>
                    <div class="assump-note">p-value = {assump['levene_p']} (taraf α = {alpha})</div>
                </div>""",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-head">💡 Interpretasi & Teks Siap Salin</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="interp-box">{res["kesimpulan"]}</div>', unsafe_allow_html=True)
        st.caption(f"Draf narasi otomatis berdasarkan uji lanjut {res['posthoc_method']} — siap disalin ke laporan.")
        st.code(res["teks_laporan"], language=None)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab2:
        st.markdown(
            f'<div class="section-card"><div class="section-head">📌 Rata-rata per Perlakuan & Notasi ({res["posthoc_method"]})</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-head">🎨 Visualisasi & Kustomisasi Grafik</div>', unsafe_allow_html=True)
        g1, g2, g3, g4 = st.columns([1.1, 1.3, 1.4, 1.0])
        with g1:
            orient = st.radio("Orientasi Batang", ["Vertikal", "Horizontal"], horizontal=True, key=f"orient_{rk}")
        with g2:
            sort_mode = st.selectbox(
                "Urutan Batang",
                ["Tertinggi → Terendah", "Urutan Data Asli"],
                index=0,
                key=f"sort_{rk}",
            )
        with g3:
            custom_y_label = st.text_input("Label / Satuan Sumbu Respon", value=response_col, key=f"ylabel_{rk}")
        with g4:
            show_se = st.checkbox("Tampilkan Galat Baku (SE)", value=True, key=f"se_{rk}")

        s_df = res["summary_df"].copy()
        if sort_mode == "Urutan Data Asli":
            orig_order = list(dict.fromkeys(res["clean_df"][treatment_col].astype(str)))
            order_rank = {name: idx for idx, name in enumerate(orig_order)}
            s_df["_ord"] = s_df["Perlakuan"].map(lambda x: order_rank.get(str(x), 999))
            s_df = s_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

        labels = s_df["Perlakuan"].astype(str).tolist()
        means = s_df["Rata-rata"].astype(float).tolist()
        errs = s_df["SE (pooled)"].astype(float).tolist() if show_se else [0.0] * len(means)
        notations = s_df["Notasi"].astype(str).tolist()
        max_mean_val = max(means) if means else 0.0
        colors = [
            "#1b4332" if abs(m_val - max_mean_val) < 1e-9 else "#52b788"
            for m_val in means
        ]

        plt.rcParams["font.sans-serif"] = "DejaVu Sans"
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")

        max_top = max([m + e for m, e in zip(means, errs)] or [1.0])

        if orient == "Horizontal":
            y_pos = list(range(len(labels)))
            bars = ax.barh(
                y_pos,
                means,
                xerr=errs if show_se else None,
                capsize=4,
                height=0.58,
                color=colors,
                edgecolor="#143628",
                linewidth=0.85,
                error_kw={"ecolor": "#334155", "lw": 1.1},
            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=9.5, color="#1e293b")
            ax.invert_yaxis()
            ax.set_title(
                f"Rata-rata {custom_y_label} per Perlakuan ({design} — {res['posthoc_method']})",
                fontsize=11.5,
                fontweight="bold",
                color="#143628",
                loc="left",
                pad=10,
            )
            ax.set_xlabel(custom_y_label, fontsize=9.5, fontweight="bold", color="#334155")
            ax.set_ylabel(treatment_col, fontsize=9.5, fontweight="bold", color="#334155")
            ax.set_xlim(0, max_top * 1.24 if max_top > 0 else 1.0)
            ax.grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")
            ax.set_axisbelow(True)

            for bar, m_val, e_val, note in zip(bars, means, errs, notations):
                ax.text(
                    m_val + e_val + (max_top * 0.02),
                    bar.get_y() + bar.get_height() / 2,
                    f"{m_val:.2f} {note}",
                    ha="left",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="#0f172a",
                )
        else:
            bars = ax.bar(
                labels,
                means,
                yerr=errs if show_se else None,
                capsize=5,
                width=0.55,
                color=colors,
                edgecolor="#143628",
                linewidth=0.85,
                error_kw={"ecolor": "#334155", "lw": 1.1},
            )
            ax.set_title(
                f"Rata-rata {custom_y_label} per Perlakuan ({design} — {res['posthoc_method']})",
                fontsize=11.5,
                fontweight="bold",
                color="#143628",
                loc="left",
                pad=10,
            )
            ax.set_xlabel(treatment_col, fontsize=9.5, fontweight="bold", color="#334155")
            ax.set_ylabel(custom_y_label, fontsize=9.5, fontweight="bold", color="#334155")
            ax.tick_params(axis="x", colors="#1e293b", labelsize=9.5)
            ax.tick_params(axis="y", colors="#475569", labelsize=9)
            ax.set_ylim(0, max_top * 1.2 if max_top > 0 else 1.0)
            ax.grid(axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")
            ax.set_axisbelow(True)

            for bar, m_val, e_val, note in zip(bars, means, errs, notations):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    m_val + e_val + (max_top * 0.025),
                    f"{m_val:.2f} {note}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#0f172a",
                )

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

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
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            f'<div class="section-card"><div class="section-head">🔍 Detail Pasangan Uji Lanjut ({res["posthoc_method"]})</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(res["tukey_df"], use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="section-card"><div class="section-head">📑 Rekap Multi-Variabel Respon Sekaligus</div>', unsafe_allow_html=True)
        selected_batch = st.multiselect(
            "Pilih Kolom Variabel Respon yang Ingin Direkap",
            options=batch_candidates,
            default=batch_candidates,
            key=f"batch_sel_{rk}",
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
        st.markdown("</div>", unsafe_allow_html=True)

    with tab4:
        st.markdown('<div class="section-card"><div class="section-head">📦 Unduh Hasil & Pratinjau Dataset</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            xlsx_bytes = export_results_excel(res, raw_df=raw_df, batch_df=batch_df)
            st.download_button(
                label="⬇️ Unduh Laporan Lengkap (.xlsx)",
                data=xlsx_bytes,
                file_name=f"hasil_anova_{design.lower()}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with d2:
            csv_bytes = res["anova_df"].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📄 Unduh Tabel ANOVA (.csv)",
                data=csv_bytes,
                file_name=f"tabel_anova_{design.lower()}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-head">1. Data Mentah Sumber</div>', unsafe_allow_html=True)
        st.caption(source_label)
        st.dataframe(raw_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if melted_df is not None:
            st.markdown('<div class="section-card"><div class="section-head">2. Hasil Konversi Format Panjang (Long)</div>', unsafe_allow_html=True)
            st.dataframe(melted_df, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-card"><div class="section-head">3. Data Bersih yang Dianalisis</div>', unsafe_allow_html=True)
        st.dataframe(res["clean_df"], use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

except Exception as e:
    st.error(f"Terjadi kendala saat menghitung: {e}")