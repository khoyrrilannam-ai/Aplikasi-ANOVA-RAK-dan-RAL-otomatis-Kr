from io import BytesIO
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def _format_p_str(p: float | None) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


def _format_num_4(val: float | int | None) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.4f}"


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    """Membersihkan angka yang mungkin memakai koma desimal atau satuan teks."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s = (
        series.astype(str)
        .str.strip()
        .str.replace("\u00a0", "", regex=False)
    )
    s = s.where(~s.str.contains(",", na=False), s.str.replace(",", ".", regex=False))
    return pd.to_numeric(s, errors="coerce")


def load_raw_excel(uploaded_file, sheet_name: str | None = None) -> pd.DataFrame:
    """Membaca data mentah Excel apa adanya (dengan deteksi baris header otomatis ringan)."""
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    preview = pd.read_excel(uploaded_file, sheet_name=sheet_name, header=None, nrows=25)
    header_row = 0

    for idx, row in preview.iterrows():
        non_null = [str(v).strip() for v in row if pd.notna(v) and str(v).strip() != ""]
        if len(non_null) >= 2 and all(len(x) <= 45 for x in non_null):
            if idx + 1 < len(preview):
                next_non_null = [
                    str(v).strip()
                    for v in preview.iloc[idx + 1]
                    if pd.notna(v) and str(v).strip() != ""
                ]
                if len(next_non_null) >= 2:
                    header_row = idx
                    break

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    raw_df = pd.read_excel(uploaded_file, sheet_name=sheet_name, header=header_row)
    raw_df = raw_df.dropna(how="all").reset_index(drop=True)
    return raw_df


def load_clean_excel(uploaded_file, sheet_name: str | None = None) -> pd.DataFrame:
    """Membaca file Excel dengan deteksi baris header otomatis dan pembersihan baris ringkasan."""
    df = load_raw_excel(uploaded_file, sheet_name=sheet_name)

    unnamed_empty = [
        c for c in df.columns if str(c).startswith("Unnamed:") and df[c].isna().all()
    ]
    if unnamed_empty:
        df = df.drop(columns=unnamed_empty)

    if len(df) > 0:
        first_col = df.columns[0]
        mask_summary = (
            df[first_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.startswith(("total", "rata-rata", "rata rata", "rerata", "mean", "jumlah", "sd", "kk", "se"))
        )
        df = df[~mask_summary].reset_index(drop=True)

    return df


def pivot_wide_to_long(
    df: pd.DataFrame,
    id_col: str,
    value_cols: list[str],
    var_name: str = "Perlakuan",
    value_name: str = "Nilai_Respon",
) -> pd.DataFrame:
    """Mengubah tabel format lebar (wide) menjadi format panjang (long) siap ANOVA."""
    if not value_cols:
        raise ValueError("Pilih minimal 2 kolom nilai untuk diubah ke format panjang.")
    melted = df.melt(
        id_vars=[id_col],
        value_vars=value_cols,
        var_name=var_name,
        value_name=value_name,
    )
    melted[value_name] = _clean_numeric_series(melted[value_name])
    melted = melted.dropna(subset=[id_col, value_name]).reset_index(drop=True)
    melted[id_col] = melted[id_col].astype(str).str.strip()
    melted[var_name] = melted[var_name].astype(str).str.strip()
    return melted


def get_sample_data(design: str = "RAK") -> pd.DataFrame:
    if design == "RAL":
        data = {
            "Perlakuan": [
                "P0 (Kontrol)", "P0 (Kontrol)", "P0 (Kontrol)", "P0 (Kontrol)",
                "P1 (Dosis Rendah)", "P1 (Dosis Rendah)", "P1 (Dosis Rendah)", "P1 (Dosis Rendah)",
                "P2 (Dosis Sedang)", "P2 (Dosis Sedang)", "P2 (Dosis Sedang)", "P2 (Dosis Sedang)",
                "P3 (Dosis Tinggi)", "P3 (Dosis Tinggi)", "P3 (Dosis Tinggi)", "P3 (Dosis Tinggi)",
            ],
            "Ulangan": ["U1", "U2", "U3", "U4"] * 4,
            "Hasil_Panen_tha": [
                18.2, 17.9, 18.6, 18.1,
                21.4, 22.0, 21.1, 21.8,
                25.6, 26.1, 25.2, 25.9,
                24.1, 24.5, 23.8, 24.3,
            ],
            "Tinggi_Tanaman_cm": [
                74.5, 73.0, 75.8, 74.2,
                81.2, 82.5, 80.4, 81.9,
                89.4, 90.8, 88.6, 90.1,
                86.5, 87.2, 85.9, 86.8,
            ],
        }
    else:
        data = {
            "Kelompok": ["Kelompok 1", "Kelompok 2", "Kelompok 3", "Kelompok 4"] * 4,
            "Perlakuan": (
                ["D1 (Pupuk A)"] * 4
                + ["D2 (Pupuk B)"] * 4
                + ["D3 (Pupuk C)"] * 4
                + ["D4 (Kombinasi)"] * 4
            ),
            "Hasil_Panen_tha": [
                19.5, 21.0, 18.9, 20.1,
                23.6, 25.1, 23.0, 24.3,
                26.8, 28.2, 26.1, 27.4,
                28.5, 29.8, 27.9, 29.1,
            ],
            "Tinggi_Tanaman_cm": [
                75.4, 79.0, 74.4, 78.1,
                83.9, 87.5, 82.9, 86.6,
                90.6, 94.2, 89.6, 93.3,
                93.4, 97.0, 92.4, 96.1,
            ],
        }
    return pd.DataFrame(data)


def detect_numeric_response_columns(df: pd.DataFrame, exclude_cols: list[str] | None = None) -> list[str]:
    """Mendeteksi kolom yang berisi data numerik (termasuk angka berkoma desimal)."""
    excluded = set(exclude_cols or [])
    num_cols: list[str] = []
    for col in df.columns:
        if col in excluded:
            continue
        cleaned = _clean_numeric_series(df[col])
        non_empty = df[col].dropna()
        if len(non_empty) > 0 and cleaned.notna().sum() >= max(2, int(0.6 * len(non_empty))):
            num_cols.append(col)
    return num_cols


def _compact_letter_display(
    means_desc: list[tuple[str, float]],
    non_sig_pairs: set[tuple[str, str]],
) -> dict[str, str]:
    """Menghasilkan notasi huruf sederhana (a, b, c...) dari pasangan yang tidak berbeda nyata."""
    if not means_desc:
        return {}

    def are_same(a: str, b: str) -> bool:
        return a == b or ((a, b) in non_sig_pairs)

    letters = "abcdefghijklmnopqrstuvwxyz"
    groups_of_items: list[list[str]] = []
    for item, _ in means_desc:
        placed = False
        for grp in groups_of_items:
            if all(are_same(item, member) for member in grp):
                grp.append(item)
                placed = True
                break
        if not placed:
            groups_of_items.append([item])

    item_letters: dict[str, list[str]] = {item: [] for item, _ in means_desc}
    for idx, grp in enumerate(groups_of_items):
        ch = letters[idx % len(letters)]
        for item in grp:
            item_letters[item].append(ch)

    return {k: "".join(v) if v else "a" for k, v in item_letters.items()}


def _run_posthoc(
    y: np.ndarray,
    groups: pd.Series,
    ordered_stats: list[tuple[str, float, int, float]],
    ms_error: float,
    df_error: int,
    alpha: float,
    method: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Menjalankan uji lanjut Tukey HSD, BNT / LSD, atau Duncan."""
    method_norm = method.strip().lower()

    if "bnt" in method_norm or "lsd" in method_norm:
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df_error))
        mean_map = {name: m_val for name, m_val, _, _ in ordered_stats}
        n_map = {name: n_val for name, _, n_val, _ in ordered_stats}
        names = [x[0] for x in ordered_stats]

        pair_rows = []
        non_sig_pairs: set[tuple[str, str]] = set()
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                g1, g2 = names[i], names[j]
                m1, m2 = mean_map[g1], mean_map[g2]
                n1, n2 = n_map[g1], n_map[g2]
                diff = abs(m1 - m2)
                se_diff = float(np.sqrt(ms_error * (1.0 / n1 + 1.0 / n2)))
                bnt_val = t_crit * se_diff
                p_pair = float(2.0 * stats.t.sf(diff / se_diff, df_error)) if se_diff > 1e-15 else 0.0
                reject = bool(p_pair < alpha)
                if not reject:
                    non_sig_pairs.add((g1, g2))
                    non_sig_pairs.add((g2, g1))
                pair_rows.append({
                    "group1": g1,
                    "group2": g2,
                    "meandiff": round(m1 - m2, 4),
                    "bnt_batas": round(bnt_val, 4),
                    "p-adj": round(p_pair, 4),
                    "reject": reject,
                })

        letters_map = _compact_letter_display([(x[0], x[1]) for x in ordered_stats], non_sig_pairs)
        return pd.DataFrame(pair_rows), letters_map

    if "duncan" in method_norm:
        mean_map = {name: m_val for name, m_val, _, _ in ordered_stats}
        n_map = {name: n_val for name, _, n_val, _ in ordered_stats}
        names = [x[0] for x in ordered_stats]
        k_items = len(names)

        crit_by_span: dict[int, float] = {}
        for r in range(2, k_items + 1):
            alpha_r = 1.0 - ((1.0 - alpha) ** (r - 1))
            if hasattr(stats, "studentized_range"):
                q_r = float(stats.studentized_range.ppf(1.0 - alpha_r, r, df_error))
            else:
                q_r = float(stats.t.ppf(1.0 - alpha_r / 2.0, df_error) * np.sqrt(2.0))
            crit_by_span[r] = q_r

        rejected_matrix: dict[tuple[int, int], bool] = {}
        span_limit_map: dict[tuple[int, int], tuple[int, float]] = {}

        for span in range(k_items, 1, -1):
            for i in range(0, k_items - span + 1):
                j = i + span - 1
                g1, g2 = names[i], names[j]
                m1, m2 = mean_map[g1], mean_map[g2]
                n1, n2 = n_map[g1], n_map[g2]
                diff = abs(m1 - m2)
                se_pair = float(np.sqrt(ms_error * 0.5 * (1.0 / n1 + 1.0 / n2)))
                shortest_sig_range = crit_by_span[span] * se_pair
                span_limit_map[(i, j)] = (span, shortest_sig_range)

                has_wider_nonsig = any(
                    (not rejected_matrix.get((a, b), True))
                    for a in range(0, i + 1)
                    for b in range(j, k_items)
                    if (a, b) != (i, j) and (b - a + 1) > span
                )
                rejected_matrix[(i, j)] = False if has_wider_nonsig else bool(diff > shortest_sig_range)

        pair_rows = []
        non_sig_pairs: set[tuple[str, str]] = set()
        for i in range(k_items):
            for j in range(i + 1, k_items):
                g1, g2 = names[i], names[j]
                m1, m2 = mean_map[g1], mean_map[g2]
                span, batas_val = span_limit_map[(i, j)]
                reject = rejected_matrix[(i, j)]
                if not reject:
                    non_sig_pairs.add((g1, g2))
                    non_sig_pairs.add((g2, g1))
                pair_rows.append({
                    "group1": g1,
                    "group2": g2,
                    "meandiff": round(m1 - m2, 4),
                    "jarak_r": int(span),
                    "batas_duncan": round(batas_val, 4),
                    "reject": reject,
                })

        letters_map = _compact_letter_display([(x[0], x[1]) for x in ordered_stats], non_sig_pairs)
        return pd.DataFrame(pair_rows), letters_map

    tukey_res = pairwise_tukeyhsd(endog=y, groups=groups, alpha=alpha)
    tukey_df = pd.DataFrame(
        data=tukey_res._results_table.data[1:],
        columns=tukey_res._results_table.data[0],
    )
    non_sig_pairs = set()
    if not tukey_df.empty and "reject" in tukey_df.columns:
        for _, r in tukey_df.iterrows():
            if not bool(r["reject"]):
                g1, g2 = str(r["group1"]), str(r["group2"])
                non_sig_pairs.add((g1, g2))
                non_sig_pairs.add((g2, g1))
    letters_map = _compact_letter_display([(x[0], x[1]) for x in ordered_stats], non_sig_pairs)
    return tukey_df, letters_map


def _f_and_p(ms_effect: float, ms_error: float, df_effect: int, df_error: int) -> tuple[float, float]:
    if ms_error <= 1e-15:
        if ms_effect > 1e-15:
            return 999999.0, 0.0
        return 0.0, 1.0
    f_val = float(ms_effect / ms_error)
    p_val = float(stats.f.sf(f_val, df_effect, df_error))
    return f_val, p_val


def _sig_label(p: float, alpha: float) -> str:
    if p < 0.01:
        return "**"
    if p < alpha:
        return "*"
    return "ns"


def _compute_assumptions(clean: pd.DataFrame, treatment_col: str, response_col: str, alpha: float) -> dict:
    """Uji asumsi singkat: Shapiro-Wilk (normalitas) dan Levene (homogenitas ragam)."""
    grouped = [g[response_col].to_numpy(dtype=float) for _, g in clean.groupby(treatment_col, sort=False)]
    residuals = np.concatenate([arr - np.mean(arr) for arr in grouped if len(arr) > 0])

    if 3 <= len(residuals) <= 5000 and np.std(residuals, ddof=1) > 1e-12:
        sw_stat, sw_p = stats.shapiro(residuals)
        sw_ok = bool(sw_p >= alpha)
        sw_status = "Normal" if sw_ok else "Perlu cek (tidak normal)"
        sw_p_str = _format_p_str(float(sw_p))
    else:
        sw_ok = True
        sw_status = "Data/varians konstan"
        sw_p_str = "—"

    valid_groups = [arr for arr in grouped if len(arr) >= 2 and np.std(arr, ddof=1) > 1e-12]
    if len(valid_groups) >= 2:
        lev_stat, lev_p = stats.levene(*valid_groups, center="mean")
        lev_ok = bool(lev_p >= alpha)
        lev_status = "Homogen" if lev_ok else "Heterogen (perlu cek)"
        lev_p_str = _format_p_str(float(lev_p))
    else:
        lev_ok = True
        lev_status = "Cukup / konstan"
        lev_p_str = "—"

    return {
        "shapiro_p": sw_p_str,
        "shapiro_ok": sw_ok,
        "shapiro_status": sw_status,
        "levene_p": lev_p_str,
        "levene_ok": lev_ok,
        "levene_status": lev_status,
    }


def _collect_data_warnings(
    df: pd.DataFrame,
    clean: pd.DataFrame,
    treatment_col: str,
    response_col: str,
    block_col: str | None = None,
) -> list[str]:
    """Mengumpulkan peringatan otomatis terkait kualitas atau struktur data."""
    warnings_list: list[str] = []
    dropped_rows = len(df) - len(clean)
    if dropped_rows > 0:
        warnings_list.append(
            f"{dropped_rows} baris diabaikan karena nilai kosong atau bukan angka valid pada kolom analisis."
        )

    raw_col = df[response_col]
    if not pd.api.types.is_numeric_dtype(raw_col):
        has_comma = raw_col.astype(str).str.contains(",", na=False).any()
        has_text = _clean_numeric_series(raw_col).isna().sum() > raw_col.isna().sum()
        if has_comma or has_text:
            warnings_list.append(
                f"Kolom '{response_col}' dibersihkan otomatis (koma desimal/teks non-angka dikonversi ke numerik)."
            )

    counts = clean.groupby(treatment_col)[response_col].count()
    if len(counts) > 0 and counts.nunique() > 1:
        warnings_list.append(
            f"Jumlah ulangan antarperlakuan tidak seimbang ({dict(counts.items())})."
        )

    if block_col:
        blk_counts = clean.groupby(block_col)[response_col].count()
        if len(blk_counts) > 0 and blk_counts.nunique() > 1:
            warnings_list.append(
                f"Jumlah data per kelompok '{block_col}' tidak seimbang ({dict(blk_counts.items())})."
            )

    return warnings_list


def _build_report_text(
    design: str,
    treatment_col: str,
    response_col: str,
    block_col: str | None,
    alpha: float,
    f_treat: float,
    f_crit_05: float,
    f_crit_01: float,
    p_treat: float,
    kk_pct: float,
    grand_mean: float,
    is_sig: bool,
    posthoc_method: str,
    summary_df: pd.DataFrame,
) -> str:
    """Menyusun teks ringkasan siap salin untuk laporan praktikum / skripsi."""
    p_text = _format_p_str(p_treat)
    p_clause = f"p {p_text}" if p_text.startswith("<") else f"p = {p_text}"
    design_full = "Rancangan Acak Lengkap (RAL)" if design == "RAL" else "Rancangan Acak Kelompok (RAK)"
    block_note = f" dengan {block_col} sebagai kelompok" if design == "RAK" and block_col else ""

    if kk_pct <= 10:
        kk_qual = "sangat baik (ketelitian percobaan tinggi)"
    elif kk_pct <= 20:
        kk_qual = "baik / sedang"
    else:
        kk_qual = "cukup tinggi (perlu perhatian pada keragaman lingkungan/galat)"

    ranking_items = [
        f"{row['Perlakuan']} ({float(row['Rata-rata']):.2f} {row['Notasi']})"
        for _, row in summary_df.iterrows()
    ]
    ranking_str = ", ".join(ranking_items)

    if p_treat < 0.01:
        sig_desc = "berpengaruh sangat nyata"
    elif is_sig:
        sig_desc = "berpengaruh nyata"
    else:
        sig_desc = "tidak berpengaruh nyata"

    top_row = summary_df.iloc[0]
    bot_row = summary_df.iloc[-1]

    if is_sig:
        lanjut_kalimat = (
            f"Berdasarkan uji lanjut {posthoc_method} pada taraf α = {alpha}, urutan rata-rata perlakuan dari tertinggi ke terendah adalah {ranking_str} "
            f"(notasi huruf yang sama menunjukkan tidak berbeda nyata). Nilai tertinggi dicapai oleh {top_row['Perlakuan']} sebesar {float(top_row['Rata-rata']):.2f}, "
            f"sedangkan terendah pada {bot_row['Perlakuan']} sebesar {float(bot_row['Rata-rata']):.2f}."
        )
    else:
        lanjut_kalimat = (
            f"Karena pengaruh perlakuan tidak nyata pada taraf α = {alpha}, perbedaan antar-rata-rata perlakuan tidak diinterpretasikan lebih lanjut; "
            f"rata-rata berkisar antara {float(bot_row['Rata-rata']):.2f} ({bot_row['Perlakuan']}) hingga {float(top_row['Rata-rata']):.2f} ({top_row['Perlakuan']})."
        )

    return (
        f"Hasil sidik ragam {design_full}{block_note} menunjukkan bahwa perlakuan {treatment_col} {sig_desc} "
        f"terhadap {response_col} (F hitung = {f_treat:.2f}; F tabel 0,05 = {f_crit_05:.2f}; F tabel 0,01 = {f_crit_01:.2f}; {p_clause}; α = {alpha}). "
        f"Nilai Koefisien Keragaman (KK) sebesar {kk_pct:.2f}% dengan rataan umum {grand_mean:.2f}, yang tergolong {kk_qual}. "
        f"{lanjut_kalimat}"
    )


def run_anova_ral_rak(
    df: pd.DataFrame,
    design: str,
    treatment_col: str,
    response_col: str,
    block_col: str | None = None,
    alpha: float = 0.05,
    posthoc_method: str = "Tukey HSD",
) -> dict:
    cols = [treatment_col, response_col] + ([block_col] if design == "RAK" and block_col else [])
    clean = df[cols].copy()
    clean[response_col] = _clean_numeric_series(clean[response_col])
    clean = clean.dropna(subset=[treatment_col, response_col])
    if design == "RAK" and block_col:
        clean = clean.dropna(subset=[block_col])

    clean[treatment_col] = clean[treatment_col].astype(str).str.strip()
    if design == "RAK" and block_col:
        clean[block_col] = clean[block_col].astype(str).str.strip()

    y = clean[response_col].to_numpy(dtype=float)
    n_total = len(y)
    if n_total < 3:
        raise ValueError("Jumlah data valid terlalu sedikit untuk analisis ANOVA.")

    grand_mean = float(np.mean(y))
    ss_total = float(np.sum((y - grand_mean) ** 2))
    df_total = n_total - 1

    treat_groups = clean.groupby(treatment_col, sort=False)[response_col]
    k_treat = treat_groups.ngroups
    if k_treat < 2:
        raise ValueError("Minimal dibutuhkan 2 perlakuan berbeda untuk ANOVA.")
    df_treat = k_treat - 1
    ss_treat = float(sum(len(g) * ((float(g.mean()) - grand_mean) ** 2) for _, g in treat_groups))

    if design == "RAK" and block_col:
        block_groups = clean.groupby(block_col, sort=False)[response_col]
        b_block = block_groups.ngroups
        if b_block < 2:
            raise ValueError("Untuk RAK, minimal dibutuhkan 2 kelompok/blok berbeda.")
        df_block = b_block - 1
        ss_block = float(sum(len(g) * ((float(g.mean()) - grand_mean) ** 2) for _, g in block_groups))
        df_error = df_total - df_treat - df_block
        ss_error_raw = ss_total - ss_treat - ss_block
    else:
        df_block = None
        ss_block = None
        df_error = df_total - df_treat
        ss_error_raw = ss_total - ss_treat

    if df_error <= 0 or ss_error_raw < -1e-7:
        raise ValueError("Derajat bebas atau jumlah kuadrat galat tidak valid. Periksa struktur data.")

    ss_error = max(0.0, float(ss_error_raw))
    ms_treat = ss_treat / df_treat
    ms_error = ss_error / df_error

    f_crit_05 = float(stats.f.ppf(1 - 0.05, df_treat, df_error))
    f_crit_01 = float(stats.f.ppf(1 - 0.01, df_treat, df_error))

    f_treat, p_treat = _f_and_p(ms_treat, ms_error, df_treat, df_error)
    kk_pct = float((np.sqrt(ms_error) / grand_mean) * 100) if grand_mean != 0 else 0.0

    rows = []
    if design == "RAK" and block_col:
        ms_block = ss_block / df_block
        f_block, p_block = _f_and_p(ms_block, ms_error, df_block, df_error)
        b_crit_05 = float(stats.f.ppf(1 - 0.05, df_block, df_error))
        b_crit_01 = float(stats.f.ppf(1 - 0.01, df_block, df_error))
        rows.append({
            "Sumber Keragaman": f"Kelompok ({block_col})",
            "db": int(df_block),
            "JK": _format_num_4(ss_block),
            "KT": _format_num_4(ms_block),
            "F Hitung": _format_num_4(f_block),
            "F Tabel (0.05)": _format_num_4(b_crit_05),
            "F Tabel (0.01)": _format_num_4(b_crit_01),
            "p-value": _format_p_str(p_block),
            "Ket": _sig_label(p_block, alpha),
        })

    rows.append({
        "Sumber Keragaman": f"Perlakuan ({treatment_col})",
        "db": int(df_treat),
        "JK": _format_num_4(ss_treat),
        "KT": _format_num_4(ms_treat),
        "F Hitung": _format_num_4(f_treat),
        "F Tabel (0.05)": _format_num_4(f_crit_05),
        "F Tabel (0.01)": _format_num_4(f_crit_01),
        "p-value": _format_p_str(p_treat),
        "Ket": _sig_label(p_treat, alpha),
    })
    rows.append({
        "Sumber Keragaman": "Galat / Error",
        "db": int(df_error),
        "JK": _format_num_4(ss_error),
        "KT": _format_num_4(ms_error),
        "F Hitung": "—",
        "F Tabel (0.05)": "—",
        "F Tabel (0.01)": "—",
        "p-value": "—",
        "Ket": "—",
    })
    rows.append({
        "Sumber Keragaman": "Total",
        "db": int(df_total),
        "JK": _format_num_4(ss_total),
        "KT": "—",
        "F Hitung": "—",
        "F Tabel (0.05)": "—",
        "F Tabel (0.01)": "—",
        "p-value": "—",
        "Ket": "—",
    })

    anova_df = pd.DataFrame(rows)

    raw_means = []
    for name, g in treat_groups:
        raw_means.append((
            name,
            float(g.mean()),
            int(g.count()),
            float(g.std(ddof=1)) if g.count() > 1 else 0.0,
        ))
    raw_means.sort(key=lambda x: x[1], reverse=True)

    posthoc_df, letters_map = _run_posthoc(
        y=y,
        groups=clean[treatment_col],
        ordered_stats=raw_means,
        ms_error=ms_error,
        df_error=df_error,
        alpha=alpha,
        method=posthoc_method,
    )
    se_mean = float(np.sqrt(ms_error / (n_total / k_treat)))

    summary_rows = []
    for name, mean_val, n_val, sd_val in raw_means:
        summary_rows.append({
            "Perlakuan": name,
            "n": int(n_val),
            "Rata-rata": round(mean_val, 4),
            "Notasi": letters_map.get(name, "a"),
            "SD": round(sd_val, 4),
            "SE (pooled)": round(se_mean, 4),
        })
    summary_df = pd.DataFrame(summary_rows)

    is_sig = p_treat < alpha
    top_row = summary_df.iloc[0]
    p_text = _format_p_str(p_treat)
    p_phrase = f"p {p_text}" if p_text.startswith("<") else f"p = {p_text}"

    if is_sig:
        kesimpulan = (
            f"Perlakuan **{treatment_col}** berpengaruh nyata terhadap **{response_col}** "
            f"(F hitung = {f_treat:.2f}, {p_phrase}, α = {alpha}, KK = {kk_pct:.2f}%). "
            f"Rata-rata tertinggi terdapat pada perlakuan **{top_row['Perlakuan']}** "
            f"({top_row['Rata-rata']:.2f} {top_row['Notasi']})."
        )
    else:
        kesimpulan = (
            f"Perlakuan **{treatment_col}** tidak berpengaruh nyata terhadap **{response_col}** "
            f"(F hitung = {f_treat:.2f}, {p_phrase}, α = {alpha}, KK = {kk_pct:.2f}%)."
        )

    teks_laporan = _build_report_text(
        design=design,
        treatment_col=treatment_col,
        response_col=response_col,
        block_col=block_col,
        alpha=alpha,
        f_treat=f_treat,
        f_crit_05=f_crit_05,
        f_crit_01=f_crit_01,
        p_treat=p_treat,
        kk_pct=kk_pct,
        grand_mean=grand_mean,
        is_sig=is_sig,
        posthoc_method=posthoc_method,
        summary_df=summary_df,
    )

    assumptions = _compute_assumptions(clean, treatment_col, response_col, alpha)
    warnings_list = _collect_data_warnings(df, clean, treatment_col, response_col, block_col)

    return {
        "anova_df": anova_df,
        "summary_df": summary_df,
        "tukey_df": posthoc_df,
        "posthoc_method": posthoc_method,
        "grand_mean": grand_mean,
        "p_treat": p_treat,
        "f_treat": f_treat,
        "f_crit_05": f_crit_05,
        "f_crit_01": f_crit_01,
        "kk_pct": kk_pct,
        "is_sig": is_sig,
        "kesimpulan": kesimpulan,
        "teks_laporan": teks_laporan,
        "assumptions": assumptions,
        "warnings": warnings_list,
        "clean_df": clean,
    }


def run_batch_anova(
    df: pd.DataFrame,
    design: str,
    treatment_col: str,
    response_cols: list[str],
    block_col: str | None = None,
    alpha: float = 0.05,
    posthoc_method: str = "Tukey HSD",
) -> pd.DataFrame:
    """Menjalankan ANOVA untuk banyak variabel respon sekaligus dan merangkum hasilnya."""
    rekap_rows = []
    for r_col in response_cols:
        try:
            out = run_anova_ral_rak(
                df=df,
                design=design,
                treatment_col=treatment_col,
                response_col=r_col,
                block_col=block_col,
                alpha=alpha,
                posthoc_method=posthoc_method,
            )
            top_row = out["summary_df"].iloc[0]
            rekap_rows.append({
                "Variabel Respon": r_col,
                "F Hitung": round(out["f_treat"], 4),
                "p-value": _format_p_str(out["p_treat"]),
                "Ket": _sig_label(out["p_treat"], alpha),
                "KK (%)": round(out["kk_pct"], 2),
                "Rataan Umum": round(out["grand_mean"], 4),
                "Terbaik": f"{top_row['Perlakuan']} ({float(top_row['Rata-rata']):.2f} {top_row['Notasi']})",
            })
        except Exception as exc:
            rekap_rows.append({
                "Variabel Respon": r_col,
                "F Hitung": "—",
                "p-value": "—",
                "Ket": "Error",
                "KK (%)": "—",
                "Rataan Umum": "—",
                "Terbaik": str(exc),
            })
    return pd.DataFrame(rekap_rows)


def export_results_excel(
    res: dict,
    raw_df: pd.DataFrame | None = None,
    batch_df: pd.DataFrame | None = None,
) -> bytes:
    """Mengemas hasil ANOVA, uji lanjut, rekap multi-variabel, dan data ke file .xlsx."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        res["anova_df"].to_excel(writer, sheet_name="Tabel_ANOVA", index=False)
        res["summary_df"].to_excel(writer, sheet_name="Rata_Rata_Uji_Lanjut", index=False)
        res["tukey_df"].to_excel(writer, sheet_name="Detail_Uji_Lanjut", index=False)
        if batch_df is not None and not batch_df.empty:
            batch_df.to_excel(writer, sheet_name="Rekap_Multi_Variabel", index=False)
        res["clean_df"].to_excel(writer, sheet_name="Data_Bersih", index=False)
        if raw_df is not None:
            raw_df.to_excel(writer, sheet_name="Data_Mentah_Excel", index=False)
    buf.seek(0)
    return buf.getvalue()