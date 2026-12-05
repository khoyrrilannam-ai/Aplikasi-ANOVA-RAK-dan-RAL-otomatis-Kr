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


def _compact_letter_display(means_desc: list[tuple[str, float]], tukey_df: pd.DataFrame) -> dict[str, str]:
    """Menghasilkan notasi huruf sederhana (a, b, c...) dari pasangan yang tidak berbeda nyata."""
    if not means_desc:
        return {}

    non_sig_pairs: set[tuple[str, str]] = set()
    if tukey_df is not None and not tukey_df.empty and "reject" in tukey_df.columns:
        for _, r in tukey_df.iterrows():
            if not bool(r["reject"]):
                g1, g2 = str(r["group1"]), str(r["group2"])
                non_sig_pairs.add((g1, g2))
                non_sig_pairs.add((g2, g1))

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


def run_anova_ral_rak(
    df: pd.DataFrame,
    design: str,
    treatment_col: str,
    response_col: str,
    block_col: str | None = None,
    alpha: float = 0.05,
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

    tukey_res = pairwise_tukeyhsd(endog=y, groups=clean[treatment_col], alpha=alpha)
    tukey_df = pd.DataFrame(
        data=tukey_res._results_table.data[1:],
        columns=tukey_res._results_table.data[0],
    )

    raw_means = []
    for name, g in treat_groups:
        raw_means.append((
            name,
            float(g.mean()),
            int(g.count()),
            float(g.std(ddof=1)) if g.count() > 1 else 0.0,
        ))
    raw_means.sort(key=lambda x: x[1], reverse=True)

    letters_map = _compact_letter_display([(m[0], m[1]) for m in raw_means], tukey_df)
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

    return {
        "anova_df": anova_df,
        "summary_df": summary_df,
        "tukey_df": tukey_df,
        "grand_mean": grand_mean,
        "p_treat": p_treat,
        "f_treat": f_treat,
        "f_crit_05": f_crit_05,
        "f_crit_01": f_crit_01,
        "kk_pct": kk_pct,
        "is_sig": is_sig,
        "kesimpulan": kesimpulan,
        "clean_df": clean,
    }


def export_results_excel(res: dict, raw_df: pd.DataFrame | None = None) -> bytes:
    """Mengemas hasil ANOVA, rata-rata Tukey, detail pasangan Tukey, dan data ke file .xlsx."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        res["anova_df"].to_excel(writer, sheet_name="Tabel_ANOVA", index=False)
        res["summary_df"].to_excel(writer, sheet_name="Rata_Rata_Tukey", index=False)
        res["tukey_df"].to_excel(writer, sheet_name="Detail_Tukey_HSD", index=False)
        res["clean_df"].to_excel(writer, sheet_name="Data_Bersih", index=False)
        if raw_df is not None:
            raw_df.to_excel(writer, sheet_name="Data_Mentah_Excel", index=False)
    buf.seek(0)
    return buf.getvalue()