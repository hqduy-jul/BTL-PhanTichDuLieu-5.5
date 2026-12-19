from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED_COLS = {
    "patient_id", "gender", "smoker", "condition", "age",
    "bmi", "systolic_bp", "diastolic_bp", "glucose", "exercise_days",
}
COLOR_MAP = {"binh_thuong": "#0F766E", "cao_huyet_ap": "#D97706", "tieu_duong": "#B91C1C"}
LABEL_MAP = {"binh_thuong": "Bình thường", "cao_huyet_ap": "Cao huyết áp", "tieu_duong": "Tiểu đường"}


def get_project_paths() -> tuple[Path, Path, Path]:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "health_records.csv"
    charts_dir, excel_dir = base_dir / "charts", base_dir / "excel_output"
    charts_dir.mkdir(parents=True, exist_ok=True)
    excel_dir.mkdir(parents=True, exist_ok=True)
    return data_path, charts_dir, excel_dir


def load_and_clean_data(data_path: Path) -> tuple[pd.DataFrame, dict[str, int | float]]:
    df = pd.read_csv(data_path, sep=";")
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc trong CSV: {sorted(missing)}")

    raw_rows = len(df)
    for col in ["patient_id", "gender", "smoker", "condition"]:
        df[col] = df[col].astype("string").str.strip().str.lower()
    df = df.drop_duplicates().copy()
    duplicates_removed = raw_rows - len(df)

    for col in ["age", "bmi", "systolic_bp", "diastolic_bp", "glucose", "exercise_days"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before_age = len(df)
    df = df[(df["age"] > 0) & (df["age"] <= 120)].copy()
    invalid_age_removed = before_age - len(df)

    missing_bmi = int(df["bmi"].isna().sum())
    global_med = round(float(df["bmi"].median()), 1) if df["bmi"].notna().any() else float("nan")
    group_med = df.groupby("condition")["bmi"].transform("median").round(1)
    df["bmi"] = df["bmi"].fillna(group_med).fillna(global_med)

    before_core = len(df)
    df = df.dropna(subset=["bmi", "systolic_bp", "diastolic_bp", "glucose"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Không còn bản ghi hợp lệ sau khi làm sạch dữ liệu.")

    stats = {
        "raw_rows": raw_rows, "duplicates_removed": duplicates_removed,
        "invalid_age_removed": invalid_age_removed, "missing_bmi_filled": missing_bmi,
        "global_median_bmi": global_med, "missing_core_removed": before_core - len(df),
        "clean_rows": len(df),
    }
    return df, stats


def enrich_with_numpy(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    sbp = enriched["systolic_bp"].to_numpy(dtype=float)
    dbp = enriched["diastolic_bp"].to_numpy(dtype=float)
    glu = enriched["glucose"].to_numpy(dtype=float)
    bmi = enriched["bmi"].to_numpy(dtype=float)

    enriched["map_bp"] = np.round(dbp + (sbp - dbp) / 3.0, 1)
    glu_std = float(np.std(glu, ddof=1)) if len(glu) > 1 else 0.0
    enriched["glucose_zscore"] = np.round((glu - np.mean(glu)) / glu_std, 2) if glu_std > 0 else 0.0

    conditions = [
        (sbp >= 140) | (glu >= 126) | (bmi >= 30.0),
        (sbp >= 130) | (glu >= 100) | (bmi >= 25.0),
    ]
    enriched["risk_level"] = np.select(conditions, ["cao", "trung_binh"], default="thap")
    return enriched


def compute_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cond_df = df.groupby("condition", as_index=False).agg(
        so_ho_so=("patient_id", "size"), tuoi_tb=("age", "mean"), bmi_tb=("bmi", "mean"),
        huyet_ap_tt_tb=("systolic_bp", "mean"), map_tb=("map_bp", "mean"), duong_huyet_tb=("glucose", "mean"),
    ).round(1).sort_values("so_ho_so", ascending=False).reset_index(drop=True)

    smoker_df = df.groupby("smoker", as_index=False).agg(
        so_ho_so=("patient_id", "size"), huyet_ap_tt_tb=("systolic_bp", "mean"),
        duong_huyet_tb=("glucose", "mean"), van_dong_tb=("exercise_days", "mean"),
    ).round(1)

    risk_df = df.groupby("risk_level", as_index=False).agg(
        so_ho_so=("patient_id", "size"), glucose_zscore_tb=("glucose_zscore", "mean"),
    ).round(2).sort_values("so_ho_so", ascending=False).reset_index(drop=True)

    metrics = [
        ("Tuổi (năm)", "age"), ("Chỉ số BMI", "bmi"), ("Huyết áp tâm thu (mmHg)", "systolic_bp"),
        ("Huyết áp TB động mạch (MAP)", "map_bp"), ("Đường huyết (mg/dL)", "glucose"),
    ]
    dist_rows = []
    for label, col in metrics:
        arr = df[col].dropna().to_numpy(dtype=float)
        if len(arr) == 0:
            continue
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        dist_rows.append({
            "chi_so": label, "trung_binh": float(np.mean(arr)),
            "do_lech_chuan": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "trung_vi": float(med), "q25": float(q25), "q75": float(q75),
        })
    return cond_df, smoker_df, risk_df, pd.DataFrame(dist_rows).round(1)


def plot_visualizations(df: pd.DataFrame, cond_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = [COLOR_MAP.get(str(c), "#1B365D") for c in cond_df["condition"]]
    labels = [LABEL_MAP.get(str(c), str(c)) for c in cond_df["condition"]]

    for idx, (col, title, ylabel, fmt) in enumerate([
        ("so_ho_so", "1. Số hồ sơ theo nhóm", "Số hồ sơ", "{:.0f}"),
        ("duong_huyet_tb", "2. Đường huyết TB theo nhóm", "Đường huyết (mg/dL)", "{:.1f}"),
    ]):
        bars = axes[idx].bar(labels, cond_df[col], color=colors)
        top = cond_df[col].max() if not cond_df.empty else 0
        if top > 0:
            axes[idx].set_ylim(0, top * 1.2)
            for bar in bars:
                h = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width() / 2, h + top * 0.02,
                               fmt.format(h), ha="center", va="bottom", fontweight="bold")
        axes[idx].set(title=title, xlabel="Nhóm tình trạng", ylabel=ylabel)

    for cond_key in df["condition"].dropna().unique():
        sub = df[df["condition"] == cond_key]
        axes[2].scatter(sub["bmi"], sub["systolic_bp"], s=45, alpha=0.85,
                        color=COLOR_MAP.get(str(cond_key), "#1B365D"),
                        label=LABEL_MAP.get(str(cond_key), str(cond_key)))

    bmi_arr, sbp_arr = df["bmi"].to_numpy(dtype=float), df["systolic_bp"].to_numpy(dtype=float)
    if len(bmi_arr) >= 2 and np.ptp(bmi_arr) > 0:
        slope, intercept = np.polyfit(bmi_arr, sbp_arr, 1)
        x_line = np.linspace(bmi_arr.min(), bmi_arr.max(), 50)
        r_val = df["bmi"].corr(df["systolic_bp"])
        lbl = f"Xu hướng (r = {r_val:.2f})" if pd.notna(r_val) else "Xu hướng"
        axes[2].plot(x_line, slope * x_line + intercept, "--", color="#1B365D", label=lbl)

    axes[2].set(title="3. Tương quan BMI & Huyết áp tâm thu", xlabel="Chỉ số BMI", ylabel="Huyết áp tâm thu (mmHg)")
    axes[2].legend(loc="upper left", fontsize=8.5)
    axes[2].grid(alpha=0.25, linestyle=":")

    fig.tight_layout()
    output_file = charts_dir / "health_analysis_dashboard.png"
    fig.savefig(output_file, dpi=180)
    plt.close(fig)
    return output_file


def export_to_excel(
    enriched_df: pd.DataFrame, cond_df: pd.DataFrame, smoker_df: pd.DataFrame,
    risk_df: pd.DataFrame, dist_df: pd.DataFrame, excel_dir: Path,
) -> tuple[Path, list[Path]]:
    summary_file = excel_dir / "ket_qua_phan_tich.xlsx"
    with pd.ExcelWriter(summary_file, engine="openpyxl") as writer:
        enriched_df.to_excel(writer, sheet_name="Du_lieu_sach", index=False)
        cond_df.to_excel(writer, sheet_name="Theo_tinh_trang", index=False)
        smoker_df.to_excel(writer, sheet_name="Theo_hut_thuoc", index=False)
        risk_df.to_excel(writer, sheet_name="Phan_tang_nguy_co", index=False)
        dist_df.to_excel(writer, sheet_name="Phan_phoi_chi_so", index=False)

    split_dir = excel_dir / "tach_theo_nhom"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_files = []
    for cond_name, group_df in enriched_df.groupby("condition"):
        safe_name = str(cond_name).replace("/", "_").replace("\\", "_")
        out_path = split_dir / f"{safe_name}.xlsx"
        group_df.to_excel(out_path, index=False)
        split_files.append(out_path)
    return summary_file, split_files


def main() -> None:
    data_path, charts_dir, excel_dir = get_project_paths()
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {data_path}")

    clean_df, stats = load_and_clean_data(data_path)
    enriched_df = enrich_with_numpy(clean_df)
    cond_df, smoker_df, risk_df, dist_df = compute_summaries(enriched_df)
    chart_path = plot_visualizations(enriched_df, cond_df, charts_dir)
    summary_excel, split_excels = export_to_excel(
        enriched_df, cond_df, smoker_df, risk_df, dist_df, excel_dir
    )
    corr_val = enriched_df["bmi"].corr(enriched_df["systolic_bp"])

    print("=== NHẬT KÝ LÀM SẠCH DỮ LIỆU ===", stats)
    print("\n=== THỐNG KÊ THEO NHÓM TÌNH TRẠNG ===\n", cond_df.to_string(index=False))
    print("\n=== THỐNG KÊ THEO THÓI QUEN HÚT THUỐC ===\n", smoker_df.to_string(index=False))
    print("\n=== THỐNG KÊ PHÂN TẦNG NGUY CƠ ===\n", risk_df.to_string(index=False))
    print("\n=== PHÂN PHỐI CHỈ SỐ (NUMPY) ===\n", dist_df.to_string(index=False))
    print(f"\nTương quan Pearson (BMI vs Huyết áp tâm thu): {corr_val:.2f}")
    print(f"Biểu đồ: {chart_path}\nExcel tổng hợp: {summary_excel}")
    print("Excel tách theo nhóm:", [p.name for p in split_excels])


if __name__ == "__main__":
    main()