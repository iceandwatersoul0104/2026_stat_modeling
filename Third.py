from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import statsmodels.formula.api as smf

    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False


MAIN_FILE = "数据面板.csv"
NATIONAL_FILE = "数据面板1.csv"
OUTPUT_DIRNAME = "Third_analysis_outputs"

PROVINCE_COL = "省份"
YEAR_COL = "年份"
EPSILON = 1e-12


EAST_REGION = {
    "北京",
    "天津",
    "河北",
    "上海",
    "江苏",
    "浙江",
    "福建",
    "山东",
    "广东",
    "海南",
}

CENTRAL_REGION = {
    "山西",
    "安徽",
    "江西",
    "河南",
    "湖北",
    "湖南",
}

WEST_WITH_NE_REGION = {
    "内蒙古",
    "广西",
    "重庆",
    "四川",
    "贵州",
    "云南",
    "西藏",
    "陕西",
    "甘肃",
    "青海",
    "宁夏",
    "新疆",
    "辽宁",
    "吉林",
    "黑龙江",
}


def configure_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "sans-serif",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass


def significance_stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.1:
        return "*"
    return ""


def to_numeric_cols(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def map_region(province: str) -> str:
    if province in EAST_REGION:
        return "东部"
    if province in CENTRAL_REGION:
        return "中部"
    if province in WEST_WITH_NE_REGION:
        return "西部（含东北）"
    return "其他"


def minmax_standardize(series: pd.Series, positive: bool = True) -> pd.Series:
    series = series.astype(float)
    min_val = series.min(skipna=True)
    max_val = series.max(skipna=True)

    if pd.isna(min_val) or pd.isna(max_val) or abs(max_val - min_val) <= EPSILON:
        return pd.Series(0.0, index=series.index)

    if positive:
        return (series - min_val) / (max_val - min_val)
    return (max_val - series) / (max_val - min_val)


def normalize_to_100(series: pd.Series) -> pd.Series:
    min_val = series.min(skipna=True)
    max_val = series.max(skipna=True)
    if pd.isna(min_val) or pd.isna(max_val) or abs(max_val - min_val) <= EPSILON:
        return pd.Series(50.0, index=series.index)
    return 100 * (series - min_val) / (max_val - min_val)


def entropy_weight_method(std_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    work_df = std_df.copy()
    work_df = work_df.fillna(work_df.median(numeric_only=True))

    x = work_df.to_numpy(dtype=float)
    m, n = x.shape
    if m <= 1:
        raise ValueError("样本量不足，无法执行熵权法。")

    col_sum = x.sum(axis=0)
    p = np.divide(x, col_sum, where=col_sum > EPSILON, out=np.zeros_like(x))

    zero_cols = np.where(col_sum <= EPSILON)[0]
    for idx in zero_cols:
        p[:, idx] = 1.0 / m

    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > EPSILON, np.log(p), 0.0)

    k = 1.0 / np.log(m)
    entropy = -k * np.sum(p * log_p, axis=0)
    redundancy = 1 - entropy
    redundancy = np.where(redundancy < 0, 0, redundancy)

    if redundancy.sum() <= EPSILON:
        weights = np.full(n, 1.0 / n)
    else:
        weights = redundancy / redundancy.sum()

    scores = x.dot(weights)
    return weights, scores


def load_and_prepare_panel(main_path: Path, national_path: Path) -> pd.DataFrame:
    main_df = pd.read_csv(main_path, encoding="utf-8-sig")
    national_df = pd.read_csv(national_path, encoding="utf-8-sig")

    main_required = [
        PROVINCE_COL,
        YEAR_COL,
        "5G 基站数 (个)",
        "数字普惠金融指数 (分)",
        "非金融企业杠杆率 (%)",
        "数字经济规模 (亿元)",
        "GDP (亿元)",
        "互联网宽带用户 (万户)",
        "移动电话用户 (万户)",
    ]
    national_required = [
        YEAR_COL,
        "城镇化率 (%)",
        "固定资产投资（不含农户）增速 (%)",
    ]

    missing_main = [c for c in main_required if c not in main_df.columns]
    missing_national = [c for c in national_required if c not in national_df.columns]
    if missing_main:
        raise ValueError(f"数据面板.csv 缺少字段: {missing_main}")
    if missing_national:
        raise ValueError(f"数据面板1.csv 缺少字段: {missing_national}")

    main_df[YEAR_COL] = pd.to_numeric(main_df[YEAR_COL], errors="coerce")
    main_df = main_df.dropna(subset=[PROVINCE_COL, YEAR_COL]).copy()
    main_df[YEAR_COL] = main_df[YEAR_COL].astype(int)
    main_df = main_df[main_df[PROVINCE_COL] != "全国"].copy()

    main_numeric_cols = [
        "5G 基站数 (个)",
        "数字普惠金融指数 (分)",
        "非金融企业杠杆率 (%)",
        "数字经济规模 (亿元)",
        "GDP (亿元)",
        "互联网宽带用户 (万户)",
        "移动电话用户 (万户)",
    ]
    main_df = to_numeric_cols(main_df, main_numeric_cols)

    for col in main_numeric_cols:
        main_df[col] = main_df.groupby(PROVINCE_COL)[col].transform(
            lambda s: s.interpolate(limit_direction="both")
        )
        main_df[col] = main_df[col].fillna(main_df[col].median())

    national_df[YEAR_COL] = pd.to_numeric(national_df[YEAR_COL], errors="coerce")
    national_df = national_df.dropna(subset=[YEAR_COL]).copy()
    national_df[YEAR_COL] = national_df[YEAR_COL].astype(int)

    nat_keep = [
        YEAR_COL,
        "城镇化率 (%)",
        "固定资产投资（不含农户）增速 (%)",
    ]
    national_df = national_df[nat_keep].copy()
    national_df = to_numeric_cols(
        national_df,
        ["城镇化率 (%)", "固定资产投资（不含农户）增速 (%)"],
    )
    for col in ["城镇化率 (%)", "固定资产投资（不含农户）增速 (%)"]:
        national_df[col] = national_df[col].interpolate(limit_direction="both")
        national_df[col] = national_df[col].fillna(national_df[col].median())

    merged = main_df.merge(national_df, on=YEAR_COL, how="left")

    panel = pd.DataFrame()
    panel["province"] = merged[PROVINCE_COL]
    panel["year"] = merged[YEAR_COL]
    panel["region"] = panel["province"].map(map_region)

    panel["leverage"] = merged["非金融企业杠杆率 (%)"]
    panel["g5"] = merged["5G 基站数 (个)"]
    panel["ln_5g"] = np.log1p(merged["5G 基站数 (个)"])
    panel["dfi"] = merged["数字普惠金融指数 (分)"]
    panel["digital_scale"] = merged["数字经济规模 (亿元)"]
    panel["gdp"] = merged["GDP (亿元)"]
    panel["de_ratio"] = np.where(panel["gdp"] > 0, panel["digital_scale"] / panel["gdp"] * 100, np.nan)
    panel["broadband"] = merged["互联网宽带用户 (万户)"]
    panel["mobile"] = merged["移动电话用户 (万户)"]
    panel["urban_rate"] = merged["城镇化率 (%)"]
    panel["fa_growth"] = merged["固定资产投资（不含农户）增速 (%)"]

    panel = panel.sort_values(["province", "year"]).reset_index(drop=True)
    panel["leverage_change"] = panel.groupby("province")["leverage"].diff()
    panel["de_ratio_change"] = panel.groupby("province")["de_ratio"].pct_change() * 100

    panel = panel.replace([np.inf, -np.inf], np.nan)
    for col in [
        "leverage",
        "g5",
        "ln_5g",
        "dfi",
        "digital_scale",
        "gdp",
        "de_ratio",
        "broadband",
        "mobile",
        "urban_rate",
        "fa_growth",
    ]:
        panel[col] = panel[col].fillna(panel[col].median())

    return panel


def fit_risk_mitigation_fe(panel: pd.DataFrame):
    if not STATSMODELS_AVAILABLE:
        raise ImportError("未检测到 statsmodels，请先安装: pip install statsmodels")

    model_vars = [
        "leverage",
        "ln_5g",
        "dfi",
        "de_ratio",
        "urban_rate",
        "fa_growth",
        "province",
        "year",
    ]
    model_df = panel[model_vars].dropna().copy()
    formula = "leverage ~ ln_5g + dfi + de_ratio + urban_rate + fa_growth + C(province) + C(year)"

    result = smf.ols(formula=formula, data=model_df).fit(
        cov_type="cluster", cov_kwds={"groups": model_df["province"]}
    )
    return result, model_df


def build_regression_tables(result, model_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    var_map = {
        "ln_5g": "ln(5G基站数+1)",
        "dfi": "数字普惠金融指数",
        "de_ratio": "数字经济规模/GDP(%)",
        "urban_rate": "城镇化率(%)",
        "fa_growth": "固定资产投资增速(%)",
    }
    key_vars = ["ln_5g", "dfi", "de_ratio", "urban_rate", "fa_growth"]

    ci = result.conf_int()
    rows = []
    for var in result.params.index:
        p_value = float(result.pvalues[var])
        rows.append(
            {
                "variable": var,
                "variable_display": var_map.get(var, var),
                "coef": float(result.params[var]),
                "std_err": float(result.bse[var]),
                "t_value": float(result.tvalues[var]),
                "p_value": p_value,
                "ci_low": float(ci.loc[var, 0]),
                "ci_high": float(ci.loc[var, 1]),
                "signif": significance_stars(p_value),
            }
        )

    full_coef_df = pd.DataFrame(rows)
    key_coef_df = full_coef_df[full_coef_df["variable"].isin(key_vars)].copy()

    metrics_df = pd.DataFrame(
        [
            {
                "model": "M1_企业风险缓释机制",
                "dependent": "非金融企业杠杆率(%)",
                "n_obs": int(model_df.shape[0]),
                "r_squared": float(result.rsquared),
                "adj_r_squared": float(result.rsquared_adj),
                "aic": float(result.aic),
                "bic": float(result.bic),
            }
        ]
    )
    return metrics_df, key_coef_df, full_coef_df


def build_resilience_index(panel: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    indicators = [
        "leverage",
        "ln_5g",
        "dfi",
        "broadband",
        "mobile",
        "de_ratio",
    ]
    polarity = {
        "leverage": "negative",
        "ln_5g": "positive",
        "dfi": "positive",
        "broadband": "positive",
        "mobile": "positive",
        "de_ratio": "positive",
    }

    std_df = pd.DataFrame(index=panel.index)
    for col in indicators:
        positive = polarity[col] == "positive"
        std_df[col] = minmax_standardize(panel[col], positive=positive)
        std_df[col] = std_df[col].fillna(std_df[col].median())

    weights, scores = entropy_weight_method(std_df)

    out_df = panel[["province", "year", "region", "leverage", "dfi", "g5", "de_ratio"]].copy()
    out_df["韧性综合得分"] = scores
    out_df["韧性综合指数"] = normalize_to_100(pd.Series(scores, index=out_df.index)).values

    weight_df = pd.DataFrame(
        {
            "指标": indicators,
            "方向": [polarity[c] for c in indicators],
            "权重": weights,
        }
    ).sort_values("权重", ascending=False)

    return out_df, weight_df


def build_region_stats(resilience_df: pd.DataFrame) -> pd.DataFrame:
    stats = (
        resilience_df.groupby(["year", "region"], as_index=False)["韧性综合指数"]
        .agg(区域均值="mean", 区域标准差="std")
        .sort_values(["year", "region"])
    )
    stats["区域变异系数"] = np.where(
        stats["区域均值"].abs() > EPSILON,
        stats["区域标准差"] / stats["区域均值"],
        np.nan,
    )
    return stats


def build_top10(resilience_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, group in resilience_df.groupby("year"):
        top = group.nlargest(10, "韧性综合指数").copy()
        top["排名"] = np.arange(1, len(top) + 1)
        rows.append(top[["year", "排名", "province", "韧性综合指数"]])
    return pd.concat(rows, ignore_index=True)


def build_growth_summary(resilience_df: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    pivot = resilience_df.pivot(index="province", columns="year", values="韧性综合指数")
    if start_year not in pivot.columns or end_year not in pivot.columns:
        return pd.DataFrame()

    temp = pivot[[start_year, end_year]].dropna().copy()
    temp["指数变化"] = temp[end_year] - temp[start_year]
    temp["增长率(%)"] = np.where(
        temp[start_year].abs() > EPSILON,
        temp["指数变化"] / temp[start_year] * 100,
        np.nan,
    )
    temp = temp.reset_index().rename(
        columns={
            start_year: f"{start_year}指数",
            end_year: f"{end_year}指数",
        }
    )
    return temp.sort_values("增长率(%)", ascending=False)


def save_model_summary(result, output_file: Path) -> None:
    output_file.write_text(result.summary().as_text(), encoding="utf-8")


def save_text_report(
    metrics_df: pd.DataFrame,
    key_coef_df: pd.DataFrame,
    resilience_weight_df: pd.DataFrame,
    region_stats_df: pd.DataFrame,
    output_file: Path,
) -> None:
    lines = []
    lines.append("# 风险与韧性评估结果")
    lines.append("")
    lines.append("## 1. 企业风险缓释回归（省份与年份双固定效应）")
    lines.append(metrics_df.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    lines.append("### 关键变量系数")
    lines.append(
        key_coef_df[
            ["variable_display", "coef", "std_err", "p_value", "signif"]
        ].to_markdown(index=False, floatfmt=".4f")
    )
    lines.append("")
    lines.append("## 2. 韧性指数熵权")
    lines.append(resilience_weight_df.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    lines.append("## 3. 区域韧性统计")
    lines.append(region_stats_df.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    lines.append("## 4. 解释提示")
    lines.append("- 若关键变量系数为负且显著，表示该变量对企业杠杆率具有风险缓释作用。")
    lines.append("- 韧性指数越高，表示数字能力与风险承压能力越强。")
    lines.append("- 区域变异系数下降通常意味着区域内部韧性差距收敛。")

    output_file.write_text("\n".join(lines), encoding="utf-8")


def plot_region_resilience_trend(region_stats_df: pd.DataFrame, output_dir: Path) -> None:
    pivot = region_stats_df.pivot(index="year", columns="region", values="区域均值")
    plt.figure(figsize=(10, 6))
    for region in pivot.columns:
        plt.plot(pivot.index, pivot[region], marker="o", linewidth=2, label=region)
    plt.title("区域数字经济韧性时序变化")
    plt.xlabel("年份")
    plt.ylabel("韧性综合指数")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "fig_region_resilience_trend.png", dpi=300)
    plt.close()


def plot_province_year_heatmap(resilience_df: pd.DataFrame, output_dir: Path) -> None:
    pivot = resilience_df.pivot(index="province", columns="year", values="韧性综合指数")
    order = pivot.mean(axis=1).sort_values(ascending=False).index
    pivot = pivot.loc[order]

    plt.figure(figsize=(12, 10))
    im = plt.imshow(pivot.values, aspect="auto", cmap="YlGnBu")
    plt.colorbar(im, label="韧性综合指数")
    plt.title("省份-年份数字韧性热力图")
    plt.xlabel("年份")
    plt.ylabel("省份")
    plt.xticks(np.arange(len(pivot.columns)), pivot.columns)
    plt.yticks(np.arange(len(pivot.index)), pivot.index)
    plt.tight_layout()
    plt.savefig(output_dir / "fig_province_year_resilience_heatmap.png", dpi=300)
    plt.close()


def plot_risk_scatter(panel: pd.DataFrame, output_dir: Path) -> None:
    x = panel["ln_5g"].to_numpy(dtype=float)
    y = panel["leverage"].to_numpy(dtype=float)

    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, alpha=0.5, s=22, label="省份-年份样本")

    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() >= 2:
        b1, b0 = np.polyfit(x[valid], y[valid], 1)
        x_line = np.linspace(np.nanmin(x), np.nanmax(x), 120)
        y_line = b1 * x_line + b0
        plt.plot(x_line, y_line, color="red", linewidth=2, label="线性拟合")

    plt.title("5G基建与企业杠杆率关系散点图")
    plt.xlabel("ln(5G基站数+1)")
    plt.ylabel("非金融企业杠杆率(%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "fig_risk_scatter_5g_leverage.png", dpi=300)
    plt.close()


def print_console_summary(
    metrics_df: pd.DataFrame,
    key_coef_df: pd.DataFrame,
    resilience_weight_df: pd.DataFrame,
    region_stats_df: pd.DataFrame,
    output_dir: Path,
    regression_enabled: bool,
) -> None:
    print("\n" + "=" * 30)
    print("风险与韧性评估完成")
    print("=" * 30)

    if regression_enabled:
        print("\n风险缓释回归拟合优度：")
        print(
            metrics_df.to_string(
                index=False,
                formatters={
                    "r_squared": "{:.4f}".format,
                    "adj_r_squared": "{:.4f}".format,
                },
            )
        )

        print("\n关键变量系数：")
        print(
            key_coef_df[
                ["variable_display", "coef", "std_err", "p_value", "signif"]
            ].to_string(
                index=False,
                formatters={
                    "coef": "{:.4f}".format,
                    "std_err": "{:.4f}".format,
                    "p_value": "{:.4f}".format,
                },
            )
        )
    else:
        print("\n当前环境缺少 statsmodels，已跳过风险回归，仅输出韧性指数与区域统计。")

    print("\n韧性熵权（降序）：")
    print(resilience_weight_df.to_string(index=False, formatters={"权重": "{:.4f}".format}))

    print("\n区域韧性统计：")
    print(
        region_stats_df.to_string(
            index=False,
            formatters={
                "区域均值": "{:.2f}".format,
                "区域标准差": "{:.2f}".format,
                "区域变异系数": "{:.4f}".format,
            },
        )
    )

    print("\n结果输出目录:", output_dir)
    print("核心CSV: resilience_index_province_year.csv, resilience_region_stats.csv, resilience_weights.csv")
    print("核心图表: fig_region_resilience_trend.png, fig_province_year_resilience_heatmap.png, fig_risk_scatter_5g_leverage.png")


def main() -> None:
    configure_plot_style()

    base_dir = Path(__file__).resolve().parent
    main_path = base_dir / MAIN_FILE
    national_path = base_dir / NATIONAL_FILE
    output_dir = base_dir / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = load_and_prepare_panel(main_path, national_path)
    panel.to_csv(output_dir / "risk_panel_data.csv", index=False, encoding="utf-8-sig")

    regression_enabled = False
    metrics_df = pd.DataFrame()
    key_coef_df = pd.DataFrame()
    full_coef_df = pd.DataFrame()

    if STATSMODELS_AVAILABLE:
        result, model_df = fit_risk_mitigation_fe(panel)
        metrics_df, key_coef_df, full_coef_df = build_regression_tables(result, model_df)

        metrics_df.to_csv(output_dir / "risk_model_metrics.csv", index=False, encoding="utf-8-sig")
        key_coef_df.to_csv(output_dir / "risk_model_key_coefficients.csv", index=False, encoding="utf-8-sig")
        full_coef_df.to_csv(output_dir / "risk_model_full_coefficients.csv", index=False, encoding="utf-8-sig")
        save_model_summary(result, output_dir / "risk_model_summary.txt")
        regression_enabled = True

    resilience_df, resilience_weight_df = build_resilience_index(panel)
    region_stats_df = build_region_stats(resilience_df)
    top10_df = build_top10(resilience_df)
    growth_df = build_growth_summary(resilience_df, start_year=2020, end_year=2025)

    resilience_df.to_csv(
        output_dir / "resilience_index_province_year.csv", index=False, encoding="utf-8-sig"
    )
    resilience_weight_df.to_csv(output_dir / "resilience_weights.csv", index=False, encoding="utf-8-sig")
    region_stats_df.to_csv(output_dir / "resilience_region_stats.csv", index=False, encoding="utf-8-sig")
    top10_df.to_csv(output_dir / "resilience_yearly_top10.csv", index=False, encoding="utf-8-sig")
    growth_df.to_csv(output_dir / "resilience_growth_2020_2025.csv", index=False, encoding="utf-8-sig")

    save_text_report(
        metrics_df=metrics_df,
        key_coef_df=key_coef_df,
        resilience_weight_df=resilience_weight_df,
        region_stats_df=region_stats_df,
        output_file=output_dir / "Third_analysis_report.md",
    )

    plot_region_resilience_trend(region_stats_df, output_dir)
    plot_province_year_heatmap(resilience_df, output_dir)
    plot_risk_scatter(panel, output_dir)

    print_console_summary(
        metrics_df=metrics_df,
        key_coef_df=key_coef_df,
        resilience_weight_df=resilience_weight_df,
        region_stats_df=region_stats_df,
        output_dir=output_dir,
        regression_enabled=regression_enabled,
    )


if __name__ == "__main__":
    main()