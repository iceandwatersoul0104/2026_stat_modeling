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
OUTPUT_DIRNAME = "Fourth_analysis_outputs"

PROVINCE_COL = "省份"
YEAR_COL = "年份"
EPSILON = 1e-12

POLICY_YEAR = 2023
PILOT_PROVINCES = [
    "北京",
    "天津",
    "上海",
    "江苏",
    "浙江",
    "福建",
    "山东",
    "广东",
    "湖北",
    "重庆",
]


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


def to_numeric_cols(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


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


def significance_stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.1:
        return "*"
    return ""


def df_to_markdown(df: pd.DataFrame, float_digits: int = 4) -> str:
    if df is None or df.empty:
        return "_无可用结果_"

    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                if pd.isna(v):
                    vals.append("")
                else:
                    vals.append(f"{v:.{float_digits}f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_main_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = [
        PROVINCE_COL,
        YEAR_COL,
        "互联网宽带用户 (万户)",
        "移动电话用户 (万户)",
        "数字经济规模 (亿元)",
        "GDP (亿元)",
        "5G 基站数 (个)",
        "数字普惠金融指数 (分)",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"数据面板.csv 缺少字段: {missing}")

    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    df = df.dropna(subset=[PROVINCE_COL, YEAR_COL]).copy()
    df[YEAR_COL] = df[YEAR_COL].astype(int)
    df = df[df[PROVINCE_COL] != "全国"].copy()

    numeric_cols = [
        "互联网宽带用户 (万户)",
        "移动电话用户 (万户)",
        "数字经济规模 (亿元)",
        "GDP (亿元)",
        "5G 基站数 (个)",
        "数字普惠金融指数 (分)",
    ]
    df = to_numeric_cols(df, numeric_cols)

    for col in numeric_cols:
        df[col] = df.groupby(PROVINCE_COL)[col].transform(
            lambda s: s.interpolate(limit_direction="both")
        )
        df[col] = df[col].fillna(df[col].median())

    return df.sort_values([PROVINCE_COL, YEAR_COL]).reset_index(drop=True)


def load_national_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = [
        YEAR_COL,
        "互联网宽带用户 (亿户)",
        "软件业务收入 (亿元)",
        "发明专利授权量 (万件)",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"数据面板1.csv 缺少字段: {missing}")

    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    df = df.dropna(subset=[YEAR_COL]).copy()
    df[YEAR_COL] = df[YEAR_COL].astype(int)

    value_cols = [
        "互联网宽带用户 (亿户)",
        "软件业务收入 (亿元)",
        "发明专利授权量 (万件)",
    ]
    df = to_numeric_cols(df, value_cols)
    for col in value_cols:
        df[col] = df[col].interpolate(limit_direction="both")
        df[col] = df[col].fillna(df[col].median())

    return df.sort_values(YEAR_COL).reset_index(drop=True)


def prepare_policy_panel(main_df: pd.DataFrame) -> pd.DataFrame:
    panel = pd.DataFrame()
    panel["province"] = main_df[PROVINCE_COL]
    panel["year"] = main_df[YEAR_COL]
    panel["broadband_users"] = main_df["互联网宽带用户 (万户)"]
    panel["mobile_users"] = main_df["移动电话用户 (万户)"]
    panel["digital_scale"] = main_df["数字经济规模 (亿元)"]
    panel["gdp"] = main_df["GDP (亿元)"]
    panel["g5"] = main_df["5G 基站数 (个)"]
    panel["dfi"] = main_df["数字普惠金融指数 (分)"]

    panel["de_ratio"] = np.where(panel["gdp"] > 0, panel["digital_scale"] / panel["gdp"] * 100, np.nan)
    panel["ln_broadband"] = np.log1p(panel["broadband_users"])
    panel["ln_mobile"] = np.log1p(panel["mobile_users"])
    panel["ln_gdp"] = np.log1p(panel["gdp"])

    panel["treated"] = panel["province"].isin(PILOT_PROVINCES).astype(int)
    panel["post"] = (panel["year"] >= POLICY_YEAR).astype(int)
    panel["did"] = panel["treated"] * panel["post"]

    panel = panel.sort_values(["province", "year"]).reset_index(drop=True)
    panel["broadband_growth(%)"] = panel.groupby("province")["broadband_users"].pct_change() * 100
    panel["de_ratio_growth(%)"] = panel.groupby("province")["de_ratio"].pct_change() * 100
    panel = panel.replace([np.inf, -np.inf], np.nan)

    for col in [
        "broadband_users",
        "mobile_users",
        "digital_scale",
        "gdp",
        "g5",
        "dfi",
        "de_ratio",
        "ln_broadband",
        "ln_mobile",
        "ln_gdp",
    ]:
        panel[col] = panel[col].fillna(panel[col].median())

    return panel


def fit_did_model(panel: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    if not STATSMODELS_AVAILABLE:
        return pd.DataFrame(), pd.DataFrame(), ""

    model_df = panel[
        ["ln_broadband", "did", "ln_gdp", "ln_mobile", "province", "year"]
    ].dropna().copy()

    formula = "ln_broadband ~ did + ln_gdp + ln_mobile + C(province) + C(year)"
    result = smf.ols(formula=formula, data=model_df).fit(
        cov_type="cluster", cov_kwds={"groups": model_df["province"]}
    )

    metrics_df = pd.DataFrame(
        [
            {
                "model": "M1_示范区政策DID",
                "dependent": "ln(互联网宽带用户+1)",
                "n_obs": int(model_df.shape[0]),
                "r_squared": float(result.rsquared),
                "adj_r_squared": float(result.rsquared_adj),
                "aic": float(result.aic),
                "bic": float(result.bic),
            }
        ]
    )

    key_vars = {
        "did": "政策效应(DID)",
        "ln_gdp": "ln(GDP+1)",
        "ln_mobile": "ln(移动电话用户+1)",
    }
    rows = []
    ci = result.conf_int()
    for var, name in key_vars.items():
        if var in result.params.index:
            p_value = float(result.pvalues[var])
            rows.append(
                {
                    "variable": var,
                    "variable_display": name,
                    "coef": float(result.params[var]),
                    "std_err": float(result.bse[var]),
                    "t_value": float(result.tvalues[var]),
                    "p_value": p_value,
                    "ci_low": float(ci.loc[var, 0]),
                    "ci_high": float(ci.loc[var, 1]),
                    "signif": significance_stars(p_value),
                }
            )
    coef_df = pd.DataFrame(rows)
    return metrics_df, coef_df, result.summary().as_text()


def fit_event_study(panel: pd.DataFrame) -> pd.DataFrame:
    if not STATSMODELS_AVAILABLE:
        return pd.DataFrame()

    model_df = panel[
        ["ln_broadband", "ln_gdp", "ln_mobile", "province", "year", "treated"]
    ].dropna().copy()
    model_df["rel_year"] = model_df["year"] - POLICY_YEAR

    unique_rel = sorted(model_df["rel_year"].astype(int).unique().tolist())
    rel_years = [k for k in unique_rel if k != -1]
    if not rel_years:
        return pd.DataFrame()

    terms = []
    term_map: Dict[int, str] = {}
    for k in rel_years:
        if k < 0:
            col = f"treat_rel_m{abs(k)}"
        else:
            col = f"treat_rel_p{k}"
        model_df[col] = ((model_df["treated"] == 1) & (model_df["rel_year"] == k)).astype(int)
        terms.append(col)
        term_map[k] = col

    formula = "ln_broadband ~ " + " + ".join(terms + ["ln_gdp", "ln_mobile", "C(province)", "C(year)"])
    result = smf.ols(formula=formula, data=model_df).fit(
        cov_type="cluster", cov_kwds={"groups": model_df["province"]}
    )

    ci = result.conf_int()
    rows = []
    for k in sorted(term_map.keys()):
        term = term_map[k]
        if term in result.params.index:
            rows.append(
                {
                    "rel_year": int(k),
                    "coef": float(result.params[term]),
                    "std_err": float(result.bse[term]),
                    "p_value": float(result.pvalues[term]),
                    "ci_low": float(ci.loc[term, 0]),
                    "ci_high": float(ci.loc[term, 1]),
                    "signif": significance_stars(float(result.pvalues[term])),
                }
            )

    rows.append(
        {
            "rel_year": -1,
            "coef": 0.0,
            "std_err": 0.0,
            "p_value": np.nan,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "signif": "baseline",
        }
    )

    event_df = pd.DataFrame(rows).sort_values("rel_year").reset_index(drop=True)
    return event_df


def build_pilot_vs_control_yearly(panel: pd.DataFrame) -> pd.DataFrame:
    level_tmp = (
        panel.groupby(["year", "treated"], as_index=False)["broadband_users"]
        .mean()
        .pivot(index="year", columns="treated", values="broadband_users")
        .rename(columns={0: "非示范区平均宽带用户(万户)", 1: "示范区平均宽带用户(万户)"})
    )

    growth_tmp = (
        panel.groupby(["year", "treated"], as_index=False)["broadband_growth(%)"]
        .mean()
        .pivot(index="year", columns="treated", values="broadband_growth(%)")
        .rename(columns={0: "非示范区平均宽带增速(%)", 1: "示范区平均宽带增速(%)"})
    )

    yearly = level_tmp.join(growth_tmp, how="outer").reset_index()
    yearly["组间宽带水平差(示范区-非示范区)"] = (
        yearly["示范区平均宽带用户(万户)"] - yearly["非示范区平均宽带用户(万户)"]
    )
    yearly["组间宽带增速差(示范区-非示范区)"] = (
        yearly["示范区平均宽带增速(%)"] - yearly["非示范区平均宽带增速(%)"]
    )
    return yearly.sort_values("year").reset_index(drop=True)


def build_national_pre_post(national_df: pd.DataFrame) -> pd.DataFrame:
    indicator_map = {
        "互联网宽带用户 (亿户)": "互联网宽带用户(亿户)",
        "软件业务收入 (亿元)": "软件业务收入(亿元)",
        "发明专利授权量 (万件)": "发明专利授权量(万件)",
    }

    rows = []
    for col, display in indicator_map.items():
        pre = national_df.loc[national_df[YEAR_COL] < POLICY_YEAR, col]
        post = national_df.loc[national_df[YEAR_COL] >= POLICY_YEAR, col]
        pre_mean = float(pre.mean()) if not pre.empty else np.nan
        post_mean = float(post.mean()) if not post.empty else np.nan
        diff = post_mean - pre_mean
        pct_change = np.nan
        if pd.notna(pre_mean) and abs(pre_mean) > EPSILON:
            pct_change = diff / pre_mean * 100

        rows.append(
            {
                "indicator": display,
                "pre_policy_mean": pre_mean,
                "post_policy_mean": post_mean,
                "difference": diff,
                "change_rate(%)": pct_change,
            }
        )

    return pd.DataFrame(rows)


def build_empowerment_index(national_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols = [
        "互联网宽带用户 (亿户)",
        "软件业务收入 (亿元)",
        "发明专利授权量 (万件)",
    ]

    std_df = pd.DataFrame(index=national_df.index)
    for col in cols:
        std_df[col] = minmax_standardize(national_df[col], positive=True)

    weights, scores = entropy_weight_method(std_df)

    index_df = national_df[[YEAR_COL]].copy()
    index_df["政策赋能得分"] = scores
    index_df["政策赋能指数"] = normalize_to_100(pd.Series(scores, index=index_df.index)).values

    weight_df = pd.DataFrame(
        {
            "indicator": cols,
            "weight": weights,
        }
    ).sort_values("weight", ascending=False)

    pre_mean = index_df.loc[index_df[YEAR_COL] < POLICY_YEAR, "政策赋能指数"].mean()
    post_mean = index_df.loc[index_df[YEAR_COL] >= POLICY_YEAR, "政策赋能指数"].mean()
    summary_df = pd.DataFrame(
        [
            {
                "pre_policy_mean_index": float(pre_mean),
                "post_policy_mean_index": float(post_mean),
                "difference": float(post_mean - pre_mean),
                "change_rate(%)": float((post_mean - pre_mean) / pre_mean * 100) if abs(pre_mean) > EPSILON else np.nan,
            }
        ]
    )

    return index_df, weight_df, summary_df


def plot_pilot_control_trend(yearly_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(
        yearly_df["year"],
        yearly_df["示范区平均宽带用户(万户)"],
        marker="o",
        linewidth=2,
        label="示范区",
    )
    plt.plot(
        yearly_df["year"],
        yearly_df["非示范区平均宽带用户(万户)"],
        marker="s",
        linewidth=2,
        label="非示范区",
    )
    plt.axvline(POLICY_YEAR, linestyle="--", color="red", linewidth=1.5, label=f"政策时点{POLICY_YEAR}")
    plt.title("示范区与非示范区宽带用户对比")
    plt.xlabel("年份")
    plt.ylabel("互联网宽带用户(万户)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "fig_pilot_vs_control_broadband_trend.png", dpi=300)
    plt.close()


def plot_event_study(event_df: pd.DataFrame, output_dir: Path) -> None:
    if event_df.empty:
        return

    draw_df = event_df.sort_values("rel_year")
    x = draw_df["rel_year"].to_numpy(dtype=float)
    y = draw_df["coef"].to_numpy(dtype=float)
    yerr_low = y - draw_df["ci_low"].to_numpy(dtype=float)
    yerr_high = draw_df["ci_high"].to_numpy(dtype=float) - y

    plt.figure(figsize=(9, 6))
    plt.errorbar(x, y, yerr=[yerr_low, yerr_high], fmt="o", capsize=4, linewidth=1.5)
    plt.axhline(0, color="black", linewidth=1)
    plt.axvline(-0.5, color="red", linestyle="--", linewidth=1.2)
    plt.title("事件研究：政策动态效应（基准期为政策前1年）")
    plt.xlabel("相对政策年份")
    plt.ylabel("对 ln(宽带用户+1) 的影响系数")
    plt.tight_layout()
    plt.savefig(output_dir / "fig_event_study_did.png", dpi=300)
    plt.close()


def plot_national_pre_post(pre_post_df: pd.DataFrame, output_dir: Path) -> None:
    if pre_post_df.empty:
        return

    x = np.arange(len(pre_post_df))
    width = 0.36

    plt.figure(figsize=(10, 6))
    plt.bar(x - width / 2, pre_post_df["pre_policy_mean"], width=width, label="政策前均值")
    plt.bar(x + width / 2, pre_post_df["post_policy_mean"], width=width, label="政策后均值")

    plt.xticks(x, pre_post_df["indicator"], rotation=15)
    plt.title("全国关键指标政策前后均值对比")
    plt.ylabel("指标值")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "fig_national_pre_post_indicators.png", dpi=300)
    plt.close()


def plot_empowerment_index(index_df: pd.DataFrame, output_dir: Path) -> None:
    if index_df.empty:
        return

    plt.figure(figsize=(10, 6))
    plt.plot(index_df[YEAR_COL], index_df["政策赋能指数"], marker="o", linewidth=2)
    plt.axvline(POLICY_YEAR, linestyle="--", color="red", linewidth=1.5, label=f"政策时点{POLICY_YEAR}")
    plt.title("政策赋能指数时序变化")
    plt.xlabel("年份")
    plt.ylabel("政策赋能指数")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "fig_policy_empowerment_index_trend.png", dpi=300)
    plt.close()


def build_analysis_markdown(
    did_metrics_df: pd.DataFrame,
    did_coef_df: pd.DataFrame,
    pre_post_df: pd.DataFrame,
    weight_df: pd.DataFrame,
    index_summary_df: pd.DataFrame,
    event_df: pd.DataFrame,
) -> str:
    lines: List[str] = []
    lines.append("# 4 政策效果评估")
    lines.append("")
    lines.append("本文以数字经济示范区政策为背景，采用省级面板DID与全国指标前后对比结合的方式，评估政策对数字经济发展的赋能效果。")
    lines.append("")
    lines.append("## 4.1 识别策略")
    lines.append("")
    lines.append(f"- 政策时点设定为 {POLICY_YEAR} 年。")
    lines.append("- 示范区样本采用可配置口径（默认10省市）：北京、天津、上海、江苏、浙江、福建、山东、广东、湖北、重庆。")
    lines.append("- DID被解释变量为 `ln(互联网宽带用户+1)`，并控制GDP规模和移动通信用户规模，加入省份与年份固定效应。")
    lines.append("")

    lines.append("## 4.2 DID回归结果")
    lines.append("")
    lines.append(df_to_markdown(did_metrics_df))
    lines.append("")
    lines.append("### 关键系数")
    lines.append("")
    lines.append(df_to_markdown(did_coef_df))
    lines.append("")

    if did_coef_df is not None and not did_coef_df.empty:
        did_row = did_coef_df[did_coef_df["variable"] == "did"]
        if not did_row.empty:
            coef = float(did_row.iloc[0]["coef"])
            p_val = float(did_row.iloc[0]["p_value"])
            lines.append(
                f"DID项系数为 {coef:.4f}（p={p_val:.4f}），表示示范区在政策后相对非示范区的宽带用户变动效应。"
            )
            lines.append("")

    lines.append("## 4.3 事件研究（动态效应）")
    lines.append("")
    lines.append(df_to_markdown(event_df[["rel_year", "coef", "ci_low", "ci_high", "p_value", "signif"]] if not event_df.empty else event_df))
    lines.append("")

    lines.append("## 4.4 全国关键指标政策前后对比")
    lines.append("")
    lines.append(df_to_markdown(pre_post_df))
    lines.append("")

    lines.append("## 4.5 政策赋能指数（宽带/软件/专利）")
    lines.append("")
    lines.append("### 指标权重")
    lines.append("")
    lines.append(df_to_markdown(weight_df))
    lines.append("")
    lines.append("### 政策前后指数均值")
    lines.append("")
    lines.append(df_to_markdown(index_summary_df))
    lines.append("")

    lines.append("## 4.6 结论")
    lines.append("")
    lines.append("- 政策效果评估建议联合阅读：DID估计、事件研究图、以及全国指标前后变化。")
    lines.append("- 若DID与全国趋势方向一致，可视为政策赋能存在一致证据；若不一致，需进一步识别政策选择偏差与地区异质性。")
    lines.append("- 可在后续稳健性检验中替换示范区名单、调整政策时点，或引入安慰剂检验。")
    lines.append("")

    return "\n".join(lines)


def print_console_summary(
    did_metrics_df: pd.DataFrame,
    did_coef_df: pd.DataFrame,
    pre_post_df: pd.DataFrame,
    index_summary_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    print("\n" + "=" * 30)
    print("政策效果评估完成")
    print("=" * 30)

    if did_metrics_df is not None and not did_metrics_df.empty:
        print("\nDID模型拟合优度：")
        print(
            did_metrics_df.to_string(
                index=False,
                formatters={
                    "r_squared": "{:.4f}".format,
                    "adj_r_squared": "{:.4f}".format,
                },
            )
        )
        print("\n关键系数：")
        print(
            did_coef_df[["variable_display", "coef", "std_err", "p_value", "signif"]].to_string(
                index=False,
                formatters={
                    "coef": "{:.4f}".format,
                    "std_err": "{:.4f}".format,
                    "p_value": "{:.4f}".format,
                },
            )
        )
    else:
        print("\n当前环境缺少 statsmodels，已跳过DID回归。")

    print("\n全国指标政策前后对比：")
    print(
        pre_post_df.to_string(
            index=False,
            formatters={
                "pre_policy_mean": "{:.4f}".format,
                "post_policy_mean": "{:.4f}".format,
                "difference": "{:.4f}".format,
                "change_rate(%)": "{:.2f}".format,
            },
        )
    )

    print("\n政策赋能指数前后均值：")
    print(
        index_summary_df.to_string(
            index=False,
            formatters={
                "pre_policy_mean_index": "{:.2f}".format,
                "post_policy_mean_index": "{:.2f}".format,
                "difference": "{:.2f}".format,
                "change_rate(%)": "{:.2f}".format,
            },
        )
    )

    print("\n结果目录:", output_dir)
    print("核心输出: did_model_metrics.csv, did_key_coefficients.csv, policy_pre_post_comparison.csv, policy_empowerment_index.csv")
    print("分析文档: Fourth.md 和 Fourth_analysis_outputs/Fourth_analysis_report.md")


def main() -> None:
    configure_plot_style()

    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / OUTPUT_DIRNAME
    output_dir.mkdir(parents=True, exist_ok=True)

    main_df = load_main_panel(base_dir / MAIN_FILE)
    national_df = load_national_panel(base_dir / NATIONAL_FILE)
    panel = prepare_policy_panel(main_df)

    panel.to_csv(output_dir / "policy_panel_data.csv", index=False, encoding="utf-8-sig")

    yearly_df = build_pilot_vs_control_yearly(panel)
    yearly_df.to_csv(output_dir / "pilot_vs_nonpilot_yearly.csv", index=False, encoding="utf-8-sig")

    did_metrics_df, did_coef_df, did_summary_text = fit_did_model(panel)
    if did_metrics_df is not None and not did_metrics_df.empty:
        did_metrics_df.to_csv(output_dir / "did_model_metrics.csv", index=False, encoding="utf-8-sig")
        did_coef_df.to_csv(output_dir / "did_key_coefficients.csv", index=False, encoding="utf-8-sig")
        (output_dir / "did_model_summary.txt").write_text(did_summary_text, encoding="utf-8")
    else:
        pd.DataFrame().to_csv(output_dir / "did_model_metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame().to_csv(output_dir / "did_key_coefficients.csv", index=False, encoding="utf-8-sig")

    event_df = fit_event_study(panel)
    event_df.to_csv(output_dir / "did_event_study_coefficients.csv", index=False, encoding="utf-8-sig")

    pre_post_df = build_national_pre_post(national_df)
    pre_post_df.to_csv(output_dir / "policy_pre_post_comparison.csv", index=False, encoding="utf-8-sig")

    index_df, weight_df, index_summary_df = build_empowerment_index(national_df)
    index_df.to_csv(output_dir / "policy_empowerment_index.csv", index=False, encoding="utf-8-sig")
    weight_df.to_csv(output_dir / "policy_empowerment_weights.csv", index=False, encoding="utf-8-sig")
    index_summary_df.to_csv(output_dir / "policy_empowerment_summary.csv", index=False, encoding="utf-8-sig")

    plot_pilot_control_trend(yearly_df, output_dir)
    plot_event_study(event_df, output_dir)
    plot_national_pre_post(pre_post_df, output_dir)
    plot_empowerment_index(index_df, output_dir)

    report_text = build_analysis_markdown(
        did_metrics_df=did_metrics_df,
        did_coef_df=did_coef_df,
        pre_post_df=pre_post_df,
        weight_df=weight_df,
        index_summary_df=index_summary_df,
        event_df=event_df,
    )
    (output_dir / "Fourth_analysis_report.md").write_text(report_text, encoding="utf-8")
    (base_dir / "Fourth.md").write_text(report_text, encoding="utf-8")

    print_console_summary(
        did_metrics_df=did_metrics_df,
        did_coef_df=did_coef_df,
        pre_post_df=pre_post_df,
        index_summary_df=index_summary_df,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
