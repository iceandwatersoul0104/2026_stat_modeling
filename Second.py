# 第一行：必须放在最顶端
from __future__ import annotations

# ===================== 1. 彻底屏蔽所有无用警告 =====================
import warnings
warnings.filterwarnings("ignore")  # 屏蔽所有警告（包括中文、statsmodels秩警告）

# ===================== 2. 全局设置中文（100%生效） =====================
import matplotlib
matplotlib.rcParams['font.family'] = ['SimHei', 'Microsoft YaHei']  # 双字体兼容
matplotlib.rcParams['axes.unicode_minus'] = False  # 负号正常显示

# ===================== 3. 正常导入其他库 =====================
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ===================== 4. 检测依赖库 =====================
try:
    import statsmodels.formula.api as smf
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False
MAIN_FILE = "数据面板.csv"
NATIONAL_FILE = "数据面板1.csv"
OUTPUT_DIRNAME = "Second_analysis_outputs"

PROVINCE_COL = "省份"
YEAR_COL = "年份"


@dataclass
class ModelSpec:
	name: str
	dependent: str
	independent: List[str]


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


def clean_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
	for col in columns:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors="coerce")
	return df


def load_and_prepare_panel(main_path: Path, national_path: Path) -> pd.DataFrame:
	main_df = pd.read_csv(main_path, encoding="utf-8-sig")
	nat_df = pd.read_csv(national_path, encoding="utf-8-sig")

	main_required = [
		PROVINCE_COL,
		YEAR_COL,
		"5G 基站数 (个)",
		"数字普惠金融指数 (分)",
		"数字经济规模 (亿元)",
		"GDP (亿元)",
		"移动电话用户 (万户)",
	]
	nat_required = [
		YEAR_COL,
		"R&D 经费投入 (亿元)",
		"城镇化率 (%)",
		"固定资产投资（不含农户）增速 (%)",
	]

	missing_main = [c for c in main_required if c not in main_df.columns]
	missing_nat = [c for c in nat_required if c not in nat_df.columns]
	if missing_main:
		raise ValueError(f"数据面板.csv 缺少字段: {missing_main}")
	if missing_nat:
		raise ValueError(f"数据面板1.csv 缺少字段: {missing_nat}")

	main_df[YEAR_COL] = pd.to_numeric(main_df[YEAR_COL], errors="coerce")
	main_df = main_df.dropna(subset=[PROVINCE_COL, YEAR_COL]).copy()
	main_df[YEAR_COL] = main_df[YEAR_COL].astype(int)
	main_df = main_df[main_df[PROVINCE_COL] != "全国"].copy()

	main_numeric_cols = [
		"5G 基站数 (个)",
		"数字普惠金融指数 (分)",
		"数字经济规模 (亿元)",
		"GDP (亿元)",
		"移动电话用户 (万户)",
	]
	main_df = clean_numeric(main_df, main_numeric_cols)

	for col in main_numeric_cols:
		main_df[col] = main_df.groupby(PROVINCE_COL)[col].transform(
			lambda s: s.interpolate(limit_direction="both")
		)
		main_df[col] = main_df[col].fillna(main_df[col].median())

	nat_df[YEAR_COL] = pd.to_numeric(nat_df[YEAR_COL], errors="coerce")
	nat_df = nat_df.dropna(subset=[YEAR_COL]).copy()
	nat_df[YEAR_COL] = nat_df[YEAR_COL].astype(int)

	nat_keep = [
		YEAR_COL,
		"R&D 经费投入 (亿元)",
		"城镇化率 (%)",
		"固定资产投资（不含农户）增速 (%)",
	]
	nat_df = nat_df[nat_keep].copy()
	nat_df = clean_numeric(
		nat_df,
		["R&D 经费投入 (亿元)", "城镇化率 (%)", "固定资产投资（不含农户）增速 (%)"],
	)

	for col in ["R&D 经费投入 (亿元)", "城镇化率 (%)", "固定资产投资（不含农户）增速 (%)"]:
		nat_df[col] = nat_df[col].interpolate(limit_direction="both")
		nat_df[col] = nat_df[col].fillna(nat_df[col].median())

	merged = main_df.merge(nat_df, on=YEAR_COL, how="left")

	panel = pd.DataFrame()
	panel["province"] = merged[PROVINCE_COL]
	panel["year"] = merged[YEAR_COL]
	panel["digital_scale"] = merged["数字经济规模 (亿元)"]
	panel["gdp"] = merged["GDP (亿元)"]
	panel["mobile_users"] = merged["移动电话用户 (万户)"]
	panel["x_5g"] = merged["5G 基站数 (个)"]
	panel["x_dfi"] = merged["数字普惠金融指数 (分)"]
	panel["x_rd"] = merged["R&D 经费投入 (亿元)"]
	panel["c_urban"] = merged["城镇化率 (%)"]
	panel["c_fa"] = merged["固定资产投资（不含农户）增速 (%)"]

	panel["de_ratio"] = np.where(panel["gdp"] > 0, panel["digital_scale"] / panel["gdp"] * 100, np.nan)
	panel["x_ln_5g"] = np.log1p(panel["x_5g"])
	panel["x_ln_rd"] = np.log1p(panel["x_rd"])

	panel = panel.sort_values(["province", "year"]).reset_index(drop=True)

	panel["gdp_growth"] = panel.groupby("province")["gdp"].pct_change() * 100
	panel["innovation_growth"] = panel.groupby("province")["digital_scale"].pct_change() * 100

	panel["efficiency_level"] = np.where(
		panel["mobile_users"] > 0,
		panel["digital_scale"] / panel["mobile_users"],
		np.nan,
	)
	panel["efficiency_growth"] = panel.groupby("province")["efficiency_level"].pct_change() * 100

	panel["de_ratio_lag1"] = panel.groupby("province")["de_ratio"].shift(1)

	panel = panel.replace([np.inf, -np.inf], np.nan)
	return panel


def fit_panel_fe_model(df: pd.DataFrame, spec: ModelSpec):
	if not STATSMODELS_AVAILABLE:
		raise ImportError("未检测到 statsmodels。请先安装: pip install statsmodels")

	used_cols = [spec.dependent] + spec.independent + ["province", "year"]
	model_df = df[used_cols].dropna().copy()

	formula = f"{spec.dependent} ~ {' + '.join(spec.independent)} + C(province)"
	result = smf.ols(formula=formula, data=model_df).fit(
		cov_type="cluster", cov_kwds={"groups": model_df["province"]}
	)
	return result, model_df


def extract_coef_table(result, model_name: str, var_map: Dict[str, str]) -> pd.DataFrame:
	ci = result.conf_int()
	rows = []

	for var in result.params.index:
		p_value = float(result.pvalues[var])
		display_var = var_map.get(var, var)
		rows.append(
			{
				"model": model_name,
				"variable": var,
				"variable_display": display_var,
				"coef": float(result.params[var]),
				"std_err": float(result.bse[var]),
				"t_value": float(result.tvalues[var]),
				"p_value": p_value,
				"ci_low": float(ci.loc[var, 0]),
				"ci_high": float(ci.loc[var, 1]),
				"signif": significance_stars(p_value),
			}
		)

	return pd.DataFrame(rows)


def extract_model_metrics(result, model_name: str, n_obs: int, dep_name: str) -> Dict[str, float]:
	return {
		"model": model_name,
		"dependent": dep_name,
		"n_obs": n_obs,
		"r_squared": float(result.rsquared),
		"adj_r_squared": float(result.rsquared_adj),
		"aic": float(result.aic),
		"bic": float(result.bic),
	}


def save_model_summaries(results: Dict[str, object], output_file: Path) -> None:
	lines = []
	for model_name, result in results.items():
		lines.append("=" * 100)
		lines.append(model_name)
		lines.append("=" * 100)
		lines.append(result.summary().as_text())
		lines.append("\n")

	output_file.write_text("\n".join(lines), encoding="utf-8")


def save_key_report(
	key_coef_df: pd.DataFrame,
	metrics_df: pd.DataFrame,
	output_file: Path,
) -> None:
	lines = []
	lines.append("# 数字经济影响机制实证分析结果摘要")
	lines.append("")
	lines.append("## 1. 模型设定")
	lines.append("- 估计方法：省份固定效应 OLS（按省份聚类稳健标准误）")
	lines.append("- 主模型因变量：数字经济规模/GDP（de_ratio）")
	lines.append("- 核心解释变量：ln(5G基站+1)、数字普惠金融指数、ln(R&D投入+1)")
	lines.append("- 控制变量：城镇化率、固定资产投资增速")
	lines.append("- 机制结果变量：GDP增长率、数字经济规模增长率（创新代理）、数字经济产出强度增长率（效率代理）")
	lines.append("")

	lines.append("## 2. 拟合优度")
	lines.append(metrics_df.to_markdown(index=False, floatfmt=".4f"))
	lines.append("")

	lines.append("## 3. 关键系数")
	lines.append(key_coef_df.to_markdown(index=False, floatfmt=".4f"))
	lines.append("")

	lines.append("## 4. 说明")
	lines.append("- 创新产出与企业效率受限于可用数据，采用省级代理指标。")
	lines.append("- R&D、城镇化率、固定资产投资增速来自年度全国数据并入省级面板。")
	lines.append("- 如需更严格识别，建议补充省级R&D、专利、企业全要素生产率等指标。")

	output_file.write_text("\n".join(lines), encoding="utf-8")


def plot_key_coefficients(key_coef_df: pd.DataFrame, output_path: Path) -> None:
	show_df = key_coef_df.copy()
	if show_df.empty:
		return

	pivot = show_df.pivot(index="variable_display", columns="model", values="coef")
	row_order = [
		"滞后一期数字经济规模/GDP(%)",
		"ln(5G基站数+1)",
		"数字普惠金融指数",
		"ln(R&D投入+1)",
		"城镇化率(%)",
		"固定资产投资增速(%)",
	]
	ordered_rows = [r for r in row_order if r in pivot.index] + [r for r in pivot.index if r not in row_order]
	pivot = pivot.loc[ordered_rows]

	plt.figure(figsize=(10, 6))
	im = plt.imshow(pivot.values, aspect="auto", cmap="RdBu_r")
	plt.colorbar(im, label="系数值")
	plt.xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=15)
	plt.yticks(np.arange(len(pivot.index)), pivot.index)
	plt.title("关键变量系数热力图")

	for i in range(len(pivot.index)):
		for j in range(len(pivot.columns)):
			value = pivot.iloc[i, j]
			if pd.notna(value):
				plt.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9)

	plt.tight_layout()
	plt.savefig(output_path, dpi=300)
	plt.close()


def print_console_summary(metrics_df: pd.DataFrame, key_coef_df: pd.DataFrame) -> None:
	print("\n" + "=" * 30)
	print("数字经济影响机制面板回归完成")
	print("=" * 30)
	print("\n模型拟合优度：")
	print(metrics_df.to_string(index=False, formatters={"r_squared": "{:.4f}".format, "adj_r_squared": "{:.4f}".format}))

	print("\n关键变量系数（含显著性标记）：")
	print(
		key_coef_df[
			["model", "variable_display", "coef", "std_err", "p_value", "signif"]
		].to_string(
			index=False,
			formatters={
				"coef": "{:.4f}".format,
				"std_err": "{:.4f}".format,
				"p_value": "{:.4f}".format,
			},
		)
	)


def main() -> None:
	configure_plot_style()

	if not STATSMODELS_AVAILABLE:
		raise ImportError(
			"未检测到 statsmodels。请先安装依赖: pip install statsmodels"
		)

	base_dir = Path(__file__).resolve().parent
	main_path = base_dir / MAIN_FILE
	national_path = base_dir / NATIONAL_FILE
	output_dir = base_dir / OUTPUT_DIRNAME
	output_dir.mkdir(parents=True, exist_ok=True)

	panel_df = load_and_prepare_panel(main_path, national_path)

	model_specs = [
		ModelSpec(
			name="M1_数字经济占比形成机制",
			dependent="de_ratio",
			independent=["x_ln_5g", "x_dfi", "x_ln_rd", "c_urban", "c_fa"],
		),
		ModelSpec(
			name="M2_经济增长机制",
			dependent="gdp_growth",
			independent=["de_ratio_lag1", "x_ln_5g", "x_dfi", "x_ln_rd", "c_urban", "c_fa"],
		),
		ModelSpec(
			name="M3_创新产出机制_代理",
			dependent="innovation_growth",
			independent=["de_ratio_lag1", "x_ln_5g", "x_dfi", "x_ln_rd", "c_urban", "c_fa"],
		),
		ModelSpec(
			name="M4_企业效率机制_代理",
			dependent="efficiency_growth",
			independent=["de_ratio_lag1", "x_ln_5g", "x_dfi", "x_ln_rd", "c_urban", "c_fa"],
		),
	]

	var_map = {
		"Intercept": "常数项",
		"x_ln_5g": "ln(5G基站数+1)",
		"x_dfi": "数字普惠金融指数",
		"x_ln_rd": "ln(R&D投入+1)",
		"c_urban": "城镇化率(%)",
		"c_fa": "固定资产投资增速(%)",
		"de_ratio_lag1": "滞后一期数字经济规模/GDP(%)",
	}

	core_vars = [
		"x_ln_5g",
		"x_dfi",
		"x_ln_rd",
		"c_urban",
		"c_fa",
		"de_ratio_lag1",
	]

	all_coef_frames = []
	all_key_frames = []
	metrics = []
	fitted_results = {}

	for spec in model_specs:
		result, model_data = fit_panel_fe_model(panel_df, spec)
		fitted_results[spec.name] = result

		coef_df = extract_coef_table(result, spec.name, var_map)
		key_df = coef_df[coef_df["variable"].isin(core_vars)].copy()

		all_coef_frames.append(coef_df)
		all_key_frames.append(key_df)
		metrics.append(extract_model_metrics(result, spec.name, n_obs=len(model_data), dep_name=spec.dependent))

	all_coef_df = pd.concat(all_coef_frames, ignore_index=True)
	key_coef_df = pd.concat(all_key_frames, ignore_index=True)
	metrics_df = pd.DataFrame(metrics)

	panel_output_cols = [
		"province",
		"year",
		"de_ratio",
		"de_ratio_lag1",
		"x_ln_5g",
		"x_dfi",
		"x_ln_rd",
		"c_urban",
		"c_fa",
		"gdp_growth",
		"innovation_growth",
		"efficiency_growth",
	]
	panel_df[panel_output_cols].to_csv(output_dir / "panel_regression_data.csv", index=False, encoding="utf-8-sig")
	all_coef_df.to_csv(output_dir / "regression_coefficients_full.csv", index=False, encoding="utf-8-sig")
	key_coef_df.to_csv(output_dir / "regression_coefficients_key.csv", index=False, encoding="utf-8-sig")
	metrics_df.to_csv(output_dir / "regression_model_metrics.csv", index=False, encoding="utf-8-sig")

	save_model_summaries(fitted_results, output_dir / "regression_summaries.txt")
	save_key_report(key_coef_df, metrics_df, output_dir / "regression_report.md")
	plot_key_coefficients(key_coef_df, output_dir / "fig_key_coefficients_heatmap.png")

	print_console_summary(metrics_df, key_coef_df)
	print("\n结果文件已保存至:", output_dir)


if __name__ == "__main__":
	main()
