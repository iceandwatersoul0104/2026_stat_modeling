from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

# 核心：设置支持中文的字体（Windows系统自带，无需安装）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 - 显示乱码
try:
	from sklearn.decomposition import PCA
	from sklearn.preprocessing import StandardScaler

	SKLEARN_AVAILABLE = True
except Exception:
	SKLEARN_AVAILABLE = False


PROVINCE_COL = "省份"
YEAR_COL = "年份"

MAIN_FILE = "数据面板.csv"
NATIONAL_FILE = "数据面板1.csv"
OUTPUT_DIRNAME = "analysis_outputs"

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


def ensure_numeric(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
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


def map_region(province: str) -> str:
	if province in EAST_REGION:
		return "东部"
	if province in CENTRAL_REGION:
		return "中部"
	if province in WEST_WITH_NE_REGION:
		return "西部（含东北）"
	return "其他"


def load_main_panel(file_path: Path) -> pd.DataFrame:
	df = pd.read_csv(file_path, encoding="utf-8-sig")

	required_cols = [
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
	missing = [c for c in required_cols if c not in df.columns]
	if missing:
		raise ValueError(f"数据面板缺少必要字段: {missing}")

	df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
	df = df.dropna(subset=[PROVINCE_COL, YEAR_COL]).copy()
	df[YEAR_COL] = df[YEAR_COL].astype(int)
	df = df[df[PROVINCE_COL] != "全国"].copy()

	numeric_cols = [
		"5G 基站数 (个)",
		"数字普惠金融指数 (分)",
		"非金融企业杠杆率 (%)",
		"数字经济规模 (亿元)",
		"GDP (亿元)",
		"互联网宽带用户 (万户)",
		"移动电话用户 (万户)",
	]
	df = ensure_numeric(df, numeric_cols)

	df["数字经济占GDP比重 (%)"] = np.where(
		df["GDP (亿元)"] > 0,
		df["数字经济规模 (亿元)"] / df["GDP (亿元)"] * 100,
		np.nan,
	)

	fill_cols = numeric_cols + ["数字经济占GDP比重 (%)"]
	for col in fill_cols:
		df[col] = df.groupby(PROVINCE_COL)[col].transform(
			lambda s: s.interpolate(limit_direction="both")
		)
		df[col] = df[col].fillna(df[col].median())

	return df.sort_values([YEAR_COL, PROVINCE_COL]).reset_index(drop=True)


def load_national_panel(file_path: Path) -> pd.DataFrame:
	df = pd.read_csv(file_path, encoding="utf-8-sig")

	if YEAR_COL not in df.columns:
		raise ValueError("数据面板1缺少年份字段。")

	df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
	df = df.dropna(subset=[YEAR_COL]).copy()
	df[YEAR_COL] = df[YEAR_COL].astype(int)

	return df.sort_values(YEAR_COL).reset_index(drop=True)


def build_standardized_matrix(
	df: pd.DataFrame, indicators: List[str], indicator_polarity: Dict[str, str]
) -> pd.DataFrame:
	std_df = pd.DataFrame(index=df.index)
	for col in indicators:
		positive = indicator_polarity.get(col, "positive") == "positive"
		std_df[col] = minmax_standardize(df[col], positive=positive)
		std_df[col] = std_df[col].fillna(std_df[col].median())
	return std_df


def compute_pca_scores(
	df: pd.DataFrame, indicators: List[str], threshold: float = 0.85
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
	if not SKLEARN_AVAILABLE:
		raise RuntimeError("当前环境不可用 sklearn，无法执行 PCA。")

	x = df[indicators].copy()
	x = x.fillna(x.median(numeric_only=True))

	scaler = StandardScaler()
	x_scaled = scaler.fit_transform(x)

	pca = PCA()
	pcs = pca.fit_transform(x_scaled)
	cum_var = np.cumsum(pca.explained_variance_ratio_)
	n_components = int(np.searchsorted(cum_var, threshold) + 1)
	n_components = max(n_components, 1)

	pca_weights = pca.explained_variance_ratio_[:n_components]
	pca_scores_raw = pcs[:, :n_components].dot(pca_weights)
	pca_scores = normalize_to_100(pd.Series(pca_scores_raw, index=df.index))

	loading_df = pd.DataFrame(
		pca.components_[:n_components].T,
		index=indicators,
		columns=[f"PC{i + 1}" for i in range(n_components)],
	)

	explain_df = pd.DataFrame(
		{
			"主成分": [f"PC{i + 1}" for i in range(n_components)],
			"解释方差比": pca.explained_variance_ratio_[:n_components],
			"累计解释方差比": cum_var[:n_components],
		}
	)

	return pca_scores, loading_df, explain_df


def build_pca_consistency(df: pd.DataFrame) -> pd.DataFrame:
	rows = []
	for year, group in df.groupby(YEAR_COL):
		pearson = group["熵权法综合指数"].corr(group["PCA综合指数"], method="pearson")
		spearman = group["熵权法综合指数"].corr(group["PCA综合指数"], method="spearman")

		entropy_top10 = set(group.nlargest(10, "熵权法综合指数")[PROVINCE_COL])
		pca_top10 = set(group.nlargest(10, "PCA综合指数")[PROVINCE_COL])
		overlap_rate = len(entropy_top10 & pca_top10) / 10.0

		rows.append(
			{
				YEAR_COL: int(year),
				"Pearson相关系数": pearson,
				"Spearman相关系数": spearman,
				"Top10重合率": overlap_rate,
			}
		)

	return pd.DataFrame(rows).sort_values(YEAR_COL).reset_index(drop=True)


def build_regional_stats(df: pd.DataFrame) -> pd.DataFrame:
	stats = (
		df.groupby([YEAR_COL, "区域"], as_index=False)["熵权法综合指数"]
		.agg(区域均值="mean", 区域标准差="std")
		.sort_values([YEAR_COL, "区域"])
	)
	stats["区域变异系数"] = np.where(
		stats["区域均值"].abs() > EPSILON,
		stats["区域标准差"] / stats["区域均值"],
		np.nan,
	)
	return stats


def build_yearly_top10(df: pd.DataFrame) -> pd.DataFrame:
	result = []
	for year, group in df.groupby(YEAR_COL):
		top = group.nlargest(10, "熵权法综合指数").copy()
		top = top[[YEAR_COL, PROVINCE_COL, "熵权法综合指数"]]
		top["排名"] = np.arange(1, len(top) + 1)
		result.append(top[[YEAR_COL, "排名", PROVINCE_COL, "熵权法综合指数"]])
	return pd.concat(result, ignore_index=True)


def build_growth_summary(df: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
	pivot = df.pivot(index=PROVINCE_COL, columns=YEAR_COL, values="熵权法综合指数")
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


def compute_national_trend(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
	indicators = [
		"宽带业务收入 (亿元)",
		"互联网宽带用户 (亿户)",
		"移动电话用户 (亿户)",
		"光缆线路长度 (万公里)",
		"R&D 经费投入 (亿元)",
		"R&D 经费投入强度 (%)",
		"软件业务收入 (亿元)",
		"发明专利授权量 (万件)",
		"第三产业增加值 (亿元)",
		"城镇化率 (%)",
	]

	available = [c for c in indicators if c in df.columns]
	if len(available) < 3:
		raise ValueError("数据面板1可用指标过少，无法构建全国趋势指数。")

	work = df[[YEAR_COL] + available].copy()
	work = ensure_numeric(work, available)
	for col in available:
		work[col] = work[col].interpolate(limit_direction="both")
		work[col] = work[col].fillna(work[col].median())

	std = pd.DataFrame(index=work.index)
	for col in available:
		std[col] = minmax_standardize(work[col], positive=True)

	weights, scores = entropy_weight_method(std)

	trend = work[[YEAR_COL]].copy()
	trend["全国趋势指数"] = normalize_to_100(pd.Series(scores, index=work.index)).values

	weight_df = pd.DataFrame({"指标": available, "权重": weights}).sort_values(
		"权重", ascending=False
	)
	return trend, weight_df


def plot_region_trend(regional_stats: pd.DataFrame, output_dir: Path) -> None:
	pivot = regional_stats.pivot(index=YEAR_COL, columns="区域", values="区域均值")
	plt.figure(figsize=(10, 6))
	for region in pivot.columns:
		plt.plot(pivot.index, pivot[region], marker="o", linewidth=2, label=region)
	plt.title("三大区域数字经济指数时序变化")
	plt.xlabel("年份")
	plt.ylabel("熵权法综合指数")
	plt.legend()
	plt.tight_layout()
	plt.savefig(output_dir / "fig_region_trend.png", dpi=300)
	plt.close()


def plot_province_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
	pivot = df.pivot(index=PROVINCE_COL, columns=YEAR_COL, values="熵权法综合指数")
	order = pivot.mean(axis=1).sort_values(ascending=False).index
	pivot = pivot.loc[order]

	plt.figure(figsize=(12, 10))
	im = plt.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
	plt.colorbar(im, label="熵权法综合指数")
	plt.title("省份-年份数字经济指数热力图")
	plt.xlabel("年份")
	plt.ylabel("省份")
	plt.xticks(np.arange(len(pivot.columns)), pivot.columns)
	plt.yticks(np.arange(len(pivot.index)), pivot.index)
	plt.tight_layout()
	plt.savefig(output_dir / "fig_province_year_heatmap.png", dpi=300)
	plt.close()


def plot_representative_provinces(df: pd.DataFrame, output_dir: Path) -> None:
	latest_year = int(df[YEAR_COL].max())
	latest_top = (
		df[df[YEAR_COL] == latest_year]
		.nlargest(5, "熵权法综合指数")[PROVINCE_COL]
		.tolist()
	)

	plt.figure(figsize=(10, 6))
	for province in latest_top:
		sample = df[df[PROVINCE_COL] == province].sort_values(YEAR_COL)
		plt.plot(
			sample[YEAR_COL],
			sample["熵权法综合指数"],
			marker="o",
			linewidth=2,
			label=province,
		)

	plt.title(f"代表省份数字经济指数变化（{latest_year}年Top5）")
	plt.xlabel("年份")
	plt.ylabel("熵权法综合指数")
	plt.legend(ncol=2)
	plt.tight_layout()
	plt.savefig(output_dir / "fig_representative_provinces_trend.png", dpi=300)
	plt.close()


def plot_national_vs_provincial(compare_df: pd.DataFrame, output_dir: Path) -> None:
	plt.figure(figsize=(10, 6))
	plt.plot(
		compare_df[YEAR_COL],
		compare_df["省级平均指数"],
		marker="o",
		linewidth=2,
		label="省级平均指数",
	)
	plt.plot(
		compare_df[YEAR_COL],
		compare_df["全国趋势指数"],
		marker="s",
		linewidth=2,
		label="全国趋势指数（补充）",
	)
	plt.title("省级平均与全国趋势指数对照")
	plt.xlabel("年份")
	plt.ylabel("指数")
	plt.legend()
	plt.tight_layout()
	plt.savefig(output_dir / "fig_national_vs_provincial_mean.png", dpi=300)
	plt.close()


def print_summary(
	weights_df: pd.DataFrame,
	top10_df: pd.DataFrame,
	regional_stats: pd.DataFrame,
	pca_consistency_df: pd.DataFrame,
	pca_enabled: bool,
	output_dir: Path,
) -> None:
	print("\n" + "=" * 24)
	print("熵权法指标权重（降序）")
	print("=" * 24)
	print(weights_df.to_string(index=False, formatters={"权重": "{:.4f}".format}))

	print("\n" + "=" * 24)
	print("年度Top10省份（熵权法）")
	print("=" * 24)
	for year, group in top10_df.groupby(YEAR_COL):
		print(f"\n{year}年")
		display = group[["排名", PROVINCE_COL, "熵权法综合指数"]].copy()
		print(display.to_string(index=False, formatters={"熵权法综合指数": "{:.2f}".format}))

	print("\n" + "=" * 24)
	print("区域统计（均值/标准差/变异系数）")
	print("=" * 24)
	region_disp = regional_stats.copy()
	print(
		region_disp.to_string(
			index=False,
			formatters={
				"区域均值": "{:.2f}".format,
				"区域标准差": "{:.2f}".format,
				"区域变异系数": "{:.4f}".format,
			},
		)
	)

	print("\n" + "=" * 24)
	print("熵权法-PCA一致性")
	print("=" * 24)
	if pca_enabled:
		print(
			pca_consistency_df.to_string(
				index=False,
				formatters={
					"Pearson相关系数": "{:.4f}".format,
					"Spearman相关系数": "{:.4f}".format,
					"Top10重合率": "{:.2%}".format,
				},
			)
		)
	else:
		print("当前环境未安装 sklearn，已跳过 PCA 对照分析。")

	print("\n结果输出目录:", output_dir)
	print("CSV文件: province_year_index.csv, entropy_weights.csv, regional_stats.csv, yearly_top10.csv")
	print("图表文件: fig_region_trend.png, fig_province_year_heatmap.png, fig_representative_provinces_trend.png, fig_national_vs_provincial_mean.png")


def main() -> None:
	configure_plot_style()

	base_dir = Path(__file__).resolve().parent
	main_path = base_dir / MAIN_FILE
	national_path = base_dir / NATIONAL_FILE
	output_dir = base_dir / OUTPUT_DIRNAME
	output_dir.mkdir(parents=True, exist_ok=True)

	panel_df = load_main_panel(main_path)

	indicators = [
		"5G 基站数 (个)",
		"数字普惠金融指数 (分)",
		"数字经济规模 (亿元)",
		"互联网宽带用户 (万户)",
		"移动电话用户 (万户)",
		"数字经济占GDP比重 (%)",
		"非金融企业杠杆率 (%)",
	]
	polarity = {
		"5G 基站数 (个)": "positive",
		"数字普惠金融指数 (分)": "positive",
		"数字经济规模 (亿元)": "positive",
		"互联网宽带用户 (万户)": "positive",
		"移动电话用户 (万户)": "positive",
		"数字经济占GDP比重 (%)": "positive",
		"非金融企业杠杆率 (%)": "negative",
	}

	std_matrix = build_standardized_matrix(panel_df, indicators, polarity)
	entropy_weights, entropy_scores = entropy_weight_method(std_matrix)

	panel_df["熵权法综合得分"] = entropy_scores
	panel_df["熵权法综合指数"] = normalize_to_100(
		pd.Series(entropy_scores, index=panel_df.index)
	).values
	panel_df["区域"] = panel_df[PROVINCE_COL].map(map_region)

	weight_df = (
		pd.DataFrame({"指标": indicators, "权重": entropy_weights})
		.sort_values("权重", ascending=False)
		.reset_index(drop=True)
	)

	pca_enabled = False
	pca_consistency_df = pd.DataFrame()
	pca_explain_df = pd.DataFrame()
	pca_loading_df = pd.DataFrame()

	if SKLEARN_AVAILABLE:
		pca_scores, pca_loading_df, pca_explain_df = compute_pca_scores(
			panel_df, indicators, threshold=0.85
		)
		panel_df["PCA综合指数"] = pca_scores.values
		pca_consistency_df = build_pca_consistency(panel_df)
		pca_enabled = True
	else:
		panel_df["PCA综合指数"] = np.nan

	regional_stats = build_regional_stats(panel_df)
	yearly_top10 = build_yearly_top10(panel_df)
	growth_df = build_growth_summary(panel_df, start_year=2020, end_year=2025)

	national_df = load_national_panel(national_path)
	national_trend_df, national_weight_df = compute_national_trend(national_df)

	provincial_mean_df = (
		panel_df.groupby(YEAR_COL, as_index=False)["熵权法综合指数"]
		.mean()
		.rename(columns={"熵权法综合指数": "省级平均指数"})
	)
	compare_df = provincial_mean_df.merge(national_trend_df, on=YEAR_COL, how="inner")

	output_columns = [
		PROVINCE_COL,
		YEAR_COL,
		"区域",
		"熵权法综合得分",
		"熵权法综合指数",
		"PCA综合指数",
	]
	panel_df[output_columns].sort_values([YEAR_COL, "熵权法综合指数"], ascending=[True, False]).to_csv(
		output_dir / "province_year_index.csv", index=False, encoding="utf-8-sig"
	)
	weight_df.to_csv(output_dir / "entropy_weights.csv", index=False, encoding="utf-8-sig")
	regional_stats.to_csv(output_dir / "regional_stats.csv", index=False, encoding="utf-8-sig")
	yearly_top10.to_csv(output_dir / "yearly_top10.csv", index=False, encoding="utf-8-sig")
	growth_df.to_csv(output_dir / "province_growth_2020_2025.csv", index=False, encoding="utf-8-sig")
	compare_df.to_csv(output_dir / "national_vs_provincial_trend.csv", index=False, encoding="utf-8-sig")
	national_weight_df.to_csv(
		output_dir / "national_entropy_weights.csv", index=False, encoding="utf-8-sig"
	)

	if pca_enabled:
		pca_consistency_df.to_csv(
			output_dir / "pca_consistency.csv", index=False, encoding="utf-8-sig"
		)
		pca_explain_df.to_csv(
			output_dir / "pca_explained_variance.csv", index=False, encoding="utf-8-sig"
		)
		pca_loading_df.to_csv(
			output_dir / "pca_loadings.csv", index=True, encoding="utf-8-sig"
		)

	plot_region_trend(regional_stats, output_dir)
	plot_province_heatmap(panel_df, output_dir)
	plot_representative_provinces(panel_df, output_dir)
	plot_national_vs_provincial(compare_df, output_dir)

	print_summary(
		weights_df=weight_df,
		top10_df=yearly_top10,
		regional_stats=regional_stats,
		pca_consistency_df=pca_consistency_df,
		pca_enabled=pca_enabled,
		output_dir=output_dir,
	)


if __name__ == "__main__":
	main()
