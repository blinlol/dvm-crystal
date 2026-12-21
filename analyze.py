from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


GRID_COLUMNS = [f"launch_grid_{index}" for index in range(1, 5)]
OLD_PLOT_NAMES = {
	"target_distribution.png",
	"correlation_heatmap.png",
	"time_vs_processors.png",
	"time_by_threads.png",
	"time_by_program.png",
	"normalized_parallel_time_distribution.png",
	"speedup_vs_processors.png",
}


def load_dataset(csv_path: Path) -> pd.DataFrame:
	df = pd.read_csv(csv_path)
	return df


def print_basic_stats(df: pd.DataFrame) -> None:
	print("=== Общая информация ===")
	print(f"Строки: {len(df):,}")
	print(f"Столбцы: {df.shape[1]:,}")
	print("\n=== Типы данных ===")
	print(df.dtypes.sort_values())

	print("\n=== Пропуски (топ-20) ===")
	missing = df.isna().sum().sort_values(ascending=False)
	print(missing.head(20))

	dup_count = df.duplicated().sum()
	print(f"\nДубликаты строк: {dup_count:,}")

	numeric_cols = df.select_dtypes(include="number").columns
	numeric_df = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
	non_finite = (~np.isfinite(numeric_df)).sum().sum()
	if non_finite > 0:
		print(f"\nНайдено нечисловых значений в числовых колонках (NaN/inf): {non_finite:,}")
	print("\n=== Числовая статистика ===")
	print(numeric_df.describe().T)

	cat_cols = df.select_dtypes(include=["object", "category"]).columns
	if len(cat_cols) > 0:
		print("\n=== Категориальные признаки (value_counts, топ-10) ===")
		for col in cat_cols:
			print(f"\n[{col}]")
			print(df[col].value_counts(dropna=False).head(10))


def save_plot(fig: plt.Figure, out_dir: Path, name: str, rect: tuple[float, float, float, float] | None = None) -> None:
	out_dir.mkdir(parents=True, exist_ok=True)
	out_path = out_dir / name
	if rect is None:
		fig.tight_layout()
	else:
		fig.tight_layout(rect=rect)
	fig.savefig(out_path, dpi=150)
	plt.close(fig)


def program_dir_name(name: object) -> str:
	if pd.isna(name):
		text = "unknown"
	else:
		text = str(name)
	cleaned = text.replace("/", "_").replace("\\", "_").strip()
	return cleaned or "unknown"


def _metric_range(series: pd.Series) -> str:
	values = series.replace([np.inf, -np.inf], np.nan).dropna()
	if values.empty:
		return "нет данных"
	return f"min={values.min():.4g} mean={values.mean():.4g} max={values.max():.4g}"


def print_program_summary(df: pd.DataFrame, program_name: object) -> None:
	print(f"\n=== Программа: {program_name} ===")
	print(f"Запусков: {len(df):,}")
	if "parallel_execution_time" in df.columns:
		print(f"parallel_execution_time: {_metric_range(df['parallel_execution_time'])}")
	if "target_speedup" in df.columns:
		print(f"target_speedup: {_metric_range(df['target_speedup'])}")


def remove_old_plots(out_dir: Path) -> None:
	if not out_dir.exists():
		return
	for path in out_dir.rglob("*"):
		if path.is_file() and path.name in OLD_PLOT_NAMES:
			path.unlink()
	directories = [path for path in out_dir.rglob("*") if path.is_dir()]
	for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
		if path != out_dir and not any(path.iterdir()):
			path.rmdir()


def format_number(value: object) -> str:
	try:
		number = float(value)
	except (TypeError, ValueError):
		return str(value)
	if math.isfinite(number) and number.is_integer():
		return str(int(number))
	if math.isfinite(number):
		return f"{number:g}"
	return str(value)


def format_percent(value: float) -> str:
	if not np.isfinite(value):
		return "0%"
	text = f"{value:.1f}"
	if text.endswith(".0"):
		text = text[:-2]
	return f"{text}%"


def dispersion_percent(median: float, std: float, count: float) -> float:
	"""Разброс в процентах: 100 * std / median. Ноль, если повтор один или медиана нулевая."""
	if count <= 1 or median == 0 or not np.isfinite(median) or not np.isfinite(std):
		return 0.0
	return float(100.0 * std / median)


def process_counts(df: pd.DataFrame) -> pd.Series:
	grid_cols = [column for column in GRID_COLUMNS if column in df.columns]
	if grid_cols:
		product = df[grid_cols].apply(pd.to_numeric, errors="coerce").fillna(1).prod(axis=1)
	else:
		product = pd.Series(1.0, index=df.index)
	if "dvmh_grid_size" not in df.columns:
		return product
	direct = pd.to_numeric(df["dvmh_grid_size"], errors="coerce")
	return direct.fillna(product)


def grid_shapes(df: pd.DataFrame) -> pd.Series:
	grid_cols = [column for column in GRID_COLUMNS if column in df.columns]
	if not grid_cols:
		return pd.Series([()] * len(df), index=df.index)

	def shape(row: pd.Series) -> tuple:
		dims = []
		for column in grid_cols:
			number = pd.to_numeric(row[column], errors="coerce")
			dims.append(1 if pd.isna(number) else int(number) if float(number).is_integer() else float(number))
		return tuple(dims)

	return df.apply(shape, axis=1)


def format_shape(shape: tuple) -> str:
	dims = list(shape)
	while len(dims) > 1 and dims[-1] == 1:
		dims.pop()
	if not dims:
		return "1"
	return "×".join(format_number(dim) for dim in dims)


def with_configuration(df: pd.DataFrame) -> pd.DataFrame:
	work = df.copy()
	work["_processes"] = process_counts(work)
	work["_threads"] = pd.to_numeric(work["launch_threads"], errors="coerce")
	work["_shape"] = grid_shapes(work)
	ambiguous = {
		processes
		for processes, group in work.groupby("_processes", dropna=False)
		if group["_shape"].nunique() > 1
	}
	labels = []
	for processes, threads, shape in zip(work["_processes"], work["_threads"], work["_shape"]):
		label = f"{format_number(processes)}×{format_number(threads)}"
		if processes in ambiguous:
			label = f"{label} (сетка {format_shape(shape)})"
		labels.append(label)
	work["_config"] = labels
	return work


def input_size_column(df: pd.DataFrame) -> str | None:
	ranked: list[tuple[int, str]] = []
	for column in df.columns:
		if not str(column).startswith("param_"):
			continue
		series = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
		unique = int(series.nunique())
		if unique > 1:
			ranked.append((unique, str(column)))
	if not ranked:
		return None
	ranked.sort(key=lambda item: (-item[0], item[1]))
	return ranked[0][1]


def speedup_summary(df: pd.DataFrame) -> tuple[str | None, pd.DataFrame | None]:
	size_col = input_size_column(df)
	if size_col is None or "target_speedup" not in df.columns or "launch_threads" not in df.columns:
		return size_col, None
	labeled = with_configuration(df)
	labeled["_size"] = pd.to_numeric(labeled[size_col], errors="coerce")
	labeled["_speedup"] = pd.to_numeric(labeled["target_speedup"], errors="coerce")
	labeled = labeled.replace([np.inf, -np.inf], np.nan)
	labeled = labeled.dropna(subset=["_size", "_speedup", "_config", "_processes", "_threads"])
	if labeled.empty:
		return size_col, None
	summary = (
		labeled.groupby(["_size", "_config", "_processes", "_threads"], dropna=False)["_speedup"]
		.agg(median="median", std="std", count="count")
		.reset_index()
	)
	summary["std"] = summary["std"].fillna(0.0)
	summary["dispersion_pct"] = [
		dispersion_percent(median, std, count)
		for median, std, count in zip(summary["median"], summary["std"], summary["count"])
	]
	return size_col, summary


def config_order(summary: pd.DataFrame) -> list[str]:
	ordered = (
		summary[["_config", "_processes", "_threads"]]
		.drop_duplicates()
		.sort_values(["_processes", "_threads", "_config"], kind="mergesort")
	)
	return ordered["_config"].astype(str).tolist()


def use_log_scale(sizes: pd.Series) -> bool:
	clean = pd.to_numeric(sizes, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
	if clean.empty or bool((clean <= 0).any()):
		return False
	low = float(clean.min())
	high = float(clean.max())
	return high / low >= 10


def size_axis_label(size_col: str) -> str:
	if size_col.startswith("param_"):
		return size_col[len("param_"):]
	return size_col


def draw_speedup_lines(
	ax: plt.Axes,
	summary: pd.DataFrame,
	size_col: str,
	title: str,
	label_size: int = 8,
) -> None:
	order = config_order(summary)
	palette = sns.color_palette("deep", n_colors=max(len(order), 1))
	for color, config in zip(palette, order):
		part = summary[summary["_config"] == config].sort_values("_size")
		ax.errorbar(
			part["_size"],
			part["median"],
			yerr=part["std"],
			marker="o",
			color=color,
			label=config,
			capsize=3,
			linewidth=1.5,
			linestyle="-",
		)
		for _, row in part.iterrows():
			ax.annotate(
				format_percent(float(row["dispersion_pct"])),
				(row["_size"], row["median"] + row["std"]),
				textcoords="offset points",
				xytext=(0, 6),
				ha="center",
				va="bottom",
				fontsize=label_size,
				color=color,
			)
	ax.axhline(1.0, color="0.4", linestyle="--", linewidth=1, label="без ускорения")
	if use_log_scale(summary["_size"]):
		ax.set_xscale("log")
	low, high = ax.get_ylim()
	low = min(low, 1.0)
	high = max(high, 1.0)
	ax.set_ylim(low, high + (high - low) * 0.18)
	ax.set_xlabel(size_axis_label(size_col))
	ax.set_ylabel("медиана ускорения")
	ax.set_title(title)
	ax.legend(title="процессы × потоки")


def plot_speedup_lines(summary: pd.DataFrame, size_col: str, out_dir: Path, program_name: object) -> None:
	fig, ax = plt.subplots(figsize=(8, 5.4))
	draw_speedup_lines(ax, summary, size_col, f"Ускорение ({program_name})")
	save_plot(fig, out_dir, "speedup_vs_size.png")


def plot_speedup_heatmap(summary: pd.DataFrame, size_col: str, out_dir: Path, program_name: object) -> None:
	order = config_order(summary)
	sizes = sorted(summary["_size"].unique())
	median = summary.pivot(index="_size", columns="_config", values="median").reindex(index=sizes, columns=order)
	dispersion = summary.pivot(index="_size", columns="_config", values="dispersion_pct").reindex(index=sizes, columns=order)
	annotations = np.empty(median.shape, dtype=object)
	for row_index, size in enumerate(median.index):
		for column_index, config in enumerate(median.columns):
			value = median.loc[size, config]
			percent = dispersion.loc[size, config]
			if pd.isna(value):
				annotations[row_index, column_index] = ""
			else:
				annotations[row_index, column_index] = f"{float(value):.2f}\n{format_percent(float(percent))}"
	width = max(6.5, 1.8 * len(order) + 2)
	height = max(4.2, 0.8 * len(sizes) + 2)
	fig, ax = plt.subplots(figsize=(width, height))
	sns.heatmap(
		median,
		cmap="vlag",
		center=1.0,
		annot=annotations,
		fmt="",
		linewidths=0.5,
		ax=ax,
		cbar_kws={"label": "медиана ускорения"},
	)
	ax.set_yticklabels([format_number(size) for size in median.index], rotation=0)
	ax.set_xlabel("процессы × потоки")
	ax.set_ylabel(size_axis_label(size_col))
	ax.set_title(f"Ускорение по конфигурациям ({program_name})")
	save_plot(fig, out_dir, "speedup_heatmap.png")


def generate_program_plots(
	df: pd.DataFrame,
	out_dir: Path,
	program_name: object,
) -> tuple[str | None, pd.DataFrame | None]:
	size_col, summary = speedup_summary(df)
	if size_col is None or summary is None:
		print(f"График ускорения для {program_name} пропущен: нет размера входа или target_speedup")
		return size_col, None
	plot_speedup_lines(summary, size_col, out_dir, program_name)
	plot_speedup_heatmap(summary, size_col, out_dir, program_name)
	return size_col, summary


def plot_speedup_overview(
	items: list[tuple[object, str | None, pd.DataFrame | None]],
	out_dir: Path,
) -> None:
	if not items:
		return
	count = len(items)
	columns = 2 if count > 1 else 1
	rows = math.ceil(count / columns)
	fig, axes = plt.subplots(rows, columns, figsize=(8.4 * columns, 5.4 * rows), squeeze=False)
	for index, (program_name, size_col, summary) in enumerate(items):
		ax = axes[index // columns][index % columns]
		if size_col is None or summary is None:
			ax.set_axis_off()
			ax.set_title(str(program_name))
			ax.text(
				0.5,
				0.5,
				"нет данных для графика ускорения",
				ha="center",
				va="center",
				transform=ax.transAxes,
			)
			continue
		draw_speedup_lines(ax, summary, size_col, str(program_name), label_size=7)
	for index in range(count, rows * columns):
		axes[index // columns][index % columns].set_axis_off()
	fig.suptitle("Ускорение от размера входа и конфигурации", fontsize=14)
	save_plot(fig, out_dir, "speedup_overview.png", rect=(0, 0, 1, 0.96))


def generate_plots(df: pd.DataFrame, out_dir: Path) -> None:
	sns.set_theme(style="whitegrid")
	plt.rcParams["font.family"] = "DejaVu Sans"
	remove_old_plots(out_dir)

	work = df.copy()
	if "program_name" not in work.columns:
		work["program_name"] = "dataset"
	if "target_speedup" not in work.columns:
		print("Колонка target_speedup не найдена, графики ускорения пропущены")
		return

	print("\n=== Сводка по программам ===")
	items: list[tuple[object, str | None, pd.DataFrame | None]] = []
	for program_name, program_df in work.groupby("program_name", dropna=False):
		print_program_summary(program_df, program_name)
		size_col, summary = generate_program_plots(
			program_df,
			out_dir / program_dir_name(program_name),
			program_name,
		)
		items.append((program_name, size_col, summary))
	plot_speedup_overview(items, out_dir)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Анализ feature_dataset.csv")
	parser.add_argument(
		"--csv",
		type=Path,
		default=Path("data/processed/feature_dataset.csv"),
		help="Путь к CSV файлу",
	)
	parser.add_argument(
		"--out",
		type=Path,
		default=Path("reports/plots"),
		help="Папка для сохранения графиков",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	df = load_dataset(args.csv)
	print_basic_stats(df)
	generate_plots(df, args.out)
	print(f"\nГрафики сохранены в: {args.out.resolve()}")


if __name__ == "__main__":
	main()
