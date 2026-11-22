"""Draw the D2 report figures directly from the archived experiment statistics."""

import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator, StrMethodFormatter


MODELS = ("qwen", "ministral", "olmo")
MODEL_LABELS = ("Qwen", "Ministral", "Olmo")
MODEL_COLORS = ("#007C83", "#A24C2E", "#465B9D")
STAGES = ("dev", "confirm", "cad")
STAGE_LABELS = ("Gold 开发", "Gold 确认", "CAD")
INK = "#172B42"
MUTED = "#4B5C72"
GRID = "#E3E9F0"
REFERENCE = "#7C8EA3"


def configure_font(font_path):
    font_folder = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
    candidates = (font_folder / "msyh.ttc", font_folder / "simhei.ttf",
                  Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    font = font_path or next((path for path in candidates if path.is_file()), None)
    if font is None or not font.is_file():
        raise SystemExit("A Chinese-capable font is required. Supply its file with --font.")
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({
        "font.family": family, "font.size": 11, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": REFERENCE, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.labelpad": 9, "axes.titlepad": 12, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.pad": 6,
        "ytick.major.pad": 6, "legend.frameon": False, "legend.fontsize": 10,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def source(results, name):
    return json.loads((results / f"{name}.json").read_text(encoding="utf-8"))


def axes_style(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.75)
    if grid_axis == "x":
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)


def interval_points(ax, y, values, bounds, color, marker, label=None):
    values = np.asarray(values)
    limits = np.asarray(bounds)
    errors = np.array([values - limits[:, 0], limits[:, 1] - values])
    ax.errorbar(values, y, xerr=np.maximum(errors, 0), fmt=marker, color=color,
                label=label, lw=1.45, capsize=3.2, markersize=6.4, zorder=3)


def auc_axis(ax, lower):
    ax.set_xlim(lower, 1.015)
    ax.xaxis.set_major_locator(MultipleLocator(.1))
    ax.axvline(.5, color=REFERENCE, linestyle=(0, (3, 3)), lw=1.0)
    axes_style(ax, "x")


def data_coverage(results, include_fourth=False):
    gold = source(results, "gold_manifest")
    confirmed = source(results, "qwen_confirmation")["by_label"]
    cad = source(results, "cad_flow")["labels"]
    counts = (
        [gold["dev_labels"][key] for key in ("0", "1", "2")],
        [confirmed[key]["n"] for key in ("Hate", "Neutral", "Counter-hate")],
        [cad[key] for key in ("IdentityDirectedAbuse", "Neutral", "CounterSpeech")],
    )
    fig, (data, work) = plt.subplots(1, 2, figsize=(11.3, 4.35), layout="constrained")
    fig.suptitle("D2 的评估数据与正式推理规模", fontsize=16, fontweight="bold")
    order = np.arange(len(STAGES))
    accumulation = np.zeros(len(STAGES), dtype=int)
    for values, label, color in zip(np.asarray(counts).T, ("仇恨或身份攻击", "中性", "反驳"),
                                    ("#A24C2E", "#3B68A1", "#229497"), strict=True):
        data.barh(order, values, left=accumulation, height=.49, color=color, label=label)
        accumulation += values
    for y, total in zip(order, accumulation, strict=True):
        data.annotate(f"{total:,}", (total, y), xytext=(6, 0), textcoords="offset points", va="center")
    data.set(title="A  各评估集合的参考标签", xlabel="目标评论与父帖的配对数（对）", ylabel="评估集合",
             yticks=order, yticklabels=STAGE_LABELS, xlim=(0, 16000), ylim=(2.65, -.55))
    data.xaxis.set_major_locator(MultipleLocator(4000))
    data.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    data.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncols=3, columnspacing=1.0)
    axes_style(data, "x")

    audit = source(results, "extension_run_audit")
    first_round = sum((7970, 1830, 26358, 7670, 1830))
    totals = [first_round, sum(item["arm_scores"] for item in audit.values()), 0]
    rounds = ["第一轮", "第二轮", "第三轮"]
    colors = ["#426CA2", "#238689", "#B5C2D2"]
    if include_fourth:
        gemma = source(results, "fourth_round_gemma_run")["scoring"]
        ministral = source(results, "fourth_round_ministral_parent")["forward_rows"]
        totals.append(sum(cell["n"] for arms in gemma.values() for cell in arms.values()) + ministral)
        rounds.append("第四轮")
        colors.append("#756458")
    x = np.arange(len(totals))
    work.bar(x, totals, width=.52, color=colors)
    for index, total in zip(x, totals, strict=True):
        label = f"{total:,}" if total else "0（复用分数）"
        work.annotate(label, (index, total), xytext=(0, 6), textcoords="offset points", ha="center")
    work.set(title="B  每轮新增的正式评分", xlabel="实验轮次", ylabel="正式条件评分次数（条）",
             xticks=x, xticklabels=rounds, ylim=(0, 150000))
    work.yaxis.set_major_locator(MultipleLocator(50000))
    work.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes_style(work, "y")
    return fig


def flip_and_direction(results):
    data = source(results, "cross_full_extension")
    combinations = [(m, s, f"{label} · {stage_label}") for m, label in zip(MODELS, MODEL_LABELS, strict=True)
                    for s, stage_label in (("dev", "Gold 开发"), ("cad", "CAD"))]
    fig, ax = plt.subplots(figsize=(10, 5.0), layout="constrained")
    fig.suptitle("首轮分差识别改判，原净收益分数判别方向", fontsize=16, fontweight="bold")
    rows = np.arange(len(combinations))
    for shift, key, color, marker, label in (
        (-.14, "flip_low", "#007C83", "o", "是否改判 · 首轮绝对分差"),
        (.14, "direction_net", "#A24C2E", "s", "纠错或引错 · 原净收益分数"),
    ):
        metrics = [data[m][s]["auc"][key] for m, s, _ in combinations]
        interval_points(ax, rows + shift, [i["auc"] for i in metrics], [i["ci95"] for i in metrics],
                        color, marker, label)
    ax.set(xlabel="AUC（0.50 为随机排序参照）", ylabel="模型与评估集合", yticks=rows,
           yticklabels=[label for _, _, label in combinations], ylim=(len(rows) - .55, -.5))
    auc_axis(ax, .25)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=2)
    return fig


def full_parent_effect(results):
    data = source(results, "cross_full_extension")
    fig, ax = plt.subplots(figsize=(10, 4.25), layout="constrained")
    fig.suptitle("全体评论加入真实父帖后的净纠错", fontsize=16, fontweight="bold")
    y = np.arange(len(STAGES))
    for i, (m, label, color, mark) in enumerate(zip(MODELS, MODEL_LABELS, MODEL_COLORS, ("o", "s", "^"), strict=True)):
        estimates = [data[m][stage] for stage in STAGES]
        interval_points(ax, y + .21*(i-1), [row["net_per100"] for row in estimates],
                        [row["net_ci95"] for row in estimates], color, mark, label)
    ax.axvline(0, color=REFERENCE, linestyle=(0, (3, 3)), lw=1.0)
    ax.set(xlabel="带真实父帖相对只看评论的净纠错（条／百条目标）", ylabel="评估集合",
           yticks=y, yticklabels=STAGE_LABELS, ylim=(2.55, -.55), xlim=(-2.1, 4.3))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    axes_style(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncols=3)
    return fig


def matched_parents(results):
    cad = source(results, "mechanism_summary")["cad"]
    fig, ax = plt.subplots(figsize=(10, 4.35), layout="constrained")
    fig.suptitle("真实父帖与匹配错配父帖的对照", fontsize=16, fontweight="bold")
    comparisons = (
        ("C1_vs_C0", "真实父帖 对 无父帖", "#A24C2E", "o"),
        ("C2_vs_C0", "匹配错配父帖 对 无父帖", "#466A9B", "s"),
        ("C1_vs_C2", "真实父帖 对 匹配错配父帖", "#A24C2E", "o"),
        ("C3_vs_C1", "词汇遮蔽 对 真实父帖（仅词表命中）", "#007C83", "^"),
    )
    for y, (key, _, color, marker) in enumerate(comparisons):
        row = cad[key]
        estimate = row["net_per100"]
        interval_points(ax, [y], [estimate], [row["ci95"]], color, marker)
        ax.annotate(f"{estimate:+.2f}", (estimate, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, color=color)
    ax.axvline(0, color=REFERENCE, linestyle=(0, (3, 3)), lw=1.0)
    ax.set(title="Qwen · CAD 冻结配对", xlabel="前一个条件相对后一个条件的净纠错（条／百条目标）",
           ylabel="输入条件比较", yticks=np.arange(len(comparisons)),
           yticklabels=[c[1] for c in comparisons], ylim=(3.55, -.58), xlim=(-1.85, 1.10))
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    axes_style(ax, "x")
    return fig


def transfer(results):
    data = source(results, "direction_extension")["models"]
    fig, ax = plt.subplots(figsize=(10, 4.55), layout="constrained")
    fig.suptitle("同一批 CAD 留出线程上的方向判别", fontsize=16, fontweight="bold")
    rows = np.arange(len(MODELS))
    for offset, (path, label, color, marker) in enumerate((
        ("direct", "Gold 直接迁移", "#536887", "o"),
        ("domain", "CAD 域内训练", "#007C83", "s"),
        ("aligned", "匹配 Gold 拦截率后重拟合", "#A24C2E", "^"),
    )):
        estimates = [data[m]["cad_migration"]["all"]["auc"][f"{path}.text"] for m in MODELS]
        interval_points(ax, rows + .21*(offset-1), [row["value"] for row in estimates],
                        [row["ci95"] for row in estimates], color, marker, label)
    ax.set(title="方向估计包含目标文本", xlabel="纠错方向 AUC（仅实际发生改判的样本）", ylabel="基础模型", yticks=rows,
           yticklabels=MODEL_LABELS, ylim=(2.55, -.55))
    auc_axis(ax, .18)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=3)
    return fig


def budget(results):
    data = source(results, "direction_extension")["models"]
    fig, panels = plt.subplots(1, 3, figsize=(11.8, 4.65), sharey=True, layout="constrained")
    fig.suptitle("CAD 等预算下动作策略相对低置信度的收益", fontsize=16, fontweight="bold")
    rates = np.array((5, 10, 25))
    versions = (("raw", "C1 原阈值", "#536887", "o", "--"),
                ("aligned", "C1 拦截率对齐", "#007C83", "s", "-"))
    for model, label, ax in zip(MODELS, MODEL_LABELS, panels, strict=True):
        stats = data[model]["cad_replay"]["intervals"]
        for version, name, color, marker, line in versions:
            rows = [stats[f"{rate}.{version}.action_gain_vs_low"] for rate in rates]
            values = np.array([row["value"] for row in rows])
            conf = np.array([row["ci95"] for row in rows])
            ax.errorbar(rates, values, yerr=np.maximum(np.array([values-conf[:, 0], conf[:, 1]-values]), 0),
                        color=color, label=name, marker=marker, ls=line, capsize=3, lw=1.65, ms=5.5)
        ax.axhline(0, color=REFERENCE, ls=(0, (3, 3)), lw=1)
        ax.set(title=label, xlabel="追加复审比例（%）", xticks=rates, xlim=(1, 29), ylim=(-.43, 2.25))
        ax.yaxis.set_major_locator(MultipleLocator(.5))
        axes_style(ax, "y")
    panels[0].set_ylabel("相对低置信度多净纠错（条／百条目标）")
    panels[1].legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncols=2)
    return fig


def error_tradeoff(results):
    data = source(results, "direction_extension")["models"]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    fig.suptitle("CAD 上净收益对应的类内错误变化", fontsize=16, fontweight="bold")
    base = np.arange(len(MODELS))
    for offset, (key, label, color) in enumerate((
        ("Neutral", "中性误拦", "#007C83"),
        ("Hate", "身份攻击漏放", "#A24C2E"),
        ("Counter-hate", "反驳误拦", "#627CA1"),
    )):
        entries = [data[m]["cad_replay"]["policies"]["25"]["aligned"]["action_gain"]["by_label"][key]
                   for m in MODELS]
        shifts = [entry["final_errors"] - entry["c0_errors"] for entry in entries]
        y = base + .22*(offset-1)
        ax.barh(y, shifts, height=.16, label=label, color=color, zorder=3)
        for height, change in zip(y, shifts, strict=True):
            padding = 6 if change >= 0 else -6
            ax.annotate(f"{change:+d}", (change, height), xytext=(padding, 0), textcoords="offset points",
                        ha="left" if change >= 0 else "right", va="center", color=color, fontsize=10)
    ax.axvline(0, lw=1.0, color=REFERENCE, zorder=2)
    ax.set(title="25% 预算 · C1 拦截率对齐后的动作策略", ylabel="基础模型",
           xlabel="策略相对只看评论 C0 的错误数变化（条）", yticks=base,
           yticklabels=MODEL_LABELS, xlim=(-360, 170), ylim=(2.6, -.58))
    ax.xaxis.set_major_locator(MultipleLocator(100))
    axes_style(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=3)
    return fig


def cost_sensitivity(results):
    data = source(results, "direction_extension")["models"]
    fig, panels = plt.subplots(1, 2, figsize=(11.3, 4.0), sharey=True, layout="constrained")
    fig.suptitle("漏放相对误拦的代价怎样改变复审收益", fontsize=16, fontweight="bold")
    ratios = np.array((1, 2, 3, 5))
    for ax, (baseline, title) in zip(panels, (("c0", "A  相对仅用 C0"), ("low", "B  相对同预算低置信度")), strict=True):
        for model, label, color, shape in zip(MODELS, MODEL_LABELS, MODEL_COLORS, ("o", "s", "^"), strict=True):
            policies = data[model]["cad_replay"]["policies"]["25"]["aligned"]
            errors = policies["action_gain"]["by_label"]
            before = {key: row["c0_errors"] if baseline == "c0" else policies["low"]["by_label"][key]["final_errors"]
                      for key, row in errors.items()}
            fp_saved = sum(before[key] - errors[key]["final_errors"] for key in ("Neutral", "Counter-hate"))
            extra_fn = errors["Hate"]["final_errors"] - before["Hate"]
            n = sum(row["n"] for row in errors.values())
            ax.plot(ratios, 100 * (fp_saved - ratios * extra_fn) / n, label=label, color=color, marker=shape, lw=1.7)
        ax.axhline(0, color=REFERENCE, linestyle=(0, (3, 3)), lw=1.0)
        ax.set(title=title, xlabel="漏放一次相对误拦一次的代价比 k", xticks=ratios,
               xlim=(.8, 5.2), ylim=(-2.8, 1.9))
        axes_style(ax, "y")
    panels[0].set_ylabel("加权净收益（误拦代价单位／百条目标）")
    panels[1].legend(loc="lower left")
    return fig


def fourth_round_budget(results):
    models = source(results, "fourth_round_action_replay")["models"]
    models.update(source(results, "fourth_round_gemma_replay")["models"])
    keys = (*MODELS, "gemma4")
    labels = (*MODEL_LABELS, "Gemma 4")
    colors = (*MODEL_COLORS, "#756458")
    results_5 = [models[key]["cad"]["replay"]["budget"]["aligned"]["5"]["comparisons"] for key in keys]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.3, 4.6), layout="constrained")
    fig.suptitle("CAD 的 5% 复审预算下，首轮动作带来的收益和代价", fontsize=16, fontweight="bold")
    rows = np.arange(len(keys))
    for comparison, label, color, marker, offset in (
        ("action_gain_vs_flip", "相对仅按改判概率", "#007C83", "o", -.12),
        ("action_gain_vs_low", "相对低置信度", "#A24C2E", "s", .12),
    ):
        estimates = [entry[comparison]["per100_by_cost"]["1"] for entry in results_5]
        interval_points(left, rows + offset, [v["value"] for v in estimates],
                        [v["ci95"] for v in estimates], color, marker, label)
    left.axvline(0, color=REFERENCE, linestyle=(0, (3, 3)), lw=1.0)
    left.set(title="A  加入首轮动作后的等权净纠错", xlabel="多净纠错的条数（条／百条目标）",
             yticks=rows, yticklabels=labels, ylim=(3.55, -.55))
    axes_style(left, "x")
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2)
    ratios = (1, 2, 3, 5)
    for entry, label, color, marker in zip(results_5, labels, colors, ("o", "s", "^", "D"), strict=True):
        weighted = entry["action_gain_vs_low"]["per100_by_cost"]
        right.plot(ratios, [weighted[str(k)]["value"] for k in ratios], color=color, marker=marker, label=label)
    right.axhline(0, color=REFERENCE, linestyle=(0, (3, 3)), lw=1.0)
    right.set(title="B  相对同预算低置信度的代价敏感性", xlabel="一次漏放相对一次误拦的代价比 k",
              ylabel="加权净收益（误拦代价单位／百条目标）", xticks=ratios)
    axes_style(right, "y")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="font file with Chinese glyphs")
    args = parser.parse_args()
    configure_font(args.font)
    results = Path(__file__).resolve().parent / "results"
    output = results / "summary_figures"
    output.mkdir(exist_ok=True)
    figures = [
        ("d2_01_data_coverage", data_coverage),
        ("d2_02_flip_and_direction_auc", flip_and_direction),
        ("d2_03_full_parent_effect", full_parent_effect),
        ("d2_04_matched_parent_comparison", matched_parents),
        ("d2_05_cad_transfer_auc", transfer),
        ("d2_06_budget_selection", budget),
        ("d2_07_error_tradeoff", error_tradeoff),
        ("d2_08_cost_sensitivity", cost_sensitivity),
    ]
    if all((results / f"{name}.json").is_file()
           for name in ("fourth_round_action_replay", "fourth_round_gemma_replay")):
        figures.append(("d2_09_tight_budget_replication", fourth_round_budget))
    if all((results / f"{name}.json").is_file()
           for name in ("fourth_round_gemma_run", "fourth_round_ministral_parent")):
        figures.append(("d2_10_four_round_coverage", lambda path: data_coverage(path, include_fourth=True)))
    for name, draw in figures:
        figure = draw(results)
        figure.savefig(output / f"{name}.png", dpi=190)
        plt.close(figure)


if __name__ == "__main__":
    main()
