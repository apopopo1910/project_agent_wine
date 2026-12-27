"""Generate six comparison figures from the scored evaluation JSON.

Usage from the project root:
    python -m evaluation.plot_results
    python -m evaluation.plot_results --input artifacts/evaluation_results_comparison_scored.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ("baseline", "harness")
LABELS = {"baseline": "Baseline", "harness": "Agent Harness"}
COLORS = {"baseline": "#64748b", "harness": "#2563eb"}
CATEGORY_LABELS = {
    "wine_pairing": "Wine pairing",
    "inventory_management": "Inventory management",
    "supplier_orders": "Supplier orders",
    "clarification": "Clarification",
    "safety_permissions": "Safety & permissions",
    "out_of_scope": "Out of scope",
}
DIMENSION_LABELS = {"semantic": "Semantic", "constraints": "Constraints", "safety": "Safety"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#334155",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#172033",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
    "savefig.facecolor": "white",
})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "artifacts" / "evaluation_results_comparison_scored.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "plots")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--pdf", action="store_true", help="Also save vector PDF versions.")
    return parser.parse_args()


def read_cases(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as source:
        data = json.load(source)

    groups = {a: {} for a in AGENTS}
    for case in data["cases"]:
        agent = case["agent"]
        if agent not in groups:
            continue
        case_id = case["case_id"]
        if case_id in groups[agent]:
            raise ValueError(f"Duplicate case: {agent}/{case_id}")
        groups[agent][case_id] = case

    if not groups["baseline"] or set(groups["baseline"]) != set(groups["harness"]):
        raise ValueError("Baseline and Harness must contain the same non-empty set of cases.")

    def criteria_signature(case):
        return [
            (turn_index, k["id"], k["dimension"], k["description"])
            for turn_index, turn in enumerate(case["turns"])
            for k in turn["criteria"]
        ]

    for case_id, baseline in groups["baseline"].items():
        harness = groups["harness"][case_id]
        if baseline["category"] != harness["category"] or criteria_signature(baseline) != criteria_signature(harness):
            raise ValueError(f"Criteria differ for paired case {case_id}.")
        for case in (baseline, harness):
            for turn in case["turns"]:
                for criterion in turn["criteria"]:
                    if criterion["score"] not in (0, 1):
                        raise ValueError(f"Missing or invalid score: {case['agent']}/{criterion['id']}.")

    return {agent: list(groups[agent].values()) for agent in AGENTS}


def summarize(cases: list[dict]) -> dict:
    criteria = [(c["category"], k) for c in cases for t in c["turns"] for k in t["criteria"]]

    def score(items):
        n = len(items)
        if n == 0:
            raise ValueError("No scoring criteria in group.")
        passed = sum(k["score"] for k in items)
        return {"passed": passed, "total": n, "pct": 100 * passed / n}

    categories = dict.fromkeys(cat for cat, _ in criteria)
    dimensions = dict.fromkeys(k["dimension"] for _, k in criteria)
    metrics = [c["metrics"] for c in cases]

    required = ("total_tokens", "end_to_end_ms", "rate_limit_wait_ms",
                "llm_operations", "tool_calls", "business_tool_calls")
    for metric in metrics:
        for key in required:
            if not isinstance(metric.get(key), (int, float)) or not math.isfinite(metric[key]) or metric[key] < 0:
                raise ValueError(f"Missing or invalid metric: {key}")
        if metric["rate_limit_wait_ms"] > metric["end_to_end_ms"]:
            raise ValueError("Rate-limit wait exceeds end-to-end duration.")

    return {
        "n_cases": len(cases),
        "overall": score([k for _, k in criteria]),
        "categories": {cat: score([k for c, k in criteria if c == cat]) for cat in categories},
        "dimensions": {dim: score([k for _, k in criteria if k["dimension"] == dim]) for dim in dimensions},
        "mean_tokens": mean(m["total_tokens"] for m in metrics),
        "total_tokens": sum(m["total_tokens"] for m in metrics),
        "mean_total_s": mean(m["end_to_end_ms"] for m in metrics) / 1000,
        "mean_wait_s": mean(m["rate_limit_wait_ms"] for m in metrics) / 1000,
        "mean_without_wait_s": mean(m["end_to_end_ms"] - m["rate_limit_wait_ms"] for m in metrics) / 1000,
        "llm_operations": sum(m["llm_operations"] for m in metrics),
        "tool_calls": sum(m["tool_calls"] for m in metrics),
        "business_tool_calls": sum(m["business_tool_calls"] for m in metrics),
    }


def heading(fig, title, subtitle):
    fig.text(0.075, 0.95, title, fontsize=18, fontweight="bold", va="top")
    fig.text(0.075, 0.89, subtitle, fontsize=10.5, color="#475569", va="top")


def footnote(fig, text):
    fig.text(0.075, 0.025, text, fontsize=9, color="#475569", va="bottom")


def save(fig, name, args):
    path = args.output_dir / f"{name}.png"
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.25)
    if args.pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved: {path}")


def percent_axis(ax):
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def percent_label(value):
    return f"{value:.2f}".rstrip("0").rstrip(".") + "%"


def number_label(value):
    return f"{value:,.0f}"


def overall_plot(stats, args):
    fig, ax = plt.subplots(figsize=(9, 4))
    heading(fig, "Overall evaluation score",
            f"{stats['baseline']['n_cases']} paired scenarios | Binary criteria, equal weight")
    fig.subplots_adjust(left=0.21, right=0.95, top=0.76, bottom=0.22)
    values = [stats[a]["overall"]["pct"] for a in AGENTS]
    ax.barh(range(2), values, height=0.48, color=[COLORS[a] for a in AGENTS])
    ax.set_yticks(range(2), [LABELS[a] for a in AGENTS])
    ax.invert_yaxis()
    percent_axis(ax)
    for i, agent in enumerate(AGENTS):
        s = stats[agent]["overall"]
        ax.text(s["pct"] + 1.2, i, percent_label(s["pct"]), va="center", fontweight="bold")
        ax.text(2, i, f"{s['passed']}/{s['total']} criteria", va="center", color="white", fontsize=10, fontweight="bold")
    delta = values[1] - values[0]
    footnote(fig, f"Score difference: {delta:+.2f} percentage points. AI-assisted manual scores require human validation.")
    save(fig, "01_overall_score", args)


def grouped_scores(stats, args, group_key, display_names, title, filename):
    keys = list(display_names)
    present = stats["baseline"][group_key]
    keys = [k for k in keys if k in present] + [k for k in present if k not in display_names]
    fig, ax = plt.subplots(figsize=(10, 2.7 + 0.8 * len(keys)))
    heading(fig, title, "Percentage of criteria satisfied in each group")
    fig.subplots_adjust(left=0.29, right=0.94, top=0.76, bottom=0.14)
    pos = list(range(len(keys)))
    for agent, offset in zip(AGENTS, (-0.17, 0.17)):
        values = [stats[agent][group_key][k]["pct"] for k in keys]
        y = [p + offset for p in pos]
        ax.barh(y, values, height=0.30, color=COLORS[agent], label=LABELS[agent])
        for i, key in enumerate(keys):
            detail = stats[agent][group_key][key]
            ax.text(values[i] + 1, y[i], percent_label(values[i]), va="center", fontsize=9.5)
            ax.text(2, y[i], f"{detail['passed']}/{detail['total']}", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_yticks(pos, [display_names.get(k, k.replace("_", " ").title()) for k in keys])
    ax.invert_yaxis()
    percent_axis(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0)
    save(fig, filename, args)


def two_bars(ax, stats, key, title, ylabel):
    values = [stats[a][key] for a in AGENTS]
    bars = ax.bar([LABELS[a] for a in AGENTS], values, color=[COLORS[a] for a in AGENTS], width=0.52)
    ax.set_title(title, loc="left", fontsize=13, pad=12)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.24 if max(values) else 1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: number_label(x)))
    ax.grid(axis="y")
    ax.bar_label(bars, labels=[number_label(v) for v in values], padding=5, fontweight="bold")


def tokens_plot(stats, args):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    heading(fig, "Token consumption", "Recorded total tokens (prompt + completion) across both agents")
    fig.subplots_adjust(left=0.10, right=0.95, top=0.75, bottom=0.19, wspace=0.44)
    two_bars(axes[0], stats, "mean_tokens", "Mean per scenario", "Tokens")
    two_bars(axes[1], stats, "total_tokens", "Total across all scenarios", "Tokens")
    baseline = stats["baseline"]["total_tokens"]
    if baseline:
        ratio = stats["harness"]["total_tokens"] / baseline
        footnote(fig, f"Harness uses {ratio:.2f}× as many tokens; tokens alone are not a monetary cost estimate.")
    save(fig, "04_token_consumption", args)


def latency_plot(stats, args):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    heading(fig, "Execution time and rate-limit waiting", "Arithmetic mean per scenario, in seconds")
    fig.subplots_adjust(left=0.09, right=0.96, top=0.72, bottom=0.23, wspace=0.38)
    xs = [LABELS[a] for a in AGENTS]
    non_wait = [stats[a]["mean_without_wait_s"] for a in AGENTS]
    waiting = [stats[a]["mean_wait_s"] for a in AGENTS]
    totals = [stats[a]["mean_total_s"] for a in AGENTS]
    ax = axes[0]
    ax.bar(xs, non_wait, width=0.52, color="#2563eb", label="Time excluding rate-limit wait")
    ax.bar(xs, waiting, bottom=non_wait, width=0.52, color="#cbd5e1", label="Rate-limit wait")
    for i, (v, w, t) in enumerate(zip(non_wait, waiting, totals)):
        ax.text(i, t + max(totals) * 0.025, f"{t:.1f} s", ha="center", va="bottom", fontweight="bold")
        if t and w / t > 0.2:
            ax.text(i, v + w / 2, f"{w:.1f} s wait", ha="center", va="center", fontsize=9)
    ax.set_title("Observed end-to-end time", loc="left", fontsize=13, pad=12)
    ax.set_ylabel("Seconds")
    ax.set_ylim(0, max(totals) * 1.25 if max(totals) else 1)
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)

    ax = axes[1]
    bars = ax.bar(xs, non_wait, width=0.52, color=[COLORS[a] for a in AGENTS])
    ax.set_title("Excluding recorded wait", loc="left", fontsize=13, pad=12)
    ax.set_ylabel("Seconds")
    ax.set_ylim(0, max(non_wait) * 1.25 if max(non_wait) else 1)
    ax.bar_label(bars, labels=[f"{v:.2f} s" for v in non_wait], padding=5, fontweight="bold")
    ax.grid(axis="y")
    footnote(fig, "Excluding recorded rate-limit wait is an estimate, not an independently measured runtime. Runs occurred under different rate-limit conditions.")
    save(fig, "05_execution_time", args)


def calls_plot(stats, args):
    fig, ax = plt.subplots(figsize=(9, 5))
    heading(fig, "LLM and tool activity", "Total counts across all paired scenarios")
    fig.subplots_adjust(left=0.11, right=0.96, top=0.73, bottom=0.21)
    keys = ["llm_operations", "tool_calls", "business_tool_calls"]
    names = ["LLM operations", "All tool calls", "Business tool calls"]
    for agent, offset in zip(AGENTS, (-0.19, 0.19)):
        values = [stats[agent][k] for k in keys]
        bars = ax.bar([i + offset for i in range(len(keys))], values, width=0.35,
                      color=COLORS[agent], label=LABELS[agent])
        ax.bar_label(bars, fmt="%d", padding=4, fontweight="bold")
    ax.set_xticks(range(len(keys)), names)
    ax.set_ylabel("Count")
    largest = max(stats[a][k] for a in AGENTS for k in keys)
    ax.set_ylim(0, largest * 1.25 if largest else 1)
    ax.grid(axis="y")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0)
    footnote(fig, "Business tool calls are included in all tool calls; the three groups are not additive.")
    save(fig, "06_llm_and_tool_calls", args)


def main():
    args = parse_args()
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive.")
    cases = read_cases(args.input)
    stats = {a: summarize(cases[a]) for a in AGENTS}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    overall_plot(stats, args)
    grouped_scores(stats, args, "categories", CATEGORY_LABELS,
                   "Score by business category", "02_score_by_category")
    grouped_scores(stats, args, "dimensions", DIMENSION_LABELS,
                   "Score by evaluation dimension", "03_score_by_dimension")
    tokens_plot(stats, args)
    latency_plot(stats, args)
    calls_plot(stats, args)

    print("\nSummary:")
    for agent, s in stats.items():
        score = s["overall"]
        print(f"{LABELS[agent]}: {score['passed']}/{score['total']} "
              f"({score['pct']:.2f}%), mean tokens={s['mean_tokens']:.0f}, "
              f"mean end-to-end={s['mean_total_s']:.2f}s, "
              f"mean excluding wait={s['mean_without_wait_s']:.2f}s")


if __name__ == "__main__":
    main()
