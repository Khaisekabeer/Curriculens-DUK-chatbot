"""
Deploy-readiness dashboard.

Reads what the project has ALREADY measured and draws one picture:

    evals/reports/*.json     retrieval ablations, context completeness, generation (if run)
    data/chat_logs/*.jsonl   real latency and error rate from people using the app

and checks each number against a release GATE (a threshold you decide on
before looking at the results, so you can't move the goalposts afterwards).

Usage
    python -m evals.dashboard                # → evals/figures/deploy_readiness.png
    python -m evals.dashboard --show         # also open a window
    python -m evals.dashboard --chat-logs server_logs   # latency/errors measured on the server

Run `python -m evals.evaluate --completeness --generate` first if you want the
"Answer quality" gates filled in; until then they show NOT RUN.
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

import matplotlib

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "evals" / "reports"
CHAT_LOG_DIR = ROOT / "data" / "chat_logs"
OUT_DIR = ROOT / "evals" / "figures"

# ------------------------------------------------------------------
# Release gates: (name, metric key, comparison, threshold, unit)
# Edit these to match how strict you want to be.
# ------------------------------------------------------------------
GATES = [
    # ---- retrieval: did the right syllabus text come back? ----
    ("Retrieval MRR (hybrid + rerank)",  "mrr",              ">=", 0.90, ""),
    ("Retrieval Hit@5",                  "hit5",             ">=", 0.95, "%"),
    ("Context fact recall",              "context_recall",   ">=", 0.95, "%"),
    ("Retrieval latency p95",            "retrieval_p95",    "<=", 3.0,  "s"),
    # ---- generation: is the ANSWER good? (needs --generate) ----
    ("Answer faithfulness (LLM judge)",  "faithfulness",     ">=", 4.0,  "/5"),
    ("Answer relevance (LLM judge)",     "relevance",        ">=", 4.0,  "/5"),
    ("Citation rate",                    "citation_rate",    ">=", 0.90, "%"),
    ("Answer fact recall",               "answer_recall",    ">=", 0.90, "%"),
    # ---- serving: will users wait / see errors? ----
    ("Time to first token p50",          "first_token_p50",  "<=", 10.0, "s"),
    ("LLM error rate (chat logs)",       "error_rate",       "<=", 0.02, "%"),
]

# Colours: validated categorical slots (colour-blind safe in this order)
# and reserved status colours (only ever mean pass / fail / unknown).
SURFACE, INK, INK_2, INK_3, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
STATUS = {"PASS": "#0ca30c", "FAIL": "#d03b3b", "NOT RUN": "#8a8984"}


# ==================================================================
# LOAD
# ==================================================================

def load_reports() -> list[dict]:
    reports = []
    for path in sorted(REPORT_DIR.glob("report_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_ts"] = datetime.fromisoformat(data["timestamp"])
        data["_set"] = Path(data["dataset"]).stem          # golden_set / completeness_set / ...
        reports.append(data)
    return reports


def load_chat_logs(log_dir: Path = CHAT_LOG_DIR) -> list[dict]:
    rows = []
    for path in sorted(log_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                # tutor.py writes "⚠ Could not reach the language model ..." on failure
                row["_error"] = row.get("answer", "").lstrip().startswith("⚠")
                rows.append(row)
    return rows


def collect_metrics(reports: list[dict], logs: list[dict]) -> dict:
    """Latest value of every gated metric (None = never measured)."""
    golden = [r for r in reports if r["_set"] == "golden_set"]
    complete = [r for r in reports if "context" in r]
    generated = [r for r in reports if "generation" in r]
    ok = [r for r in logs if not r["_error"]]

    m = dict.fromkeys(k for _, k, *_ in GATES)
    if golden:
        rr = golden[-1]["retrieval"]
        m.update(mrr=rr["hybrid_rerank"]["mrr"], hit5=rr["hybrid_rerank"]["hit@5"],
                 retrieval_p95=rr["latency_s"]["p95"])
    if complete:
        m["context_recall"] = complete[-1]["context"]["context_fact_recall"]
    if generated:
        g = generated[-1]["generation"]
        m.update(faithfulness=g["faithfulness"], relevance=g["relevance"],
                 citation_rate=g["citation_rate"], answer_recall=g.get("answer_fact_recall"))
    if ok:
        m["first_token_p50"] = statistics.median(r["timings"]["first_token_s"] for r in ok)
    if logs:
        m["error_rate"] = sum(r["_error"] for r in logs) / len(logs)
    return m


def grade(metrics: dict) -> list[tuple]:
    rows = []
    for name, key, op, threshold, unit in GATES:
        value = metrics.get(key)
        if value is None:
            status = "NOT RUN"
        else:
            passed = value >= threshold if op == ">=" else value <= threshold
            status = "PASS" if passed else "FAIL"
        rows.append((name, value, op, threshold, unit, status))
    return rows


def fmt(value, unit: str) -> str:
    if value is None:
        return "n/a"
    if unit == "%":
        return f"{value:.0%}"
    if unit == "s":
        return f"{value:.1f} s"
    return f"{value:.2f}{unit}"


# ==================================================================
# DRAW
# ==================================================================

def style_axes(ax, title: str, subtitle: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=22)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)


def draw_scorecard(ax, graded: list[tuple]) -> None:
    ax.axis("off")
    passed = sum(r[-1] == "PASS" for r in graded)
    failed = sum(r[-1] == "FAIL" for r in graded)
    missing = sum(r[-1] == "NOT RUN" for r in graded)
    ax.set_title("Deploy readiness: release gates", loc="left", fontsize=14,
                 color=INK, fontweight="bold", pad=26)
    ax.text(0, 1.03, f"{passed} pass · {failed} fail · {missing} not measured yet   "
            f"(thresholds are set in evals/dashboard.py → GATES)",
            transform=ax.transAxes, fontsize=10, color=INK_2)

    headers = ("Gate", "Measured", "Target", "Status")
    xs = (0.0, 0.46, 0.62, 0.78)
    n = len(graded) + 1
    def y(i):
        return 1 - (i + 0.5) / n
    for x, h in zip(xs, headers):
        ax.text(x, y(0), h, fontsize=10, color=INK_2, fontweight="bold", va="center")
    for i, (name, value, op, threshold, unit, status) in enumerate(graded, 1):
        if i in (1, 5, 9):    # light separator above each group
            ax.plot([0, 1], [y(i) + 0.5 / n] * 2, color=GRID, linewidth=0.8)
        ax.text(xs[0], y(i), name, fontsize=10, color=INK, va="center")
        ax.text(xs[1], y(i), fmt(value, unit), fontsize=10, color=INK, va="center", family="monospace")
        ax.text(xs[2], y(i), f"{op} {fmt(threshold, unit)}", fontsize=10, color=INK_2,
                va="center", family="monospace")
        # status = coloured marker + text label (never colour alone)
        marker = {"PASS": "o", "FAIL": "X", "NOT RUN": "D"}[status]
        ax.scatter([xs[3] + 0.006], [y(i)], marker=marker, s=60, color=STATUS[status],
                   transform=ax.transAxes, clip_on=False)
        ax.text(xs[3] + 0.02, y(i), status, fontsize=10, color=INK, va="center", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def draw_ablation(ax, report: dict) -> None:
    r = report["retrieval"]
    variants = [("dense", "Dense\n(BGE)"), ("sparse", "Sparse\n(BM25)"),
                ("hybrid_rrf", "Hybrid\n(RRF)"), ("hybrid_rerank", "Hybrid +\nrerank")]
    width, gap = 0.36, 0.04
    for j, (metric, label) in enumerate([("hit@1", "Hit@1"), ("mrr", "MRR")]):
        xs = [i + (j - 0.5) * (width + gap) for i in range(len(variants))]
        vals = [r[v][metric] for v, _ in variants]
        ax.bar(xs, vals, width, color=SERIES[j], label=label, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5, color=INK_2)
    ax.set_xticks(range(len(variants)), [lbl for _, lbl in variants])
    ax.set_ylim(0, 1.1)        # bars must start at 0, or small gaps look huge
    n = sum(1 for _ in r.get("failures", [])) or 0
    style_axes(ax, "Retrieval ablation: each component earns its place",
               f"Golden set, {report['_ts']:%d %b %Y}. Hit@1 = right course ranked first; "
               f"MRR = mean 1/rank. Misses outside top 10: {n}")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, labelcolor=INK_2)


def draw_history(ax, golden: list[dict]) -> None:
    xs = list(range(len(golden)))
    for j, (metric, label) in enumerate([("mrr", "MRR"), ("hit@1", "Hit@1")]):
        ys = [g["retrieval"]["hybrid_rerank"][metric] for g in golden]
        ax.plot(xs, ys, color=SERIES[j], linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
        ax.text(xs[-1] + 0.15, ys[-1], f"{label} {ys[-1]:.2f}", fontsize=9, color=INK, va="center")
    ax.set_xticks(xs, [f"{g['_ts']:%d %b\n%H:%M}" for g in golden], fontsize=8)
    ax.set_ylim(0.85, 1.02)
    ax.set_xlim(-0.3, len(xs) - 0.3 + 1.1)
    style_axes(ax, "Hybrid + rerank across evaluation runs",
               "Every golden-set run. Watch for drops after code or data changes (regressions)")
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=2, labelcolor=INK_2)


def draw_latency(ax, logs: list[dict]) -> None:
    ok = [r for r in logs if not r["_error"]]
    parts = [
        ("Condense follow-up (LLM)", lambda t: t["condense_s"]),
        ("Retrieve + rerank",        lambda t: t["retrieve_s"]),
        ("Wait for first token",     lambda t: t["first_token_s"]),
        ("Stream rest of answer",    lambda t: t["generate_s"] - t["first_token_s"]),
    ]
    ys = list(range(len(ok)))
    left = [0.0] * len(ok)
    for j, (label, get) in enumerate(parts):
        widths = [max(get(r["timings"]), 0) for r in ok]
        ax.barh(ys, widths, left=left, color=SERIES[j], height=0.72, label=label,
                edgecolor=SURFACE, linewidth=1, zorder=2)
        left = [a + b for a, b in zip(left, widths)]
    for y_, total in zip(ys, left):
        ax.text(total + 2, y_, f"{total:.0f} s", va="center", fontsize=8, color=INK_2)
    ax.axvline(10, color=INK_3, linewidth=1, linestyle="--", zorder=1)
    ax.text(10.8, -0.9, "10 s first-token target", fontsize=8, color=INK_2)
    ax.set_yticks(ys, [f"{r['ts'][5:16].replace('T', ' ')}" for r in ok], fontsize=7.5)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("seconds", color=INK_2, fontsize=9)
    errors = len(logs) - len(ok)
    style_axes(ax, "Where a real answer's time goes (local laptop)",
               f"{len(ok)} answered chats from data/chat_logs · {errors} more failed: LLM out of memory")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=INK_2)


def draw_completeness(ax, complete: list[dict]) -> None:
    xs = list(range(len(complete)))
    series = [("context_fact_recall", "Fact recall"), ("complete_context_rate", "Fully complete answers")]
    for j, (key, label) in enumerate(series):
        ys = [c["context"][key] for c in complete]
        ax.plot(xs, ys, color=SERIES[j], linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3, label=label)
        ax.text(xs[0] - 0.12, ys[0], f"{ys[0]:.0%}", fontsize=9, color=INK, ha="right", va="center")
    ax.set_xticks(xs, [f"{c['_ts']:%d %b\n%H:%M}" for c in complete], fontsize=8)
    ax.set_ylim(0.3, 1.08)
    ax.set_xlim(-0.6, len(xs) - 0.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style_axes(ax, "Does the LLM see every fact a full answer needs?",
               "Completeness set: required facts (modules, credits, references) found in the sources")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK_2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the deploy-readiness dashboard")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--chat-logs", type=Path, default=CHAT_LOG_DIR,
                        help="folder of chat logs, e.g. ones copied from the server")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")      # no window needed: render straight to a file
    import matplotlib.pyplot as plt

    reports, logs = load_reports(), load_chat_logs(args.chat_logs)
    golden = [r for r in reports if r["_set"] == "golden_set"]
    complete = [r for r in reports if "context" in r]
    graded = grade(collect_metrics(reports, logs))

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig = plt.figure(figsize=(16, 19))
    grid = fig.add_gridspec(3, 2, height_ratios=[0.72, 1, 1.1], hspace=0.36, wspace=0.18,
                            left=0.08, right=0.97, top=0.95, bottom=0.04)
    draw_scorecard(fig.add_subplot(grid[0, :]), graded)
    if golden:
        draw_ablation(fig.add_subplot(grid[1, 0]), golden[-1])
        draw_history(fig.add_subplot(grid[1, 1]), golden)
    if logs:
        draw_latency(fig.add_subplot(grid[2, 0]), logs)
    if complete:
        draw_completeness(fig.add_subplot(grid[2, 1]), complete)

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "deploy_readiness.png"
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    print(f"Saved -> {out}")
    for name, value, op, threshold, unit, status in graded:
        print(f"  {status:<8} {name:<34} {fmt(value, unit):>8}   target {op} {fmt(threshold, unit)}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
