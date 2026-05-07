"""
Academic Plotting Script for StreamKGC.
=========================================
从 evaluation/benchmark_results.json 读取真实实验数据，
生成 Publication-Ready 的 PDF 图表（Pareto Frontier + Ablation + Robustness）。

用法:
    python scripts/plot_results.py                 # 使用真实数据
    python scripts/plot_results.py --use_mock      # 用 mock 数据调试布局
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

plt.rcParams.update({
    "font.family":    "serif",
    "font.serif":     ["Times New Roman", "DejaVu Serif"],
    "font.size":      12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize":10,
    "xtick.labelsize":11,
    "ytick.labelsize":11,
})

STYLE = {
    "Vanilla LLM (Zero-shot)":    {"color":"#888888","marker":"o","ms":100},
    "LLM + Self-Refine":          {"color":"#E69F00","marker":"s","ms":120},
    "Multi-Agent Voting":         {"color":"#56B4E9","marker":"D","ms":120},
    "Single-Agent RAG":           {"color":"#CC79A7","marker":"^","ms":120},
    "Closed-World TKGC":          {"color":"#009E73","marker":"P","ms":120},
    "StreamKGC w/o Math Gateway": {"color":"#F0E442","marker":"X","ms":130,"edge":"#333"},
    "StreamKGC w/o Quarantine":   {"color":"#0072B2","marker":"X","ms":130,"edge":"#333"},
    "StreamKGC (Ours)":           {"color":"#D55E00","marker":"*","ms":300,"edge":"black"},
}
DEFAULT_STYLE = {"color":"#999999","marker":"o","ms":100}


def load_real_results():
    p = PROJECT_ROOT / "evaluation" / "benchmark_results.json"
    if not p.exists():
        raise FileNotFoundError(
            f"benchmark_results.json not found at {p}\n"
            "Run: python scripts/run_full_benchmark.py"
        )
    d = json.load(open(p, encoding="utf-8"))
    return d["results"], d.get("total_streamed", 0)


def get_mock_results():
    return [
        {"name":"Vanilla LLM (Zero-shot)",   "f1":0.65,"cost_rate_pct":100.0,"api_calls":500, "precision":0.60,"recall":0.71},
        {"name":"LLM + Self-Refine",         "f1":0.72,"cost_rate_pct":200.0,"api_calls":1000,"precision":0.68,"recall":0.77},
        {"name":"Multi-Agent Voting",         "f1":0.85,"cost_rate_pct":300.0,"api_calls":1500,"precision":0.83,"recall":0.87},
        {"name":"Single-Agent RAG",           "f1":0.78,"cost_rate_pct":100.0,"api_calls":500, "precision":0.82,"recall":0.75},
        {"name":"Closed-World TKGC",          "f1":0.45,"cost_rate_pct":  0.0,"api_calls":0,   "precision":0.55,"recall":0.38},
        {"name":"StreamKGC w/o Math Gateway","f1":0.88,"cost_rate_pct":300.0,"api_calls":1500,"precision":0.86,"recall":0.90},
        {"name":"StreamKGC w/o Quarantine",  "f1":0.83,"cost_rate_pct": 20.0,"api_calls":100, "precision":0.81,"recall":0.85},
        {"name":"StreamKGC (Ours)",           "f1":0.92,"cost_rate_pct": 20.0,"api_calls":100, "precision":0.91,"recall":0.93},
    ], 500


class ResultPlotter:
    def __init__(self, output_dir, is_mock=False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.is_mock = is_mock
        if is_mock:
            print("WARNING: Using mock data — NOT for paper submission!")

    def plot_pareto_frontier(self, results):
        fig, ax = plt.subplots(figsize=(8, 6))
        for r in results:
            s = STYLE.get(r["name"], DEFAULT_STYLE)
            is_ours = "StreamKGC (Ours)" in r["name"]
            ax.scatter(r["cost_rate_pct"], r["f1"],
                color=s["color"], marker=s["marker"], s=s["ms"],
                zorder=5 if is_ours else 3,
                edgecolors=s.get("edge","none"),
                label=r["name"], alpha=1.0 if is_ours else 0.80,
                linewidths=1.2 if is_ours else 0.5)

        ours = next((r for r in results if "StreamKGC (Ours)" in r["name"]), None)
        if ours:
            ax.annotate("Ours\n(Sweet Spot)",
                xy=(ours["cost_rate_pct"], ours["f1"]),
                xytext=(ours["cost_rate_pct"]+30, ours["f1"]-0.07),
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.8),
                fontsize=10, fontweight="bold", color="#D55E00")

        ax.set_xlabel("API Cost Rate (% of stream, lower is better)")
        ax.set_ylabel("F1-Score (higher is better)")
        ax.set_title("Cost-Accuracy Pareto Frontier" + (" [MOCK]" if self.is_mock else ""))
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", framealpha=0.9, fontsize=9)
        ax.set_xlim(left=-5)
        ax.set_ylim(0.25, 1.05)

        p = self.output_dir / "pareto_frontier.pdf"
        plt.tight_layout()
        plt.savefig(p, format="pdf", dpi=300, bbox_inches="tight")
        print(f"Saved: {p}")
        plt.close()

    def plot_ablation(self, results):
        order = ["StreamKGC (Ours)", "StreamKGC w/o Quarantine", "StreamKGC w/o Math Gateway"]
        data  = {r["name"]: r for r in results}
        labels, f1s, precs, recs = [], [], [], []
        for n in order:
            if n in data:
                labels.append(n.replace("StreamKGC ", "").replace("(Ours)","Full System"))
                f1s.append(data[n]["f1"]); precs.append(data[n]["precision"]); recs.append(data[n]["recall"])
        if not labels:
            print("No ablation data; skipping ablation plot.")
            return

        x, width = np.arange(len(labels)), 0.26
        fig, ax = plt.subplots(figsize=(9, 5))
        for i,(vals,label,color) in enumerate([(precs,"Precision","#56B4E9"),(f1s,"F1-Score","#D55E00"),(recs,"Recall","#009E73")]):
            bars = ax.bar(x + (i-1)*width, vals, width, label=label, color=color, alpha=0.85)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x()+bar.get_width()/2, h+0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_ylabel("Score"); ax.set_ylim(0, 1.12)
        ax.set_title("Ablation Study" + (" [MOCK]" if self.is_mock else ""))
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
        ax.legend(); ax.grid(axis="y", linestyle=":", alpha=0.5)
        p = self.output_dir / "ablation_study.pdf"
        plt.tight_layout(); plt.savefig(p, format="pdf", dpi=300, bbox_inches="tight")
        print(f"Saved: {p}"); plt.close()

    def plot_temporal_robustness(self):
        nr_path = PROJECT_ROOT / "evaluation" / "noise_robustness_results.json"
        if nr_path.exists():
            nr = json.load(open(nr_path, encoding="utf-8"))
            xs = [r["noise_pct"] for r in nr["results"]]
            streamkgc = [r["streamkgc_f1"] for r in nr["results"]]
            vanilla   = [r["vanilla_f1"]   for r in nr["results"]]
            xlabel = "Adversarial Noise Level (%)"
        else:
            xs = list(range(1, 11))
            vanilla   = [0.75,0.72,0.68,0.65,0.60,0.55,0.52,0.48,0.45,0.42]
            streamkgc = [0.90,0.91,0.89,0.92,0.90,0.91,0.93,0.90,0.92,0.91]
            xlabel = "Streaming Time Steps [MOCK]"

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(xs, vanilla,   marker="o", color="#888888", label="Vanilla LLM")
        ax.plot(xs, streamkgc, marker="*", color="#D55E00", lw=2.5, ms=10, label="StreamKGC (Ours)")
        ax.fill_between(xs, vanilla, streamkgc, color="#D55E00", alpha=0.10)
        ax.set_xlabel(xlabel); ax.set_ylabel("F1 Score")
        ax.set_title("Streaming Robustness Analysis" + (" [MOCK]" if self.is_mock else ""))
        ax.grid(linestyle="--", alpha=0.5); ax.legend(loc="lower left"); ax.set_ylim(0.2, 1.05)
        p = self.output_dir / "temporal_robustness.pdf"
        plt.tight_layout(); plt.savefig(p, format="pdf", dpi=300, bbox_inches="tight")
        print(f"Saved: {p}"); plt.close()

    def run_all(self, results):
        self.plot_pareto_frontier(results)
        self.plot_ablation(results)
        self.plot_temporal_robustness()
        print("\nAll figures generated in:", self.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_mock", action="store_true")
    args = parser.parse_args()

    if args.use_mock:
        results, _ = get_mock_results()
        is_mock = True
    else:
        try:
            results, total = load_real_results()
            is_mock = False
            print(f"Loaded {len(results)} systems (total_streamed={total})")
        except FileNotFoundError as e:
            print(e); sys.exit(1)

    ResultPlotter(output_dir="evaluation/figures", is_mock=is_mock).run_all(results)