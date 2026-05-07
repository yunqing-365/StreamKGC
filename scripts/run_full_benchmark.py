"""
run_full_benchmark.py — StreamKGC Master Benchmark Runner
==========================================================
顶会级一键评测脚本。按顺序运行：

    StreamKGC (3 seeds) → All 5 Baselines → Ablation variants
    → 自动收集真实 API 调用量 → 生成 Publication-Ready 对比表

用法:
    python scripts/run_full_benchmark.py
    python scripts/run_full_benchmark.py --stream data/streaming/adversarial_stream.jsonl
    python scripts/run_full_benchmark.py --skip_baselines  (仅跑 StreamKGC)
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Set, Any

# ── 项目根目录挂载 ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env.streaming_env import StreamingEnvironment
from src.baselines.vanilla_llm import VanillaLLMBaseline
from src.baselines.self_refine_llm import SelfRefineBaseline
from src.baselines.multi_agent_voting import MultiAgentVotingBaseline
from src.baselines.single_agent_rag import SingleAgentRAGBaseline
from src.baselines.closed_world_tkgc import ClosedWorldTKGCSimulator
from src.evaluation.ablation_study import NoGatewayEnvironment, NoQuarantineEnvironment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("benchmark_run.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════

def load_ground_truth(stream_path: Path) -> Set[str]:
    """从流式数据文件提取 ground_truth=true 的签名集合"""
    gt = set()
    with open(stream_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            fact = json.loads(line)
            if fact.get("ground_truth", True):
                gt.add(f"{fact['subject']}|{fact['relation']}|{fact['object']}")
    return gt


def load_output_signatures(output_path: Path) -> Set[str]:
    """从系统输出文件提取三元组签名集合"""
    sigs = set()
    if not output_path.exists():
        return sigs
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            fact = json.loads(line)
            sigs.add(f"{fact['subject']}|{fact['relation']}|{fact['object']}")
    return sigs


def compute_metrics(name: str, output_path: Path, gt_set: Set[str],
                    total_streamed: int, api_calls: int) -> Dict[str, Any]:
    """计算 Precision / Recall / F1 / API Cost Rate"""
    sys_set = load_output_signatures(output_path)
    tp = len(gt_set & sys_set)
    fp = len(sys_set - gt_set)
    fn = len(gt_set - sys_set)
    prec  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec   = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1    = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    cost  = api_calls / total_streamed * 100 if total_streamed > 0 else 0.0
    return {
        "name": name, "precision": prec, "recall": rec, "f1": f1,
        "api_calls": api_calls, "total_streamed": total_streamed,
        "cost_rate_pct": cost,
    }


def count_stream_lines(path: Path) -> int:
    return sum(1 for l in open(path, encoding="utf-8") if l.strip())


# ═══════════════════════════════════════════════════════════════════════════
# 系统运行函数
# ═══════════════════════════════════════════════════════════════════════════

def run_streamkgc(stream_path: Path, base_path: Path, output_path: Path,
                  seed: int = 42) -> int:
    """运行 StreamKGC 主系统，返回真实 API 调用次数"""
    logger.info(f"\n{'='*55}\n▶ StreamKGC (seed={seed})\n{'='*55}")
    env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.4,
                               seed=seed,
                               ontology_path="data/ontology_rules.json")
    env.load_base_graph(base_path)
    env.run_stream(stream_path, output_path)
    real_api_calls = env.stats["routed_to_debate"]
    logger.info(f"✅ StreamKGC done. Real API calls: {real_api_calls}")
    return real_api_calls


def run_ablation(variant_class, name: str, stream_path: Path,
                 base_path: Path, output_path: Path) -> int:
    """运行消融变体，返回真实 API 调用次数"""
    logger.info(f"\n--- Ablation: {name} ---")
    env = variant_class(tau_accept=0.8, tau_reject=0.4, seed=42,
                        ontology_path="data/ontology_rules.json")
    env.load_base_graph(base_path)
    env.run_stream(stream_path, output_path)
    return env.stats["routed_to_debate"]


def run_vanilla(stream_path: Path, output_path: Path) -> int:
    logger.info(f"\n{'='*55}\n▶ Baseline: Vanilla LLM\n{'='*55}")
    b = VanillaLLMBaseline()
    b.run_stream(stream_path, output_path)
    return b.api_calls


def run_self_refine(stream_path: Path, output_path: Path) -> int:
    logger.info(f"\n{'='*55}\n▶ Baseline: Self-Refine\n{'='*55}")
    b = SelfRefineBaseline()
    b.run_stream(stream_path, output_path)
    return b.api_calls


def run_voting(stream_path: Path, output_path: Path) -> int:
    logger.info(f"\n{'='*55}\n▶ Baseline: Multi-Agent Voting\n{'='*55}")
    b = MultiAgentVotingBaseline()
    b.run_stream(stream_path, output_path)
    return b.api_calls


def run_single_rag(stream_path: Path, output_path: Path) -> int:
    logger.info(f"\n{'='*55}\n▶ Baseline: Single-Agent RAG\n{'='*55}")
    b = SingleAgentRAGBaseline()
    b.run_stream(stream_path, output_path)
    return b.api_calls


def run_closed_world(stream_path: Path, base_path: Path, output_path: Path) -> int:
    logger.info(f"\n{'='*55}\n▶ Baseline: Closed-World TKGC\n{'='*55}")
    b = ClosedWorldTKGCSimulator()
    b.train_on_base_graph(base_path)
    b.run_stream(stream_path, output_path)
    return 0  # 符号方法，无 LLM API 调用


# ═══════════════════════════════════════════════════════════════════════════
# 打印论文级对比表
# ═══════════════════════════════════════════════════════════════════════════

def print_paper_table(results: list, total_streamed: int):
    """输出 Markdown 对比表 + CSV，可直接粘贴进论文"""
    header = f"{'System':<30} | {'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'API Calls':>10} | {'Cost Rate':>10}"
    sep    = "-" * len(header)
    
    logger.info("\n\n" + "═"*70)
    logger.info("📊  PAPER-READY BENCHMARK TABLE")
    logger.info("═"*70)
    logger.info(header)
    logger.info(sep)
    
    for r in results:
        logger.info(
            f"{r['name']:<30} | {r['precision']:>7.4f} | {r['recall']:>7.4f} "
            f"| {r['f1']:>7.4f} | {r['api_calls']:>10,d} | {r['cost_rate_pct']:>9.1f}%"
        )
    logger.info("═"*70)

    # 同时保存 JSON 供 plot_results.py 使用
    out_json = PROJECT_ROOT / "evaluation" / "benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"total_streamed": total_streamed, "results": results}, f, indent=2)
    logger.info(f"\n💾 Results saved to {out_json}")

    # 同时保存 Markdown 表格
    out_md = PROJECT_ROOT / "evaluation" / "benchmark_table.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("| System | Precision | Recall | F1-Score | API Calls | Cost Rate |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in results:
            f.write(
                f"| {r['name']} | {r['precision']:.4f} | {r['recall']:.4f} "
                f"| {r['f1']:.4f} | {r['api_calls']:,} | {r['cost_rate_pct']:.1f}% |\n"
            )
    logger.info(f"📄 Markdown table saved to {out_md}")


# ═══════════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="StreamKGC Full Benchmark Runner")
    parser.add_argument("--stream",    default="data/streaming/adversarial_stream.jsonl")
    parser.add_argument("--base",      default="data/processed/base_graph.jsonl")
    parser.add_argument("--skip_baselines", action="store_true",
                        help="仅运行 StreamKGC 和消融实验，跳过 5 个 Baseline（节省 API 费用）")
    parser.add_argument("--skip_rag",  action="store_true",
                        help="跳过 Single-Agent RAG（需要海外网络）")
    args = parser.parse_args()

    stream_path = PROJECT_ROOT / args.stream
    base_path   = PROJECT_ROOT / args.base
    proc_dir    = PROJECT_ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    total_streamed = count_stream_lines(stream_path)
    gt_set = load_ground_truth(stream_path)
    logger.info(f"📂 Stream: {stream_path}  |  Total facts: {total_streamed}  |  GT positives: {len(gt_set)}")

    results = []
    t_start = time.time()

    # ── 1. StreamKGC 主系统（3 seeds，取主力 seed=42）─────────────────────
    for seed in [42, 43, 44]:
        out = proc_dir / f"stream_output_seed_{seed}.jsonl"
        calls = run_streamkgc(stream_path, base_path, out, seed=seed)
        if seed == 42:
            # 主力结果用于对比表
            results.append(compute_metrics("StreamKGC (Ours)", out, gt_set, total_streamed, calls))
        # 顺便保存所有 seed 供 sensitivity analysis 使用

    # ── 2. 消融实验 ──────────────────────────────────────────────────────
    ablation_configs = [
        (NoGatewayEnvironment,   "StreamKGC w/o Math Gateway", "ablation_no_gateway.jsonl"),
        (NoQuarantineEnvironment,"StreamKGC w/o Quarantine",   "ablation_no_quarantine.jsonl"),
    ]
    for cls, name, fname in ablation_configs:
        out = proc_dir / fname
        calls = run_ablation(cls, name, stream_path, base_path, out)
        results.append(compute_metrics(name, out, gt_set, total_streamed, calls))

    # ── 3. Baseline 系统 ─────────────────────────────────────────────────
    if not args.skip_baselines:
        baseline_runners = [
            ("Vanilla LLM (Zero-shot)",  run_vanilla,   "vanilla_output_graph.jsonl",      False),
            ("LLM + Self-Refine",        run_self_refine,"self_refine_output_graph.jsonl",  False),
            ("Multi-Agent Voting",       run_voting,    "voting_output_graph.jsonl",        False),
            ("Single-Agent RAG",         run_single_rag,"single_rag_output_graph.jsonl",    True),
        ]
        for bname, bfn, fname, needs_rag in baseline_runners:
            if needs_rag and args.skip_rag:
                logger.warning(f"⏭  Skipping {bname} (--skip_rag flag set)")
                continue
            out = proc_dir / fname
            if needs_rag:
                calls = bfn(stream_path, out)
            else:
                calls = bfn(stream_path, out)
            results.append(compute_metrics(bname, out, gt_set, total_streamed, calls))

        # Closed-World TKGC (无 API 调用，不受 --skip_baselines 影响)
        out = proc_dir / "closed_world_output.jsonl"
        calls = run_closed_world(stream_path, base_path, out)
        results.append(compute_metrics("Closed-World TKGC", out, gt_set, total_streamed, calls))

    # ── 4. 打印论文对比表 ─────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info(f"\n⏱  Total benchmark time: {elapsed/60:.1f} min")
    print_paper_table(results, total_streamed)


if __name__ == "__main__":
    main()
