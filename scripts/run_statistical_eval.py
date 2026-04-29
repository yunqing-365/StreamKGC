"""
Statistical Evaluation Wrapper for StreamKGC.
Executes N independent runs across different seeds to compute Mean and Standard Deviation.
"""

import numpy as np
import logging
import sys
from pathlib import Path
from collections import defaultdict

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env.streaming_env import StreamingEnvironment
from scripts.run_all_evaluations import evaluate_system, get_ground_truth

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def run_multi_seed_evaluation(n_runs: int = 3):
    # 设定 N 次独立实验的种子
    seeds = [42 + i for i in range(n_runs)]
    
    base_path = Path("data/processed/base_graph.jsonl")
    stream_path = Path("data/streaming/adversarial_stream.jsonl")
    
    gt_set = get_ground_truth(stream_path)
    total_streamed = sum(1 for _ in open(stream_path, 'r', encoding='utf-8') if _.strip())
    
    print(f"============================================================")
    print(f"🔬 STARTING STATISTICAL EVALUATION ({n_runs} INDEPENDENT RUNS)")
    print(f"============================================================")
    
    # 用于存储多次运行的结果
    metrics = defaultdict(list)
    
    for i, seed in enumerate(seeds):
        print(f"\n---> [Run {i+1}/{n_runs}] Executing with Seed: {seed} <---")
        
        env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.4, seed=seed)
        output_file = Path(f"data/processed/stream_output_seed_{seed}.jsonl")
        
        env.load_base_graph(base_path)
        env.run_stream(stream_path, output_file)
        
        # 收集本次运行的数据
        api_calls = env.stats["routed_to_debate"]
        res = evaluate_system(f"StreamKGC_Seed_{seed}", output_file, gt_set, api_calls, total_streamed)
        
        metrics["Precision"].append(res["Precision"])
        metrics["Recall"].append(res["Recall"])
        metrics["F1-Score"].append(res["F1-Score"])
        
        # 提取 Cost Rate 的数值部分 (例如 "20.8%" -> 20.8)
        cost_rate_val = float(res["Cost Rate"].strip('%'))
        metrics["Cost Rate"].append(cost_rate_val)
        
    print(f"\n============================================================")
    print(f"📊 FINAL STATISTICAL REPORT (MEAN ± STD)")
    print(f"============================================================")
    
    # 计算并打印均值和标准差
    print(f"{'Metric':<15} | {'Value'}")
    print("-" * 40)
    for metric_name, values in metrics.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        if metric_name == "Cost Rate":
            print(f"{metric_name:<15} | {mean_val:.2f}% ± {std_val:.2f}%")
        else:
            print(f"{metric_name:<15} | {mean_val:.4f} ± {std_val:.4f}")
    print(f"============================================================")

if __name__ == "__main__":
    # 为了快速验证，先执行 3 次。顶会最终跑图表时可设为 5 次。
    run_multi_seed_evaluation(n_runs=3)