"""
Sensitivity Analysis for StreamKGC.
Evaluates different combinations of tau_accept and tau_reject to find the Pareto optimal.
"""

import json
import logging
import sys
from pathlib import Path
from itertools import product

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env.streaming_env import StreamingEnvironment
from scripts.run_all_evaluations import evaluate_system, get_ground_truth

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

def run_grid_search():
    tau_accept_list = [0.7, 0.8, 0.9]
    tau_reject_list = [0.3, 0.4, 0.5]
    
    base_path = Path("data/processed/base_graph.jsonl")
    stream_path = Path("data/streaming/adversarial_stream.jsonl")
    gt_set = get_ground_truth(stream_path)
    total_streamed = sum(1 for _ in open(stream_path, 'r', encoding='utf-8') if _.strip())
    
    results = []
    
    logger.info(f"Starting Grid Search on {len(tau_accept_list) * len(tau_reject_list)} combinations...")
    
    for t_acc, t_rej in product(tau_accept_list, tau_reject_list):
        if t_acc <= t_rej:
            continue # 非法阈值组合
            
        logger.info(f"--- Testing config: tau_accept={t_acc}, tau_reject={t_rej} ---")
        env = StreamingEnvironment(tau_accept=t_acc, tau_reject=t_rej)
        env.load_base_graph(base_path)
        
        output_file = Path(f"data/processed/sensitivity_acc{t_acc}_rej{t_rej}.jsonl")
        env.run_stream(stream_path, output_file)
        
        # 评测该组参数的结果
        api_calls = env.stats["routed_to_debate"]
        res = evaluate_system(f"Acc:{t_acc}|Rej:{t_rej}", output_file, gt_set, api_calls, total_streamed)
        results.append(res)
        
    # 打印敏感性分析总表
    print("\n" + "="*80)
    print("SENSITIVITY ANALYSIS RESULTS (Grid Search)")
    print("="*80)
    print(f"{'Configuration':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'API Cost Rate'}")
    print("-" * 80)
    for res in results:
        print(f"{res['Name']:<20} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1-Score']:<10.4f} | {res['Cost Rate']}")
    print("="*80 + "\n")

if __name__ == "__main__":
    run_grid_search()