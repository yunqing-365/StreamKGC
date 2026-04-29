"""
Noise Robustness Test for StreamKGC.
Evaluates the system's performance under varying levels of adversarial noise (10%, 30%, 50%).
"""

import json
import logging
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env.streaming_env import StreamingEnvironment
from scripts.run_all_evaluations import evaluate_system, get_ground_truth

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def generate_noise_stream(noise_ratio: float, clean_stream_path: str, output_path: str):
    """调用 noise_injector 动态生成特定比例的噪声流"""
    logger.info(f"Injecting {noise_ratio*100}% noise into {output_path}...")
    try:
        subprocess.run([
            "python", "-m", "src.data.noise_injector",
            "--clean_stream", clean_stream_path,
            "--output_file", output_path,
            "--noise_ratio", str(noise_ratio)
        ], check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to generate noise stream: {e.stderr.decode()}")
        return False

def run_robustness_test():
    # 噪声等级：10%, 30%, 50%
    noise_levels = [0.1, 0.3, 0.5]
    
    base_path = Path("data/processed/base_graph.jsonl")
    clean_stream_path = "data/processed/streaming_data.jsonl" # 确保这是你切分出来的干净流
    
    print("============================================================")
    print("🌪️ STARTING NOISE ROBUSTNESS TEST (10%, 30%, 50% NOISE)")
    print("============================================================")
    
    results = []
    
    for ratio in noise_levels:
        print(f"\n---> Testing Noise Ratio: {ratio*100}% <---")
        
        # 1. 动态生成测试流
        noisy_stream_file = f"data/streaming/robustness_noise_{int(ratio*100)}.jsonl"
        if not generate_noise_stream(ratio, clean_stream_path, noisy_stream_file):
            continue
            
        # 2. 运行 StreamKGC
        env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.4, seed=42)
        output_file = Path(f"data/processed/robustness_output_{int(ratio*100)}.jsonl")
        
        env.load_base_graph(base_path)
        env.run_stream(Path(noisy_stream_file), output_file)
        
        # 3. 评测结果
        gt_set = get_ground_truth(Path(noisy_stream_file))
        total_streamed = sum(1 for _ in open(noisy_stream_file, 'r', encoding='utf-8') if _.strip())
        api_calls = env.stats["routed_to_debate"]
        
        res = evaluate_system(f"StreamKGC ({int(ratio*100)}% Noise)", output_file, gt_set, api_calls, total_streamed)
        results.append(res)
        
    print(f"\n============================================================")
    print(f"📊 NOISE ROBUSTNESS REPORT")
    print(f"============================================================")
    print(f"{'Noise Level':<15} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'API Cost Rate'}")
    print("-" * 75)
    for res in results:
        print(f"{res['Name']:<15} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1-Score']:<10.4f} | {res['Cost Rate']}")
    print(f"============================================================")

if __name__ == "__main__":
    run_robustness_test()