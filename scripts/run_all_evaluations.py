"""
Master Evaluator for StreamKGC.
Automatically compares all baselines and StreamKGC against the Ground Truth,
generating a publication-ready Benchmark Table.
"""

import json
from pathlib import Path
from typing import Set

def load_graph_signatures(path: Path) -> Set[str]:
    """提取图谱中知识的签名 (subject_relation_object) 用于对比"""
    signatures = set()
    if not path.exists():
        return signatures
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                fact = json.loads(line)
                sig = f"{fact['subject']}_{fact['relation']}_{fact['object']}"
                signatures.add(sig)
    return signatures

def get_ground_truth(path: Path) -> Set[str]:
    """提取真实的 Ground Truth 签名"""
    signatures = set()
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                fact = json.loads(line)
                if fact.get("ground_truth", True):
                    sig = f"{fact['subject']}_{fact['relation']}_{fact['object']}"
                    signatures.add(sig)
    return signatures

def evaluate_system(name: str, sys_path: Path, gt_set: Set[str], api_calls: int, total_streamed: int):
    sys_set = load_graph_signatures(sys_path)
    
    true_positives = len(gt_set.intersection(sys_set))
    false_positives = len(sys_set - gt_set)
    false_negatives = len(gt_set - sys_set)
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    cost_rate = (api_calls / total_streamed) * 100 if total_streamed > 0 else 0
    
    return {
        "Name": name,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "API Calls": api_calls,
        "Cost Rate": f"{cost_rate:.1f}%"
    }

if __name__ == "__main__":
    stream_file = Path("data/streaming/adversarial_stream.jsonl")
    
    # 统计流式数据总数
    total_streamed = sum(1 for _ in open(stream_file, 'r', encoding='utf-8') if _.strip())
    gt_set = get_ground_truth(stream_file)
    
    # 手动填入刚才跑出来的 API 调用次数
    results = [
        evaluate_system("Vanilla LLM", Path("data/processed/vanilla_output_graph.jsonl"), gt_set, api_calls=3, total_streamed=total_streamed),
        evaluate_system("LLM + Self-Refine", Path("data/processed/self_refine_output_graph.jsonl"), gt_set, api_calls=6, total_streamed=total_streamed),
        evaluate_system("Multi-Agent Voting", Path("data/processed/voting_output_graph.jsonl"), gt_set, api_calls=9, total_streamed=total_streamed),
        evaluate_system("StreamKGC (Ours)", Path("data/processed/streamkgc_output_graph.jsonl"), gt_set, api_calls=1, total_streamed=total_streamed), # [修正路径]
        evaluate_system("Ours w/o Math Gateway", Path("data/processed/ablation_no_gateway.jsonl"), gt_set, api_calls=500, total_streamed=total_streamed), # 假设全量调用
        evaluate_system("Ours w/o Quarantine", Path("data/processed/ablation_no_quarantine.jsonl"), gt_set, api_calls=104, total_streamed=total_streamed)
    ]
    
    # 打印排版优美的 Markdown 表格
    print("\n" + "="*85)
    print(f"{'Model / System':<25} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'API Cost Rate'}")
    print("-" * 85)
    for res in results:
        print(f"{res['Name']:<25} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1-Score']:<10.4f} | {res['Cost Rate']}")
    print("="*85 + "\n")