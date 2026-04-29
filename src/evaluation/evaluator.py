"""
Academic Evaluator for StreamKGC.
Calculates Precision, Recall, F1-Score, and API Costs.
"""

import json
import logging
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

class StreamKGCEvaluator:
    def __init__(self, ground_truth_path: str, system_output_path: str):
        self.ground_truth_path = ground_truth_path
        self.system_output_path = system_output_path
        self.ground_truth_facts = self._load_data(ground_truth_path)
        self.system_facts = self._load_data(system_output_path)

    def _load_data(self, path: str) -> List[Dict[str, Any]]:
        data = []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        except FileNotFoundError:
            logger.error(f"File not found: {path}")
        return data

    def evaluate(self, total_streamed: int, api_calls: int):
        """
        Calculates standard Information Extraction metrics.
        """
        # 构建真值集合 (仅提取真正 Ground Truth 为 True 的事实签名)
        gt_set = set()
        for fact in self.ground_truth_facts:
            if fact.get("ground_truth", True):
                sig = f"{fact['subject']}_{fact['relation']}_{fact['object']}"
                gt_set.add(sig)

        # 构建系统输出集合
        sys_set = set()
        for fact in self.system_facts:
            sig = f"{fact['subject']}_{fact['relation']}_{fact['object']}"
            sys_set.add(sig)

        # 计算混淆矩阵元素
        true_positives = len(gt_set.intersection(sys_set))
        false_positives = len(sys_set - gt_set)
        false_negatives = len(gt_set - sys_set)

        # 计算 Precision, Recall, F1
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        logger.info("\n" + "="*40)
        logger.info("ACADEMIC EVALUATION RESULTS")
        logger.info("="*40)
        logger.info(f"Precision : {precision:.4f} (模型接收的知识中有多少是真的)")
        logger.info(f"Recall    : {recall:.4f} (真实的知识中有多少被模型成功捕获)")
        logger.info(f"F1-Score  : {f1_score:.4f} (综合性能指标)")
        logger.info("-" * 40)
        logger.info(f"Total Streamed Facts : {total_streamed}")
        logger.info(f"Total API Calls      : {api_calls}")
        
        # 计算相对 API 消耗率 (越低越好)
        api_cost_rate = (api_calls / total_streamed) * 100 if total_streamed > 0 else 0
        logger.info(f"API Call Rate        : {api_cost_rate:.2f}% (对比 Baseline 节省了 {100 - api_cost_rate:.2f}%)")
        logger.info("="*40)
        
        return {"precision": precision, "recall": recall, "f1": f1_score, "api_rate": api_cost_rate}

if __name__ == "__main__":
    # 测试评测器 (你需要先让你的 env 跑完并把接受的数据存入 output_graph.jsonl)
    print("Evaluator module initialized successfully.")