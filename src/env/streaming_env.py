"""
Streaming Environment for StreamKGC.
Handles the continuous ingestion of knowledge graph facts, routing them through 
the Differentiable Math Gateway and the Asymmetric Toulmin Debate Arena.
"""

import json
import logging
import time
import random
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from sentence_transformers import SentenceTransformer

# 假设你的 Agent 模块存放在 src.agents 目录下
# 如果路径不同，请自行调整这里的 import
try:
    from src.agents.verification_agent import VerificationAgent
    from src.agents.ontology_agent import OntologyAgent
except ImportError:
    # 兼容性占位：如果尚未解耦文件，确保运行不报错
    VerificationAgent = None
    OntologyAgent = None

logger = logging.getLogger(__name__)

class StreamingEnvironment:
    def __init__(self, tau_accept: float = 0.8, tau_reject: float = 0.4, seed: int = 42):
        self.tau_accept = tau_accept
        self.tau_reject = tau_reject
        
        # 1. 严格锁定全局随机种子
        self.seed = seed
        self._set_random_seed(self.seed)
        
        # 2. 初始化高精度统计模块
        self.stats = {
            "total_streamed": 0,
            "gateway_accepted": 0,
            "gateway_rejected": 0,
            "routed_to_debate": 0,
            "debate_accepted": 0,
            "debate_rejected": 0,
            "time_gateway_ms": 0.0,  
            "time_debate_ms": 0.0    
        }
        
        # 3. 初始化图谱存储区
        self.main_graph: List[Dict[str, Any]] = []
        self.quarantine_zone: List[Dict[str, Any]] = []
        self.accepted_stream_facts: List[Dict[str, Any]] = []
        
        # 4. 加载轻量级语义编码器 (用于 Math Gateway)
        logger.info("Loading lightweight Semantic Encoder (all-MiniLM-L6-v2) from local cache...")
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # 5. 初始化不对称辩论智能体
        if VerificationAgent and OntologyAgent:
            self.verification_agent = VerificationAgent()
            self.ontology_agent = OntologyAgent()
        else:
            self.verification_agent = None
            self.ontology_agent = None

    def _set_random_seed(self, seed: int):
        """锁定所有可能产生随机性的模块，确保实验严格可复现"""
        random.seed(seed)
        np.random.seed(seed)
        logger.info(f"🔒 Global random seed locked to: {seed}")

    def load_base_graph(self, file_path: Path):
        """加载先验基础图谱以解决冷启动问题"""
        logger.info(f"Loading Base Graph from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.main_graph.append(json.loads(line))
        logger.info(f"Base Graph initialized with {len(self.main_graph)} facts.")

    def _calculate_semantic_conflict(self, fact: Dict[str, Any]) -> float:
        """连续空间语义违背度计算 (NumPy 矩阵化加速版本)"""
        subject = fact.get("subject")
        relation = fact.get("relation")
        new_obj = fact.get("object", "")
        
        # 从历史图谱中提取关联对象
        historical_objs = [
            f["object"] for f in self.main_graph 
            if f["subject"] == subject and f["relation"] == relation
        ]
        
        if not historical_objs:
            return 0.0  
            
        # 1. 获取新对象的向量 (1, d)
        new_emb = self.encoder.encode(new_obj) 
        # 2. 批量获取历史对象的向量 (N, d)
        hist_embs = self.encoder.encode(historical_objs)
        
        # 3. 纯 NumPy 矩阵运算代替 sklearn，极大降低调流开销
        new_emb_norm = new_emb / np.linalg.norm(new_emb)
        hist_embs_norm = hist_embs / np.linalg.norm(hist_embs, axis=1, keepdims=True)
        
        similarities = np.dot(hist_embs_norm, new_emb_norm.T)
        
        # 找出最相似的那个，用 1 减去它得到最大违背度
        max_conflict = 1.0 - np.max(similarities)
        return float(max_conflict)

    def _calculate_structural_conflict(self, fact: Dict[str, Any]) -> float:
        """离散空间结构违背度计算 (1-to-1 逻辑约束)"""
        functional_relations = {"CEO_of", "born_in", "capital_of"} 
        relation = fact.get("relation")
        
        if relation in functional_relations:
            subject = fact.get("subject")
            new_obj = fact.get("object")
            # 检查图中是否已经存在该 subject 和 relation，但 object 不同的事实
            for historical_fact in self.main_graph:
                if historical_fact["subject"] == subject and historical_fact["relation"] == relation:
                    if historical_fact["object"] != new_obj:
                        return 1.0 # 触发硬性结构冲突
        return 0.0

    def _lightweight_math_gateway(self, fact: Dict[str, Any]) -> float:
        """可微数学网关：融合语义与结构分数"""
        d_sem = self._calculate_semantic_conflict(fact)
        d_struct = self._calculate_structural_conflict(fact)
        
        alpha = 0.4
        beta = 0.6
        
        # 钳位操作闭环：确保分数在 [0, 1] 之间
        raw_score = 1.0 - (alpha * d_sem + beta * d_struct)
        score = max(0.0, min(1.0, raw_score))
        return score

    def _trigger_agent_debate(self, fact: Dict[str, Any]) -> str:
        """不对称图尔敏辩论场路由"""
        if not self.verification_agent or not self.ontology_agent:
            # Fallback 逻辑，如果你还没完成代理模块的封装
            return "QUARANTINE"
            
        context = {"historical_facts": self.main_graph[-50:]}
        
        veri_arg = self.verification_agent.analyze_fact(fact, context)
        onto_arg = self.ontology_agent.analyze_fact(fact, context)
        
        # 辩论逻辑路由规则
        if onto_arg.get("Claim") == "Reject" and onto_arg.get("Confidence", 1.0) < 0.1:
            # 架构师硬否决
            return "REJECT"
            
        if veri_arg.get("Claim") == "Reject" and veri_arg.get("Confidence", 0.0) > 0.8:
            return "REJECT"
            
        if veri_arg.get("Claim") == "Accept" and onto_arg.get("Claim") == "Accept":
            return "ACCEPT"
            
        return "QUARANTINE"

    def step(self, fact: Dict[str, Any]):
        """处理单条流式数据的主执行循环"""
        self.stats["total_streamed"] += 1
        
        # 1. 记录数学网关耗时
        t0_gateway = time.perf_counter()
        score = self._lightweight_math_gateway(fact)
        self.stats["time_gateway_ms"] += (time.perf_counter() - t0_gateway) * 1000
        
        if score >= self.tau_accept:
            self.stats["gateway_accepted"] += 1
            self.main_graph.append(fact)
            self.accepted_stream_facts.append(fact)
            # logger.info(f"[GATEWAY] Fast Accept (Score: {score:.2f}) -> {fact.get('object', '')}")
        elif score <= self.tau_reject:
            self.stats["gateway_rejected"] += 1
            # logger.info(f"[GATEWAY] Fast Reject (Score: {score:.2f}) -> {fact.get('object', '')}")
        else:
            self.stats["routed_to_debate"] += 1
            logger.warning(f"[ROUTER] Margin of Uncertainty reached. Calling Agents for: {fact.get('subject', '')} {fact.get('object', '')}")
            
            # 2. 记录大模型辩论耗时
            t0_debate = time.perf_counter()
            decision = self._trigger_agent_debate(fact)
            self.stats["time_debate_ms"] += (time.perf_counter() - t0_debate) * 1000
            
            if decision == "ACCEPT":
                self.main_graph.append(fact)
                self.accepted_stream_facts.append(fact)
                self.stats["debate_accepted"] += 1
            elif decision == "QUARANTINE":
                self.quarantine_zone.append(fact)
            else:
                self.stats["debate_rejected"] += 1

    def run_stream(self, stream_path: Path, output_path: Path):
        """流式数据的批处理入口"""
        logger.info(f"Starting Stream processing from {stream_path}...")
        with open(stream_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    fact = json.loads(line)
                    self.step(fact)
                    
        # 保存被系统接纳的新知识图谱分支
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in self.accepted_stream_facts:
                f.write(json.dumps(fact) + '\n')
                
        self._print_final_report()

    def _print_final_report(self):
        """打印带 TPS 和 Latency 的最终性能评估报告"""
        logger.info("\n" + "="*40)
        logger.info("STREAMKGC EXECUTION REPORT")
        logger.info("="*40)
        logger.info(f"Total Facts Streamed  : {self.stats['total_streamed']}")
        logger.info(f"Math Gateway Accepted : {self.stats['gateway_accepted']}")
        logger.info(f"Math Gateway Rejected : {self.stats['gateway_rejected']}")
        logger.info(f"Routed to Agent Arena : {self.stats['routed_to_debate']} (API Called)")
        logger.info(f"Debate Accepted       : {self.stats['debate_accepted']}")
        logger.info(f"Debate Rejected       : {self.stats['debate_rejected']}")
        logger.info(f"Facts in Quarantine   : {len(self.quarantine_zone)}")
        
        # 成本节省率计算
        savings = (1 - (self.stats['routed_to_debate'] / self.stats['total_streamed'])) * 100 if self.stats['total_streamed'] > 0 else 0
        logger.info("-" * 40)
        logger.info(f"ESTIMATED LLM API COST SAVINGS: {savings:.2f}%")
        
        # 计算延迟与吞吐量
        total_time_s = (self.stats['time_gateway_ms'] + self.stats['time_debate_ms']) / 1000.0
        tps = self.stats['total_streamed'] / total_time_s if total_time_s > 0 else 0
        avg_gateway_latency = self.stats['time_gateway_ms'] / self.stats['total_streamed'] if self.stats['total_streamed'] > 0 else 0
        
        avg_debate_latency = 0
        if self.stats['routed_to_debate'] > 0:
            avg_debate_latency = self.stats['time_debate_ms'] / self.stats['routed_to_debate']

        logger.info("-" * 40)
        logger.info("PERFORMANCE METRICS:")
        logger.info(f"System Throughput (TPS) : {tps:.2f} facts/sec")
        logger.info(f"Avg Gateway Latency     : {avg_gateway_latency:.2f} ms/fact")
        logger.info(f"Avg LLM Debate Latency  : {avg_debate_latency:.2f} ms/call")
        logger.info("="*40)

if __name__ == "__main__":
    # 单文件独立测试入口
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
    env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.4)
    # 测试文件路径可自行修改
    # env.load_base_graph(Path("data/processed/base_graph.jsonl"))
    # env.run_stream(Path("data/streaming/adversarial_stream.jsonl"), Path("data/processed/stream_output.jsonl"))