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
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
from sentence_transformers import SentenceTransformer

# 假设你的 Agent 模块存放在 src.agents 目录下
try:
    from src.agents.verification_agent import VerificationAgent
    from src.agents.ontology_agent import OntologyAgent
except ImportError:
    VerificationAgent = None
    OntologyAgent = None

logger = logging.getLogger(__name__)

class StreamingEnvironment:
    def __init__(self, tau_accept: float = 0.8, tau_reject: float = 0.4, seed: int = 42, ontology_path: str = "data/ontology_rules.json"):
        self.tau_accept = tau_accept
        self.tau_reject = tau_reject
        
        # 1. 严格锁定全局随机种子
        self.seed = seed
        self._set_random_seed(self.seed)
        
        # 2. 初始化高精度统计模块 (包含隔离区专属指标)
        self.stats = {
            "total_streamed": 0,
            "gateway_accepted": 0,
            "gateway_rejected": 0,
            "routed_to_debate": 0,
            "debate_accepted": 0,
            "debate_rejected": 0,
            "time_gateway_ms": 0.0,  
            "time_debate_ms": 0.0,
            "quarantine_resolved_accept": 0,
            "quarantine_resolved_reject": 0,
            "quarantine_expired": 0
        }
        
        # 3. 初始化图谱存储区与隔离区生存期
        self.main_graph: List[Dict[str, Any]] = []
        self.quarantine_zone: List[Dict[str, Any]] = []
        self.accepted_stream_facts: List[Dict[str, Any]] = []
        self.ttl_days = 7  # 隔离区知识最大生存期（图谱时间：7天）
        
        # 4. 动态加载本体约束规则 (解决硬编码问题)
        self.ontology_rules = self._load_ontology_rules(Path(ontology_path))
        
        # 5. 加载轻量级语义编码器
        logger.info("Loading lightweight Semantic Encoder (all-MiniLM-L6-v2)...")
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # 6. 初始化不对称辩论智能体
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

    def _load_ontology_rules(self, path: Path) -> Dict[str, Any]:
        """动态读取本体约束配置，适应 ICEWS, GDELT 等不同数据集"""
        default_rules = {"functional_relations": ["CEO_of", "born_in", "capital_of"]}
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    rules = json.load(f)
                logger.info(f"Loaded ontology rules from {path}")
                return rules
            except Exception as e:
                logger.error(f"Failed to load ontology rules: {e}. Using defaults.")
        else:
            logger.warning(f"Ontology file {path} not found. Using default rules.")
        return default_rules

    def load_base_graph(self, file_path: Path):
        """加载先验基础图谱以解决冷启动问题"""
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.main_graph.append(json.loads(line))
        logger.info(f"Base Graph initialized with {len(self.main_graph)} facts.")

    def _calculate_semantic_conflict(self, fact: Dict[str, Any]) -> float:
        """连续空间语义违背度计算 (NumPy 矩阵化加速)"""
        subject = fact.get("subject")
        relation = fact.get("relation")
        new_obj = fact.get("object", "")
        
        historical_objs = [
            f["object"] for f in self.main_graph 
            if f["subject"] == subject and f["relation"] == relation
        ]
        
        if not historical_objs:
            return 0.0  
            
        new_emb = self.encoder.encode(new_obj) 
        hist_embs = self.encoder.encode(historical_objs)
        
        new_emb_norm = new_emb / np.linalg.norm(new_emb)
        hist_embs_norm = hist_embs / np.linalg.norm(hist_embs, axis=1, keepdims=True)
        similarities = np.dot(hist_embs_norm, new_emb_norm.T)
        
        max_conflict = 1.0 - np.max(similarities)
        return float(max_conflict)

    def _calculate_structural_conflict(self, fact: Dict[str, Any]) -> float:
        """离散空间结构违背度计算 (基于动态加载的一阶逻辑约束)"""
        functional_relations = set(self.ontology_rules.get("functional_relations", []))
        relation = fact.get("relation")
        
        if relation in functional_relations:
            subject = fact.get("subject")
            new_obj = fact.get("object")
            for historical_fact in self.main_graph:
                if historical_fact["subject"] == subject and historical_fact["relation"] == relation:
                    if historical_fact["object"] != new_obj:
                        return 1.0 # 触发硬性结构冲突
        return 0.0

    def _lightweight_math_gateway(self, fact: Dict[str, Any]) -> float:
        """可微数学网关：融合语义与结构分数 (公式闭环)"""
        d_sem = self._calculate_semantic_conflict(fact)
        d_struct = self._calculate_structural_conflict(fact)
        
        alpha = 0.4
        beta = 0.6
        
        raw_score = 1.0 - (alpha * d_sem + beta * d_struct)
        score = max(0.0, min(1.0, raw_score))
        return score

    def _trigger_agent_debate(self, fact: Dict[str, Any]) -> str:
        """不对称图尔敏辩论场路由"""
        if not self.verification_agent or not self.ontology_agent:
            return "QUARANTINE"
            
        context = {"historical_facts": self.main_graph[-50:]}
        veri_arg = self.verification_agent.analyze_fact(fact, context)
        onto_arg = self.ontology_agent.analyze_fact(fact, context)
        
        if onto_arg.get("Claim") == "Reject" and onto_arg.get("Confidence", 1.0) < 0.1:
            return "REJECT" # 架构师硬否决
            
        if veri_arg.get("Claim") == "Reject" and veri_arg.get("Confidence", 0.0) > 0.8:
            return "REJECT"
            
        if veri_arg.get("Claim") == "Accept" and onto_arg.get("Claim") == "Accept":
            return "ACCEPT"
            
        return "QUARANTINE"

    def _sweep_quarantine_zone(self, current_date_str: str, newly_accepted_fact: Dict[str, Any] = None):
        """隔离区反刍机制：过期清理与上下文关联触发重评"""
        try:
            current_date = datetime.strptime(current_date_str, "%Y-%m-%d")
        except ValueError:
            return # 时间戳解析失败则不执行过期清理
            
        still_quarantined = []
        
        for q_fact in self.quarantine_zone:
            # 1. 过期检查 (Expiration)
            try:
                q_date = datetime.strptime(q_fact.get("timestamp", ""), "%Y-%m-%d")
                if (current_date - q_date).days > self.ttl_days:
                    self.stats["quarantine_expired"] += 1
                    continue # TTL 超时，当做孤证强制丢弃
            except ValueError:
                pass
                
            # 2. 智能触发重评 (Smart Re-evaluation via Context Intersections)
            resolved = False
            if newly_accepted_fact:
                q_entities = {q_fact.get("subject"), q_fact.get("object")}
                new_entities = {newly_accepted_fact.get("subject"), newly_accepted_fact.get("object")}
                
                if q_entities.intersection(new_entities):
                    # 发现实体交集，唤醒大模型重新辩论
                    decision = self._trigger_agent_debate(q_fact)
                    if decision == "ACCEPT":
                        self.main_graph.append(q_fact)
                        self.accepted_stream_facts.append(q_fact)
                        self.stats["quarantine_resolved_accept"] += 1
                        resolved = True
                    elif decision == "REJECT":
                        self.stats["quarantine_resolved_reject"] += 1
                        resolved = True
            
            if not resolved:
                still_quarantined.append(q_fact)
            
        self.quarantine_zone = still_quarantined

    def step(self, fact: Dict[str, Any]):
        """处理单条流式数据的主执行循环"""
        self.stats["total_streamed"] += 1
        is_accepted = False 
        
        t0_gateway = time.perf_counter()
        score = self._lightweight_math_gateway(fact)
        self.stats["time_gateway_ms"] += (time.perf_counter() - t0_gateway) * 1000
        
        if score >= self.tau_accept:
            self.stats["gateway_accepted"] += 1
            self.main_graph.append(fact)
            self.accepted_stream_facts.append(fact)
            is_accepted = True
        elif score <= self.tau_reject:
            self.stats["gateway_rejected"] += 1
        else:
            self.stats["routed_to_debate"] += 1
            t0_debate = time.perf_counter()
            decision = self._trigger_agent_debate(fact)
            self.stats["time_debate_ms"] += (time.perf_counter() - t0_debate) * 1000
            
            if decision == "ACCEPT":
                self.main_graph.append(fact)
                self.accepted_stream_facts.append(fact)
                self.stats["debate_accepted"] += 1
                is_accepted = True
            elif decision == "QUARANTINE":
                self.quarantine_zone.append(fact)
            else:
                self.stats["debate_rejected"] += 1

        # 在处理完当前事实后，执行隔离区巡视
        current_timestamp = fact.get("timestamp", "")
        self._sweep_quarantine_zone(current_timestamp, newly_accepted_fact=fact if is_accepted else None)

    def run_stream(self, stream_path: Path, output_path: Path):
        """流式数据的批处理入口"""
        logger.info(f"Starting Stream processing from {stream_path}...")
        with open(stream_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.step(json.loads(line))
                    
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in self.accepted_stream_facts:
                f.write(json.dumps(fact) + '\n')
                
        self._print_final_report()

    def _print_final_report(self):
        """打印带 TPS、Latency 及隔离区指标的最终性能报告"""
        logger.info("\n" + "="*40)
        logger.info("STREAMKGC EXECUTION REPORT")
        logger.info("="*40)
        logger.info(f"Total Facts Streamed  : {self.stats['total_streamed']}")
        logger.info(f"Math Gateway Accepted : {self.stats['gateway_accepted']}")
        logger.info(f"Math Gateway Rejected : {self.stats['gateway_rejected']}")
        logger.info(f"Routed to Agent Arena : {self.stats['routed_to_debate']} (API Called)")
        logger.info(f"Debate Accepted       : {self.stats['debate_accepted']}")
        logger.info(f"Debate Rejected       : {self.stats['debate_rejected']}")
        logger.info("-" * 40)
        logger.info(f"Facts in Quarantine   : {len(self.quarantine_zone)} (Currently Pending)")
        logger.info(f"Q-Zone Resolved (Acc) : {self.stats['quarantine_resolved_accept']} (Saved by context)")
        logger.info(f"Q-Zone Resolved (Rej) : {self.stats['quarantine_resolved_reject']} (Rejected by context)")
        logger.info(f"Q-Zone Expired (Drop) : {self.stats['quarantine_expired']} (TTL Exceeded)")
        
        savings = (1 - (self.stats['routed_to_debate'] / self.stats['total_streamed'])) * 100 if self.stats['total_streamed'] > 0 else 0
        logger.info("-" * 40)
        logger.info(f"ESTIMATED LLM API COST SAVINGS: {savings:.2f}%")
        
        total_time_s = (self.stats['time_gateway_ms'] + self.stats['time_debate_ms']) / 1000.0
        tps = self.stats['total_streamed'] / total_time_s if total_time_s > 0 else 0
        avg_gateway_latency = self.stats['time_gateway_ms'] / self.stats['total_streamed'] if self.stats['total_streamed'] > 0 else 0
        avg_debate_latency = self.stats['time_debate_ms'] / self.stats['routed_to_debate'] if self.stats['routed_to_debate'] > 0 else 0

        logger.info("-" * 40)
        logger.info("PERFORMANCE METRICS:")
        logger.info(f"System Throughput (TPS) : {tps:.2f} facts/sec")
        logger.info(f"Avg Gateway Latency     : {avg_gateway_latency:.2f} ms/fact")
        logger.info(f"Avg LLM Debate Latency  : {avg_debate_latency:.2f} ms/call")
        logger.info("="*40)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
    env = StreamingEnvironment()
    # env.load_base_graph(Path("data/processed/base_graph.jsonl"))
    # env.run_stream(Path("data/streaming/adversarial_stream.jsonl"), Path("data/processed/stream_output.jsonl"))