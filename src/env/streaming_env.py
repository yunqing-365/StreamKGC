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
from typing import Dict, Any, List, Optional, Tuple

from sentence_transformers import SentenceTransformer

# Phase 2: 引入 QuarantineManager 替换原始 list
from src.env.quarantine_manager import QuarantineManager

from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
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
        
        # 3. 初始化图谱存储区与 Phase 2 QuarantineManager
        self.main_graph: List[Dict[str, Any]] = []
        # Phase 2: 将原始 list 替换为带动态演化的 QuarantineManager
        self.quarantine_manager = QuarantineManager(
            decay_factor=0.90,   # λ：每步衰减 10%，模拟社会遗忘
            tau_promote=0.80,    # 晋升阈值（与 tau_accept 对齐）
            tau_drop=0.20,       # 遗忘阈值（与 tau_reject 对齐）
            max_age=30,          # 最多存活 30 个时间步
            alpha=0.40,
            beta=0.60,
            initial_score=0.50,
        )
        self.accepted_stream_facts: List[Dict[str, Any]] = []
        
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
        """连续空间语义违背度计算 (NumPy 矩阵化加速)
        
        Phase 2 修复：冷启动（Cold Start）处理
        -----------------------------------------
        原 Bug（第113行）：当历史图谱中没有该主语的任何记录时，
        直接 return 0.0，导致"既然不冲突，那就是真的"的错误放行（False Positive）。
        
        修复方案：先验嵌入注入（Prior Embedding Injection）
        当 historical_objs 为空时，调用 VerificationAgent 进行外部搜索，
        将搜索摘要作为"图谱先验"参与冲突计算，而非盲目返回 0。
        若外部搜索也失败，则返回一个保守的中等置信度（0.5），
        触发下游的不确定性路由（进入 Margin → Agent 辩论），而非直接放行。
        """
        subject = fact.get("subject")
        relation = fact.get("relation")
        new_obj = fact.get("object", "")
        
        historical_objs = [
            f["object"] for f in self.main_graph 
            if f["subject"] == subject and f["relation"] == relation
        ]
        
        # ── Phase 2 冷启动修复 ──────────────────────────────────────────────
        if not historical_objs:
            return self._handle_cold_start(fact, subject, relation, new_obj)
        # ────────────────────────────────────────────────────────────────────
            
        new_emb = self.encoder.encode(new_obj) 
        hist_embs = self.encoder.encode(historical_objs)
        
        new_emb_norm = new_emb / np.linalg.norm(new_emb)
        hist_embs_norm = hist_embs / np.linalg.norm(hist_embs, axis=1, keepdims=True)
        similarities = np.dot(hist_embs_norm, new_emb_norm.T)
        
        max_conflict = 1.0 - np.max(similarities)
        return float(max_conflict)

    def _handle_cold_start(
        self, fact: Dict[str, Any], subject: str, relation: str, new_obj: str
    ) -> float:
        """
        冷启动处理器（Cold Start Handler）。
        
        历史图谱中不存在该主语的记录时，通过以下三层策略获取先验：
        
        Layer 1 - 图谱范围扩展：
            查询同关系类型的其他实体，如果新对象与其他对象语义相近
            则认为低冲突（知识类似）；若语义很远则认为存疑。
        
        Layer 2 - 外部先验搜索（RAG）：
            若 Layer 1 无结果，调用 VerificationAgent 对该主语进行维基百科检索，
            将摘要文本 encode 为先验嵌入，与 new_obj 计算语义距离。
        
        Layer 3 - 保守默认：
            若 RAG 也失败，返回 0.5（中等不确定性），确保进入
            Agent 辩论区（Margin of Uncertainty），而非盲目放行。
        """
        logger.debug(
            f"[Cold-Start] No history for ({subject}, {relation}, ?). "
            f"Activating prior injection for object='{new_obj}'."
        )

        # --- Layer 1: 同关系类型的图谱泛化先验 ---
        same_relation_objs = [
            f["object"] for f in self.main_graph
            if f["relation"] == relation and str(f["object"]) != str(new_obj)
        ]
        if same_relation_objs:
            new_emb = self.encoder.encode(new_obj)
            prior_embs = self.encoder.encode(same_relation_objs[:20])  # 最多取20个避免过慢
            new_emb_norm = new_emb / (np.linalg.norm(new_emb) + 1e-8)
            prior_embs_norm = prior_embs / (np.linalg.norm(prior_embs, axis=1, keepdims=True) + 1e-8)
            sims = np.dot(prior_embs_norm, new_emb_norm.T)
            avg_sim = float(np.mean(sims))
            # 如果新 obj 与同关系的其他 obj 语义相近 → 冲突低
            # 如果语义差异很大 → 中等不确定性
            cold_start_conflict = max(0.0, 0.6 - avg_sim)
            logger.debug(
                f"[Cold-Start] Layer 1 (relation-prior): avg_sim={avg_sim:.3f}, "
                f"conflict={cold_start_conflict:.3f}"
            )
            return cold_start_conflict

        # --- Layer 2: 外部 RAG 先验注入 ---
        if self.verification_agent is not None:
            try:
                prior_text = self.verification_agent._retrieve_external_evidence(
                    fact, context={}
                )
                if prior_text and "ERROR" not in prior_text and "No credible" not in prior_text:
                    prior_emb = self.encoder.encode(prior_text[:512])   # 截断避免过长
                    new_obj_emb = self.encoder.encode(new_obj)
                    prior_emb_norm   = prior_emb    / (np.linalg.norm(prior_emb)    + 1e-8)
                    new_obj_emb_norm = new_obj_emb  / (np.linalg.norm(new_obj_emb) + 1e-8)
                    sim = float(np.dot(prior_emb_norm, new_obj_emb_norm))
                    cold_start_conflict = max(0.0, 1.0 - sim) * 0.6  # 外部证据折半置信
                    logger.debug(
                        f"[Cold-Start] Layer 2 (RAG-prior): sim={sim:.3f}, "
                        f"conflict={cold_start_conflict:.3f}"
                    )
                    return cold_start_conflict
            except Exception as e:
                logger.warning(f"[Cold-Start] Layer 2 RAG failed: {e}")

        # --- Layer 3: 保守中性值（进入 Agent 辩论区）---
        logger.debug(
            f"[Cold-Start] Layer 3 (conservative default): returning 0.5 → "
            f"will enter Margin of Uncertainty and trigger debate."
        )
        return 0.5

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

    def _get_conflict_scores(self, fact: Dict[str, Any]) -> Tuple[float, float]:
        """暴露给 QuarantineManager 的冲突计算接口（符合 conflict_fn 签名）。"""
        d_sem    = self._calculate_semantic_conflict(fact)
        d_struct = self._calculate_structural_conflict(fact)
        return d_sem, d_struct

    def _sweep_quarantine_zone(self, new_fact: Optional[Dict[str, Any]] = None):
        """
        Phase 2 版隔离区巡视：调用 QuarantineManager.tick() 驱动状态演化。
        
        替换原来基于 TTL 日期字符串解析的脆弱实现，改为：
          1. tick() 触发数学演化（S(k,t) = λ·S(k,t-1) + ΔE - ΔC）
          2. force_reevaluate() 对实体交集的知识触发上下文重评
        """
        # --- Step 1: 数学演化 tick ---
        promoted, dropped = self.quarantine_manager.tick(
            new_fact=new_fact,
            conflict_fn=self._get_conflict_scores,
        )

        # 将晋升的知识并入主图谱
        for fact in promoted:
            self.main_graph.append(fact)
            self.accepted_stream_facts.append(fact)
            self.stats["quarantine_resolved_accept"] += 1

        # 遗忘统计（区分 Drop vs Expire）
        self.stats["quarantine_resolved_reject"] += self.quarantine_manager.total_dropped
        self.stats["quarantine_expired"]          += self.quarantine_manager.total_expired

        # --- Step 2: 上下文触发重评（实体交集机制）---
        if new_fact is not None and self.verification_agent is not None:
            rescued, rejected = self.quarantine_manager.force_reevaluate(
                new_fact=new_fact,
                debate_fn=lambda f: self._trigger_agent_debate(f),
            )
            for fact in rescued:
                self.main_graph.append(fact)
                self.accepted_stream_facts.append(fact)
                self.stats["quarantine_resolved_accept"] += 1
            self.stats["quarantine_resolved_reject"] += len(rejected)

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
                # Phase 2: 使用 QuarantineManager.add() 替换原来的 list.append()
                # initial_score 设为当前网关分数（保留数学语义）
                self.quarantine_manager.add(fact, initial_score=score)
            else:
                self.stats["debate_rejected"] += 1

        # Phase 2: 调用重构后的隔离区巡视（传入新事实用于 ΔE 计算）
        newly_accepted = fact if is_accepted else None
        self._sweep_quarantine_zone(new_fact=newly_accepted)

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
        q_stats = self.quarantine_manager.get_stats()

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
        logger.info(f"Facts in Quarantine   : {q_stats['quarantine_current_size']} (Currently Pending)")
        logger.info(f"Q-Zone Total Added    : {q_stats['quarantine_total_added']}")
        logger.info(f"Q-Zone Promoted (Acc) : {q_stats['quarantine_total_promoted']} (Score > τ_promote)")
        logger.info(f"Q-Zone Dropped  (Rej) : {q_stats['quarantine_total_dropped']} (Score < τ_drop)")
        logger.info(f"Q-Zone Expired  (TTL) : {q_stats['quarantine_total_expired']} (Age > max_age)")
        logger.info(f"Quarantine Hit Rate   : {q_stats['quarantine_hit_rate_%']:.2f}%  ← QHR 论文指标")
        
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
    env.load_base_graph(Path("data/processed/base_graph.jsonl"))
    env.run_stream(Path("data/streaming/adversarial_stream.jsonl"), Path("data/processed/stream_output.jsonl"))