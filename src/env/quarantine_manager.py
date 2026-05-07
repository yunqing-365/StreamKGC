"""
QuarantineManager — Phase 2 核心模块
=====================================
实现论文中的"认知隔离区（Epistemic Quarantine Zone, Q）"。

理论对应（论文 §3.2）：
    S(k, t) = λ·S(k, t-1) + ΔE(k, t) - [α·D_sem(k, G_{t-1}) + β·D_struct(k, O)]

状态跃迁条件：
    S(k, t) > τ_accept  → Promote：移出隔离区，并入主图谱
    S(k, t) < τ_reject  → Drop：彻底遗忘（谣言或噪声）
    否则                → 继续在隔离区中等待，下一时间步再评估

设计亮点（可写进论文 Contribution）：
  1. 连续时间演化，优于传统二元 Accept/Reject
  2. 衰减因子 λ 模拟"社会遗忘曲线"，与 Ebbinghaus 遗忘曲线同构
  3. 证据增量 ΔE 由后续流式数据自动触发，无需人工干预
  4. 每次 .tick() 后输出可记录日志的"隔离区状态快照"，满足顶会 reproducibility 要求
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class QuarantineEntry:
    """
    隔离区中单条知识的状态封装。
    
    Attributes:
        fact:          原始事实三元组字典
        score:         当前存活得分 S(k, t)，初始值由进入时的置信度决定
        age:           已在隔离区停留的时间步数（用于 TTL 控制）
        evidence_log:  证据增量历史，供 Case Study 章节引用
        conflict_log:  冲突惩罚历史
    """
    __slots__ = ("fact", "score", "age", "evidence_log", "conflict_log")

    def __init__(self, fact: Dict[str, Any], initial_score: float = 0.5):
        self.fact = fact
        self.score = float(initial_score)
        self.age = 0
        self.evidence_log: List[float] = []
        self.conflict_log: List[float] = []

    def __repr__(self) -> str:
        s = self.fact.get("subject", "?")
        r = self.fact.get("relation", "?")
        o = self.fact.get("object", "?")
        return f"QEntry({s}, {r}, {o} | score={self.score:.3f}, age={self.age})"


class QuarantineManager:
    """
    认知隔离区管理器。

    每个流式时间步调用一次 .tick()，驱动所有被隔离知识的状态演化。
    
    核心公式:
        S(k, t) = λ·S(k, t-1) + ΔE(k, t) - ΔC(k, t)
    其中：
        λ        = decay_factor          衰减因子（0 < λ < 1）
        ΔE(k, t) = evidence_increment    证据增量（来自新流式数据的支持）
        ΔC(k, t) = alpha*D_sem + beta*D_struct  冲突惩罚（由网关重新评估）
    """

    def __init__(
        self,
        decay_factor: float = 0.90,    # λ：每步自然衰减率，模拟社会遗忘
        tau_promote: float = 0.80,     # 晋升阈值：超过则并入主图谱
        tau_drop: float = 0.20,        # 遗忘阈值：低于则彻底丢弃
        max_age: int = 30,             # 最大生存步数（超过强制 Drop）
        alpha: float = 0.40,           # 语义冲突权重
        beta: float = 0.60,            # 结构冲突权重
        initial_score: float = 0.50,   # 新进入隔离区的初始得分
    ):
        self.decay_factor = decay_factor
        self.tau_promote = tau_promote
        self.tau_drop = tau_drop
        self.max_age = max_age
        self.alpha = alpha
        self.beta = beta
        self.initial_score = initial_score

        # 存储所有隔离知识
        self._entries: List[QuarantineEntry] = []

        # 累计统计（用于论文的 Quarantine Hit Rate 指标）
        self.total_promoted: int = 0
        self.total_dropped: int = 0
        self.total_expired: int = 0
        self.total_added: int = 0

    # -------------------------------------------------------------------------
    # 公开接口
    # -------------------------------------------------------------------------

    def add(self, fact: Dict[str, Any], initial_score: Optional[float] = None) -> None:
        """将一条新的争议知识放入隔离区。"""
        score = initial_score if initial_score is not None else self.initial_score
        entry = QuarantineEntry(fact, initial_score=score)
        self._entries.append(entry)
        self.total_added += 1
        s = fact.get("subject", "?")
        r = fact.get("relation", "?")
        o = fact.get("object", "?")
        logger.debug(f"[Quarantine] Added: ({s}, {r}, {o}) | initial_score={score:.3f}")

    def tick(
        self,
        new_fact: Optional[Dict[str, Any]] = None,
        conflict_fn=None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        驱动隔离区演化一个时间步。

        Args:
            new_fact:    当前时间步新到达的流式事实（用于计算证据增量 ΔE）
            conflict_fn: 可选的外部冲突计算函数，签名为 f(fact) -> (d_sem, d_struct)
                         若未提供，则 ΔC = 0（不重新评估冲突）

        Returns:
            promoted: 本步晋升到主图谱的事实列表
            dropped:  本步遗忘的事实列表
        """
        promoted: List[Dict[str, Any]] = []
        dropped:  List[Dict[str, Any]] = []
        survivors: List[QuarantineEntry] = []

        for entry in self._entries:
            # --- Step 1: 时间步递增，检查 TTL ---
            entry.age += 1
            if entry.age > self.max_age:
                dropped.append(entry.fact)
                self.total_expired += 1
                logger.debug(f"[Quarantine] TTL expired: {entry}")
                continue

            # --- Step 2: 计算证据增量 ΔE ---
            delta_e = self._compute_evidence_increment(entry, new_fact)
            entry.evidence_log.append(delta_e)

            # --- Step 3: 计算冲突惩罚 ΔC ---
            delta_c = 0.0
            if conflict_fn is not None:
                try:
                    d_sem, d_struct = conflict_fn(entry.fact)
                    delta_c = self.alpha * d_sem + self.beta * d_struct
                except Exception as e:
                    logger.warning(f"[Quarantine] conflict_fn failed for {entry}: {e}")
            entry.conflict_log.append(delta_c)

            # --- Step 4: 状态演化方程 S(k,t) = λ·S(k,t-1) + ΔE - ΔC ---
            entry.score = (
                self.decay_factor * entry.score
                + delta_e
                - delta_c
            )
            # 硬性夹紧到 [0, 1]
            entry.score = max(0.0, min(1.0, entry.score))

            # --- Step 5: 状态跃迁判断 ---
            if entry.score >= self.tau_promote:
                promoted.append(entry.fact)
                self.total_promoted += 1
                logger.info(
                    f"[Quarantine] ✅ PROMOTED: ({entry.fact.get('subject')}, "
                    f"{entry.fact.get('relation')}, {entry.fact.get('object')}) "
                    f"| score={entry.score:.3f}"
                )
            elif entry.score <= self.tau_drop:
                dropped.append(entry.fact)
                self.total_dropped += 1
                logger.info(
                    f"[Quarantine] ❌ DROPPED:  ({entry.fact.get('subject')}, "
                    f"{entry.fact.get('relation')}, {entry.fact.get('object')}) "
                    f"| score={entry.score:.3f}"
                )
            else:
                # 继续等待
                survivors.append(entry)
                logger.debug(f"[Quarantine] ⏳ Surviving: {entry}")

        self._entries = survivors
        return promoted, dropped

    def force_reevaluate(self, new_fact: Dict[str, Any], debate_fn) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        当某条新事实与隔离区内的知识存在实体交集时，
        立刻唤醒辩论 Agent 进行重评（对应 §3.3 的"智能触发重评"机制）。

        Args:
            new_fact:  刚被主流程接纳的新事实（触发器）
            debate_fn: 辩论函数，签名为 f(fact) -> "ACCEPT" | "REJECT" | "QUARANTINE"

        Returns:
            rescued:  经辩论救活、晋升的事实列表
            rejected: 经辩论否决的事实列表
        """
        rescued: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        new_entities = {new_fact.get("subject"), new_fact.get("object")}

        survivors = []
        for entry in self._entries:
            q_entities = {entry.fact.get("subject"), entry.fact.get("object")}
            if q_entities & new_entities:  # 实体集合有交集
                logger.info(
                    f"[Quarantine] 🔔 Context intersection detected, re-debating: {entry}"
                )
                try:
                    decision = debate_fn(entry.fact)
                except Exception as e:
                    logger.warning(f"[Quarantine] Re-debate failed: {e}. Keeping in quarantine.")
                    survivors.append(entry)
                    continue

                if decision == "ACCEPT":
                    rescued.append(entry.fact)
                    self.total_promoted += 1
                    logger.info(f"[Quarantine] ✅ RESCUED by context: {entry}")
                elif decision == "REJECT":
                    rejected.append(entry.fact)
                    self.total_dropped += 1
                    logger.info(f"[Quarantine] ❌ REJECTED by context: {entry}")
                else:
                    # 仍不确定，留在隔离区但给一个小的证据奖励
                    entry.score = min(1.0, entry.score + 0.05)
                    survivors.append(entry)
            else:
                survivors.append(entry)

        self._entries = survivors
        return rescued, rejected

    # -------------------------------------------------------------------------
    # 只读属性
    # -------------------------------------------------------------------------

    @property
    def size(self) -> int:
        """当前隔离区中的知识数量。"""
        return len(self._entries)

    @property
    def entries(self) -> List[QuarantineEntry]:
        """返回当前所有条目的只读视图（避免外部直接修改）。"""
        return list(self._entries)

    def get_stats(self) -> Dict[str, Any]:
        """返回隔离区的累计统计数据（用于论文指标 QHR）。"""
        total_resolved = self.total_promoted + self.total_dropped + self.total_expired
        qhr = (self.total_promoted / total_resolved * 100) if total_resolved > 0 else 0.0
        return {
            "quarantine_current_size":   self.size,
            "quarantine_total_added":    self.total_added,
            "quarantine_total_promoted": self.total_promoted,
            "quarantine_total_dropped":  self.total_dropped,
            "quarantine_total_expired":  self.total_expired,
            "quarantine_hit_rate_%":     round(qhr, 2),
        }

    # -------------------------------------------------------------------------
    # 内部辅助
    # -------------------------------------------------------------------------

    def _compute_evidence_increment(
        self, entry: QuarantineEntry, new_fact: Optional[Dict[str, Any]]
    ) -> float:
        """
        计算证据增量 ΔE(k, t)。
        
        规则（按优先级）：
          1. 若 new_fact 的主语或宾语与隔离条目相同 → 强证据 +0.15
          2. 若 new_fact 的关系类型与隔离条目相同   → 弱证据 +0.05
          3. 否则无增量                              → 0.0
          
        Note: 这是一个轻量级的启发式计算，不消耗任何 LLM API。
        真正的 RAG 证据获取在 _trigger_agent_debate 中处理。
        """
        if new_fact is None:
            return 0.0

        q_entities  = {entry.fact.get("subject"), entry.fact.get("object")}
        new_entities = {new_fact.get("subject"),  new_fact.get("object")}
        entity_overlap = bool(q_entities & new_entities - {None})

        relation_match = (
            entry.fact.get("relation") == new_fact.get("relation")
        )

        if entity_overlap:
            return 0.15   # 强实体支撑
        elif relation_match:
            return 0.05   # 弱关系类型支撑
        else:
            return 0.0
