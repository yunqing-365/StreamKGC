"""
Ablation Studies for StreamKGC.
Isolating the impact of the Differentiable Math Gateway and the Quarantine Zone.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Any

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env.streaming_env import StreamingEnvironment

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

# ==========================================
# Ablation 1: 移除数学网关 (w/o Math Gateway)
# ==========================================
class NoGatewayEnvironment(StreamingEnvironment):
    """
    Disabled Math Gateway.
    Forces all incoming streaming facts into the Margin of Uncertainty (Score = 0.5),
    routing 100% of data to the expensive Multi-Agent Arena.
    """
    def _lightweight_math_gateway(self, fact: Dict[str, Any]) -> float:
        # 强制返回 0.5，越过 tau_accept (0.8) 和 tau_reject (0.4) 的拦截
        return 0.5

# ==========================================
# Ablation 2: 移除认知隔离区 (w/o Quarantine)
# ==========================================
class NoQuarantineEnvironment(StreamingEnvironment):
    """
    Disabled Quarantine Zone.
    When Agents reach a stalemate, the system forces a binary REJECT
    instead of utilizing temporal cognitive tolerance.
    """
    def _trigger_agent_debate(self, fact: Dict[str, Any]) -> str:
        decision = super()._trigger_agent_debate(fact)
        if decision == "QUARANTINE":
            logger.warning(f"[ABLATION] Quarantine disabled. Forcing REJECT for: {fact['subject']}")
            return "REJECT"
        return decision

def run_ablation_variant(variant_class, name: str, output_file: str):
    logger.info(f"\n{'='*50}\nSTARTING ABLATION: {name}\n{'='*50}")
    
    env = variant_class(tau_accept=0.8, tau_reject=0.4)
    base_path = Path("data/processed/base_graph.jsonl")
    stream_path = Path("data/streaming/adversarial_stream.jsonl")
    output_path = Path(f"data/processed/{output_file}")
    
    env.load_base_graph(base_path)
    env.run_stream(stream_path, output_path)

if __name__ == "__main__":
    # 运行变体 1：失去数学网关保护的系统
    run_ablation_variant(
        variant_class=NoGatewayEnvironment, 
        name="StreamKGC (w/o Math Gateway)", 
        output_file="ablation_no_gateway.jsonl"
    )
    
    # 运行变体 2：失去隔离区宽容度的系统
    run_ablation_variant(
        variant_class=NoQuarantineEnvironment, 
        name="StreamKGC (w/o Quarantine)", 
        output_file="ablation_no_quarantine.jsonl"
    )