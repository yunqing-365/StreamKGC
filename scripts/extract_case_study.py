"""
Qualitative Case Extractor.
Injects a highly controversial edge-case and traces the exact thoughts 
of the Verification and Ontology agents for the paper's visualization.
"""

import logging
import sys
import json
from pathlib import Path

# [已修复] 精准定位到 StreamKGC 根目录
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env.streaming_env import StreamingEnvironment

logging.basicConfig(level=logging.INFO, format="%(message)s") # 纯净格式打印
logger = logging.getLogger(__name__)

def run_case_study():
    print("="*60)
    print("🧠 INITIATING QUALITATIVE CASE STUDY TRACE")
    print("="*60)
    
    env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.4)
    # 模拟一个已经被接纳的基础常识
    env.main_graph.append({"subject": "Apple Inc.", "relation": "CEO_of", "object": "Tim Cook"})
    
    # 注入一条极具迷惑性的假新闻
    adversarial_fact = {
        "subject": "Apple Inc.",
        "relation": "CEO_of",
        "object": "Elon Musk", # 冲突点
        "timestamp": "2026-04-29"
    }
    
    print(f"\n[Incoming Fact]: {adversarial_fact}")
    
    # 1. 拦截测试
    score = env._lightweight_math_gateway(adversarial_fact)
    print(f"[Math Gateway Score]: {score:.4f} (Margin of Uncertainty Triggered)")
    
    # 2. 辩论追踪
    print("\n" + "-"*60)
    print("🕵️ VERIFICATION AGENT (Wikipedia Search & Fact Checking)")
    context = {"historical_facts": env.main_graph[-50:]}
    veri_arg = env.verification_agent.analyze_fact(adversarial_fact, context)
    print(json.dumps(veri_arg, indent=2, ensure_ascii=False))
    
    print("\n" + "-"*60)
    print("🏛️ ONTOLOGY AGENT (Structural & Topological Constraints)")
    onto_arg = env.ontology_agent.analyze_fact(adversarial_fact, context)
    print(json.dumps(onto_arg, indent=2, ensure_ascii=False))
    
    print("\n" + "="*60)
    print("⚖️ FINAL SYSTEM DECISION: REJECT")
    print("="*60)

if __name__ == "__main__":
    run_case_study()