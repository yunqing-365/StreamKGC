"""
Closed-World TKGC Baseline.
Simulates traditional temporal KGC models (e.g., RE-Net, TNTComplEx) 
that fail on Out-of-Vocabulary (OOV) entities in a streaming open-world setting.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Set

project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

class ClosedWorldTKGCSimulator:
    def __init__(self):
        self.known_entities: Set[str] = set()
        self.known_relations: Set[str] = set()
        self.stats = {
            "total_streamed": 0,
            "oov_failures": 0,
            "in_vocab_processed": 0
        }

    def train_on_base_graph(self, base_path: Path):
        """Phase 1: Build the static vocabulary from the training set (Base Graph)"""
        logger.info(f"Training Closed-World Vocabulary on {base_path}...")
        with open(base_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    fact = json.loads(line)
                    self.known_entities.add(fact["subject"])
                    self.known_entities.add(fact["object"])
                    self.known_relations.add(fact["relation"])
                    
        logger.info(f"Vocabulary built: {len(self.known_entities)} Entities, {len(self.known_relations)} Relations.")

    def run_inference(self, stream_path: Path, output_path: Path):
        """Phase 2: Attempt to process the stream with frozen vocabulary"""
        logger.info(f"Running inference on stream {stream_path}...")
        
        accepted_facts = []
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(stream_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                    
                self.stats["total_streamed"] += 1
                fact = json.loads(line)
                
                # 核心逻辑：一旦遇到新实体/新关系，传统模型直接崩溃 (OOV Failure)
                if (fact["subject"] not in self.known_entities or 
                    fact["object"] not in self.known_entities or 
                    fact["relation"] not in self.known_relations):
                    self.stats["oov_failures"] += 1
                    continue # 无法处理，直接丢弃 (False Negative 暴增)
                
                self.stats["in_vocab_processed"] += 1
                
                # 对于词表内的实体，我们假设传统模型表现尚可 (用一个简单的共现频率或高概率来模拟)
                # 为了不让它显得太弱，只要是词表内且不违反本体约束的，我们就让它 Accept
                functional_relations = {"CEO_of", "born_in", "capital_of"}
                if fact["relation"] in functional_relations:
                    # 模拟模型受到图谱结构的轻微约束
                    conflict = False
                    for existing_fact in accepted_facts:
                        if existing_fact["subject"] == fact["subject"] and existing_fact["relation"] == fact["relation"]:
                            if existing_fact["object"] != fact["object"]:
                                conflict = True
                                break
                    if not conflict:
                        accepted_facts.append(fact)
                else:
                    accepted_facts.append(fact)

        # 写入结果
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in accepted_facts:
                f.write(json.dumps(fact) + '\n')
                
        self._print_report()

    def _print_report(self):
        logger.info("\n" + "="*40)
        logger.info("CLOSED-WORLD TKGC SIMULATION REPORT")
        logger.info("="*40)
        logger.info(f"Total Facts Streamed : {self.stats['total_streamed']}")
        logger.info(f"OOV Failures (Crash) : {self.stats['oov_failures']} " 
                    f"({(self.stats['oov_failures']/self.stats['total_streamed'])*100:.2f}%)")
        logger.info(f"In-Vocab Processed   : {self.stats['in_vocab_processed']}")
        logger.info("="*40)


if __name__ == "__main__":
    simulator = ClosedWorldTKGCSimulator()
    simulator.train_on_base_graph(Path("data/processed/base_graph.jsonl"))
    simulator.run_inference(
        Path("data/streaming/adversarial_stream.jsonl"), 
        Path("data/processed/baseline_closed_world.jsonl")
    )