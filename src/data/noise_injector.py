"""
Adversarial Noise Injector for Streaming KGC.

This module simulates a hostile/noisy real-world data stream.
It injects two types of adversarial noise into the clean streaming data:
1. Semantic Confusion: Semantically plausible but factually incorrect knowledge.
2. Topological Violation: Knowledge that directly violates First-Order Logic (FOL) constraints.
"""

import argparse
import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

class NoiseInjector:
    """Injects adversarial noise into the temporal knowledge stream."""

    def __init__(self, noise_ratio: float = 0.2, random_seed: int = 42):
        """
        Initializes the noise injector.

        Args:
            noise_ratio: The overall proportion of fake data to inject (e.g., 0.2 means 20% noise).
            random_seed: Seed for reproducibility, crucial for academic peer review.
        """
        self.noise_ratio = noise_ratio
        random.seed(random_seed)
        
        # A simple in-memory pool to sample entities for heuristic noise generation.
        # In a full academic pipeline, this would be derived from the base_graph.
        self.entity_pool = {
            "Company": ["Microsoft", "Apple", "Google", "Amazon", "Meta"],
            "Person": ["Elon Musk", "Barack Obama", "Bill Gates", "Tim Cook"],
            "Country": ["USA", "China", "France", "Germany", "Japan"]
        }
        
        # Ontological rules: Relations that should logically have only one object 
        # at a given time (Functional Relations).
        self.functional_relations = {"Capital_of", "Born_in", "Founder_of", "CEO_of"}

    def _simulate_llm_semantic_noise(self, fact: Dict[str, Any]) -> Dict[str, Any]:
        """
        Simulates an LLM generating a semantically plausible but fake object.
        For production, replace this with an actual API call to GPT-3.5/Llama-3.
        
        Args:
            fact: The ground truth triple.
        Returns:
            A corrupted fact dictionary.
        """
        corrupted_fact = fact.copy()
        
        # Heuristic fallback for academic feasibility (saves API costs during mass generation)
        # Randomly select an entity from the pool that is NOT the original object.
        flat_pool = [ent for sublist in self.entity_pool.values() for ent in sublist]
        candidates = [e for e in flat_pool if e != fact["object"]]
        
        if candidates:
            corrupted_fact["object"] = random.choice(candidates)
        else:
            corrupted_fact["object"] = "Unknown_Entity"
            
        corrupted_fact["ground_truth"] = False
        corrupted_fact["noise_type"] = "Semantic_Confusion"
        return corrupted_fact

    def _inject_topological_noise(self, fact: Dict[str, Any]) -> Dict[str, Any]:
        """
        Injects a triple that deliberately violates topological/ontological constraints.
        
        Args:
            fact: The ground truth triple.
        Returns:
            A corrupted fact dictionary targeting structural rules.
        """
        corrupted_fact = fact.copy()
        
        # Force the relation to be a functional relation, creating an inevitable conflict
        # with existing historical facts when the Ontology Agent checks the graph.
        corrupted_fact["relation"] = random.choice(list(self.functional_relations))
        corrupted_fact["ground_truth"] = False
        corrupted_fact["noise_type"] = "Topological_Violation"
        
        return corrupted_fact

    def process_stream(self, clean_stream_path: Path, output_path: Path) -> None:
        """Reads the clean stream, injects noise, and writes to the output path."""
        if not clean_stream_path.exists():
            raise FileNotFoundError(f"Clean stream file not found: {clean_stream_path}")

        noisy_stream: List[Dict[str, Any]] = []
        noise_counts = {"Semantic_Confusion": 0, "Topological_Violation": 0, "Clean": 0}

        logger.info(f"Injecting noise into stream (Target Ratio: {self.noise_ratio*100}%)...")

        with open(clean_stream_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                fact = json.loads(line)
                
                # Probabilistic noise injection
                if random.random() < self.noise_ratio:
                    # Randomly choose between semantic and topological noise (50/50 split)
                    if random.random() < 0.5:
                        noisy_fact = self._simulate_llm_semantic_noise(fact)
                        noise_counts["Semantic_Confusion"] += 1
                    else:
                        noisy_fact = self._inject_topological_noise(fact)
                        noise_counts["Topological_Violation"] += 1
                    
                    noisy_stream.append(noisy_fact)
                    
                    # Optional: We also keep the original clean fact to simulate
                    # a contradictory information environment (rumors vs. truth).
                    noisy_stream.append(fact)
                    noise_counts["Clean"] += 1
                else:
                    noisy_stream.append(fact)
                    noise_counts["Clean"] += 1

        # Sort the final stream again by time, just in case noise injection disrupted order
        # Assuming timestamps are YYYY-MM-DD
        noisy_stream.sort(key=lambda x: x["timestamp"])

        # Save the adversarial stream
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f_out:
            for record in noisy_stream:
                f_out.write(json.dumps(record) + '\n')

        logger.info("Noise injection complete.")
        logger.info(f"Dataset Statistics: Clean={noise_counts['Clean']}, "
                    f"Semantic_Noise={noise_counts['Semantic_Confusion']}, "
                    f"Topological_Noise={noise_counts['Topological_Violation']}")

def main():
    parser = argparse.ArgumentParser(description="Adversarial Noise Injector for Streaming KGC.")
    parser.add_argument("--clean_stream", type=str, required=True, help="Path to clean streaming_data.jsonl")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the adversarial stream")
    parser.add_argument("--noise_ratio", type=float, default=0.2, help="Proportion of facts to corrupt (0.0 to 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()

    injector = NoiseInjector(noise_ratio=args.noise_ratio, random_seed=args.seed)
    injector.process_stream(Path(args.clean_stream), Path(args.output_file))

if __name__ == "__main__":
    main()