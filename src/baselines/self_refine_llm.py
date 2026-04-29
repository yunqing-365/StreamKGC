"""
Baseline 1: LLM + Self-Refine
A single LLM processes the stream. It first makes an initial judgment, 
then critiques its own judgment, and finally outputs a refined decision.
This simulates standard prompt-engineering self-correction pipelines.
"""

import json
import logging
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

class SelfRefineBaseline:
    def __init__(self, model_name="deepseek-chat"):
        self.client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
        self.model_name = model_name
        self.accepted_facts = []
        self.api_calls = 0

    def process_fact(self, fact: dict) -> bool:
        """
        执行两阶段推理：初始抽取 -> 自我反思纠错
        """
        # Phase 1: Initial Judgment
        self.api_calls += 1
        initial_prompt = f"""
        You are a Knowledge Graph extraction system.
        Evaluate the following newly extracted fact:
        Subject: {fact['subject']}
        Relation: {fact['relation']}
        Object: {fact['object']}
        Timestamp: {fact.get('timestamp', 'Unknown')}
        
        Respond in JSON format: {{"rationale": "your reasoning", "decision": "ACCEPT" or "REJECT"}}
        """
        try:
            response_1 = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": initial_prompt}],
                temperature=0.2,
                response_format={"type": "json_object"}
            )
            initial_result = json.loads(response_1.choices[0].message.content)
            
            # Phase 2: Self-Refine (Critique)
            self.api_calls += 1
            refine_prompt = f"""
            You previously evaluated this fact:
            Subject: {fact['subject']}
            Relation: {fact['relation']}
            Object: {fact['object']}
            
            Your initial reasoning was: {initial_result.get('rationale', '')}
            Your initial decision was: {initial_result.get('decision', 'UNKNOWN')}
            
            Critique your initial judgment. Consider potential hallucinations or logical fallacies.
            Provide your final, refined decision.
            Respond in JSON format: {{"critique": "your reflection", "final_decision": "ACCEPT" or "REJECT"}}
            """
            
            response_2 = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": refine_prompt}],
                temperature=0.1, # 降低温度以获得更确定的最终裁决
                response_format={"type": "json_object"}
            )
            final_result = json.loads(response_2.choices[0].message.content)
            return final_result.get("final_decision") == "ACCEPT"
            
        except Exception as e:
            logger.error(f"API Call Failed: {e}")
            return False

    def run_stream(self, stream_path: Path, output_path: Path):
        logger.info(f"Running Baseline: LLM + Self-Refine on {stream_path}")
        with open(stream_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            if not line.strip(): continue
            fact = json.loads(line)
            
            is_accepted = self.process_fact(fact)
            
            if is_accepted:
                self.accepted_facts.append(fact)
                logger.info(f"[Self-Refine] ACCEPTED: {fact['subject']} {fact['relation']} {fact['object']}")
            else:
                logger.info(f"[Self-Refine] REJECTED: {fact['subject']} {fact['relation']} {fact['object']}")
                
        # 写入结果，用于后续与 Ground Truth 进行评估
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in self.accepted_facts:
                f.write(json.dumps(fact) + '\n')
                
        logger.info(f"Baseline completed. APIs called: {self.api_calls}")

if __name__ == "__main__":
    baseline = SelfRefineBaseline()
    input_stream = Path("data/streaming/adversarial_stream.jsonl")
    output_graph = Path("data/processed/self_refine_output_graph.jsonl")
    
    baseline.run_stream(input_stream, output_graph)