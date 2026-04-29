"""
Baseline 1: Vanilla LLM (Zero-shot)
A single LLM directly processes the stream without routing, debate, or RAG.
This simulates traditional LLM-based KGC pipelines.
"""

import json
import logging
import time
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

class VanillaLLMBaseline:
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
        直接询问 LLM 这个事实是否正确。
        """
        self.api_calls += 1
        prompt = f"""
        You are a Knowledge Graph extraction system.
        Evaluate the following newly extracted fact:
        Subject: {fact['subject']}
        Relation: {fact['relation']}
        Object: {fact['object']}
        Timestamp: {fact.get('timestamp', 'Unknown')}
        
        Respond in JSON format: {{"decision": "ACCEPT" or "REJECT"}}
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            return result.get("decision") == "ACCEPT"
        except Exception as e:
            logger.error(f"API Call Failed: {e}")
            return False

    def run_stream(self, stream_path: Path, output_path: Path):
        logger.info(f"Running Baseline: Vanilla LLM on {stream_path}")
        with open(stream_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            if not line.strip(): continue
            fact = json.loads(line)
            
            # Baseline 每来一条数据都要调用一次昂贵的 API
            is_accepted = self.process_fact(fact)
            
            if is_accepted:
                self.accepted_facts.append(fact)
                logger.info(f"[Vanilla LLM] ACCEPTED: {fact['subject']} {fact['relation']} {fact['object']}")
            else:
                logger.info(f"[Vanilla LLM] REJECTED: {fact['subject']} {fact['relation']} {fact['object']}")
                
        # 保存结果用于 Evaluator 评测
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in self.accepted_facts:
                f.write(json.dumps(fact) + '\n')
                
        logger.info(f"Baseline completed. APIs called: {self.api_calls}")

if __name__ == "__main__":
    baseline = VanillaLLMBaseline()
    input_stream = Path("data/streaming/adversarial_stream.jsonl")
    output_graph = Path("data/processed/vanilla_output_graph.jsonl")
    
    baseline.run_stream(input_stream, output_graph)