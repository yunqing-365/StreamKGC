"""
Baseline 2: Single-Agent RAG
A single LLM equipped with Wikipedia search capabilities.
It retrieves external evidence for EVERY fact before making a decision.
This simulates standard tool-augmented LLMs.
"""

import json
import logging
import requests
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

class SingleAgentRAGBaseline:
    def __init__(self, model_name="deepseek-chat"):
        self.client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
        self.model_name = model_name
        self.accepted_facts = []
        self.api_calls = 0

    def _search_wikipedia(self, subject: str, obj: str) -> str:
        """
        原生的 Wikipedia RAG 检索 (复用我们验证过的稳健代码)
        """
        query = f"{subject} {obj}"
        try:
            headers = {"User-Agent": "StreamKGC_Baseline_RAG/1.0"}
            search_url = "https://en.wikipedia.org/w/api.php"
            
            # 搜索相关词条
            search_params = {
                "action": "query", "list": "search", "srsearch": query, "format": "json"
            }
            search_res = requests.get(search_url, params=search_params, headers=headers).json()
            search_results = [item['title'] for item in search_res.get('query', {}).get('search', [])[:2]]
            
            if not search_results:
                return "No credible evidence found on Wikipedia."
            
            # 抓取摘要
            evidence_blocks = []
            for title in search_results:
                page_params = {
                    "action": "query", "prop": "extracts", "exsentences": 4, 
                    "titles": title, "explaintext": 1, "format": "json"
                }
                page_res = requests.get(search_url, params=page_params, headers=headers).json()
                pages = page_res.get('query', {}).get('pages', {})
                for page_id, page_data in pages.items():
                    if 'extract' in page_data and page_data['extract'].strip():
                        evidence_blocks.append(f"Page '{title}': {page_data['extract']}")

            if not evidence_blocks:
                return "Pages extracted were empty."

            return "\n".join(evidence_blocks)
        except Exception as e:
            logger.warning(f"Wikipedia search failed: {e}")
            return "Search unavailable."

    def process_fact(self, fact: dict) -> bool:
        """
        每次都强制执行 RAG + LLM 推理
        """
        # 1. 强制检索
        evidence = self._search_wikipedia(fact['subject'], fact['object'])
        
        # 2. LLM 推理
        self.api_calls += 1
        prompt = f"""
        You are a Knowledge Graph extraction system with search capabilities.
        Evaluate the following newly extracted fact using the retrieved Wikipedia evidence.
        
        Fact to evaluate:
        - Subject: {fact['subject']}
        - Relation: {fact['relation']}
        - Object: {fact['object']}
        
        Retrieved Evidence:
        {evidence}
        
        If the evidence supports the fact, ACCEPT it. If it contradicts or lacks proof, REJECT it.
        Respond in JSON format: {{"reasoning": "your reasoning based on evidence", "decision": "ACCEPT" or "REJECT"}}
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
        logger.info(f"Running Baseline: Single-Agent RAG on {stream_path}")
        with open(stream_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            if not line.strip(): continue
            fact = json.loads(line)
            
            logger.info(f"Processing fact: {fact['subject']} {fact['relation']} {fact['object']}...")
            is_accepted = self.process_fact(fact)
            
            if is_accepted:
                self.accepted_facts.append(fact)
                logger.info(f" -> [RAG Baseline] ACCEPTED")
            else:
                logger.info(f" -> [RAG Baseline] REJECTED")
                
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in self.accepted_facts:
                f.write(json.dumps(fact) + '\n')
                
        logger.info(f"Baseline completed. APIs called: {self.api_calls}")

if __name__ == "__main__":
    baseline = SingleAgentRAGBaseline()
    input_stream = Path("data/streaming/adversarial_stream.jsonl")
    output_graph = Path("data/processed/single_rag_output_graph.jsonl")
    
    baseline.run_stream(input_stream, output_graph)