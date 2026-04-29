"""
Verification Agent Module for StreamKGC.
"""

import json
import logging
import requests  # 使用最稳健的 requests 库
from typing import Dict, Any, List
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)

class VerificationAgent(BaseAgent):
    """
    Agent responsible for grounding new facts in external reality 
    using real-time native Wikipedia API retrieval (RAG).
    """

    def __init__(self, agent_name: str = "Verification_Investigator", model_name: str = "deepseek-chat"):
        super().__init__(agent_name, model_name)

    def _retrieve_external_evidence(self, fact: Dict[str, Any], context: Dict[str, Any]) -> str:
        """
        Executes a REAL Wikipedia search using the official MediaWiki API to bypass 
        third-party wrapper bugs.
        """
        subject = fact.get("subject", "")
        obj = fact.get("object", "")
        query = f"{subject} {obj}"
        
        logger.info(f"[{self.agent_name}] Executing native Wikipedia API search for: {query}")
        
        try:
            # 维基百科官方 API 规范：必须带有 User-Agent
            headers = {"User-Agent": "StreamKGC_Academic_Research/1.0 (contact@research.edu)"}
            search_url = "https://en.wikipedia.org/w/api.php"
            
            # 步骤 1：检索相关的词条标题
            search_params = {
                "action": "query", "list": "search", "srsearch": query, "format": "json"
            }
            search_res = requests.get(search_url, params=search_params, headers=headers).json()
            search_results = [item['title'] for item in search_res.get('query', {}).get('search', [])[:2]]
            
            if not search_results:
                return "[SEARCH RESULT]: No credible evidence found on Wikipedia."
            
            # 步骤 2：抓取词条的具体摘要文本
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
                        evidence_blocks.append(f"Wikipedia Page '{title}': {page_data['extract']}")

            if not evidence_blocks:
                return "[SEARCH RESULT]: Extracted pages were empty or invalid."

            combined_evidence = "\n".join(evidence_blocks)
            logger.debug(f"[{self.agent_name}] Retrieved Wikipedia snippets successfully.")
            return f"[VERIFIED WIKIPEDIA FRAGMENTS]:\n{combined_evidence}"
            
        except Exception as e:
            logger.warning(f"[{self.agent_name}] Wikipedia API search failed: {e}.")
            return "[SEARCH ERROR]: Unable to retrieve external evidence due to network constraints."

    def analyze_fact(self, fact: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        evidence_text = self._retrieve_external_evidence(fact, context)
        prompt = self._construct_toulmin_prompt(fact, evidence_text)
        llm_response_raw = self._call_llm(prompt)
        
        try:
            argument = json.loads(llm_response_raw)
        except json.JSONDecodeError:
            logger.error(f"[{self.agent_name}] Failed to parse Toulmin response.")
            argument = {"Claim": "Uncertain", "Data": "JSON Parsing Error", "Confidence": 0.0}

        return argument

    def _construct_toulmin_prompt(self, fact: Dict[str, Any], evidence: str) -> str:
        return f"""
        Analyze the following streaming knowledge triple using the retrieved real-world external evidence.
        
        New Fact: {fact}
        
        Retrieved Live Evidence: 
        {evidence}

        You must respond in valid JSON format with the following Toulmin Argumentation structure:
        - "Claim": (Accept/Reject/Quarantine the fact)
        - "Data": (Quote or summarize the explicit evidence found in the retrieved text)
        - "Warrant": (Why this evidence makes the claim credible - e.g., source consensus)
        - "Rebuttal": (Any conflicting info in the search results)
        - "Confidence": (Float 0.0 to 1.0 indicating certainty based on evidence)
        
        Focus strictly on external empirical evidence. If the search results show no relation or contradict the fact, you MUST reject or quarantine it.
        """

if __name__ == "__main__":
    agent = VerificationAgent()
    
    print("\n--- Test 1: Real True Fact ---")
    true_fact = {"subject": "Microsoft", "relation": "Acquire", "object": "Mojang", "timestamp": "2014-09"}
    res1 = agent.analyze_fact(true_fact, {})
    print(json.dumps(res1, indent=2))
    
    print("\n--- Test 2: Real Fake Rumor ---")
    fake_fact = {"subject": "Apple", "relation": "Acquire", "object": "Nintendo", "timestamp": "2014"}
    res2 = agent.analyze_fact(fake_fact, {})
    print(json.dumps(res2, indent=2))