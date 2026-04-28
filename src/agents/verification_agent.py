"""
Verification Agent Module for StreamKGC.

This agent acts as the 'Epistemic Investigator' of the system.
It utilizes Retrieval-Augmented Generation (RAG) via simulated 
external search to find empirical evidence supporting or refuting 
new streaming facts, structuring its findings as Toulmin arguments.
"""

import json
import logging
import random
from typing import Dict, Any, List, Optional
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)

class VerificationAgent(BaseAgent):
    """
    Agent responsible for grounding new facts in external reality 
    using simulated web/news retrieval.
    """

    def __init__(self, agent_name: str = "Verification_Investigator", model_name: str = "gpt-4-turbo"):
        super().__init__(agent_name, model_name)
        
        # In a real academic setup, this would be an API key to Bing Search, 
        # Google Custom Search, or a local Elasticsearch instance over a news corpus.
        self.mock_news_database = {
            "Microsoft_Acquire_Mojang": "On Sept 15, 2014, Microsoft officially announced the acquisition of Mojang, the maker of Minecraft.",
            "Apple_Acquire_Beats": "Apple bought Beats Music and Beats Electronics in 2014 for $3 billion."
        }

    def _retrieve_external_evidence(self, fact: Dict[str, Any], context: Dict[str, Any]) -> str:
        """
        Simulates an external RAG (Retrieval-Augmented Generation) call.
        """
        subject = fact.get("subject", "")
        relation = fact.get("relation", "")
        obj = fact.get("object", "")
        
        query_key = f"{subject}_{relation}_{obj}"
        
        # Simulate network latency and search
        logger.debug(f"[{self.agent_name}] Searching external corpus for: {subject} {relation} {obj}...")
        
        # 1. Check if we have 'ground truth' news in our mock DB
        if query_key in self.mock_news_database:
            return f"[VERIFIED NEWS]: {self.mock_news_database[query_key]}"
        
        # 2. Handle adversarial noise injected earlier
        if not fact.get("ground_truth", True):
            return "[SEARCH RESULT]: No credible news sources found matching this exact event. High probability of rumor."
            
        # 3. Generic fallback
        return f"[SEARCH RESULT]: Multiple generic mentions found regarding {subject} and {obj} around {fact.get('timestamp', 'this time')}."

    def analyze_fact(self, fact: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Retrieves evidence and formulates a Toulmin argument defending or 
        rejecting the new fact based on empirical data.
        """
        evidence_text = self._retrieve_external_evidence(fact, context)
        
        prompt = self._construct_toulmin_prompt(fact, evidence_text)
        
        llm_response_raw = self._call_llm(prompt)
        
        try:
            argument = json.loads(llm_response_raw)
        except json.JSONDecodeError:
            logger.error(f"[{self.agent_name}] Failed to parse Toulmin response.")
            argument = {"Claim": "Uncertain", "Data": "JSON Parsing Error in Agent"}

        return argument

    def _construct_toulmin_prompt(self, fact: Dict[str, Any], evidence: str) -> str:
        """
        Constructs a prompt forcing the LLM to output empirical arguments.
        """
        return f"""
        Analyze the following streaming knowledge triple using the retrieved external evidence.
        New Fact: {fact}
        Retrieved Evidence: {evidence}

        You must respond in JSON format with the following Toulmin Argumentation structure:
        - Claim: (Accept/Reject/Quarantine the fact)
        - Data: (Quote or summarize the explicit evidence found)
        - Warrant: (Why this evidence makes the claim credible - e.g., source reliability)
        - Confidence: (Float 0.0 to 1.0 indicating certainty based on evidence)
        
        Focus strictly on external empirical evidence, ignore internal graph structures.
        """

# Example usage for testing
if __name__ == "__main__":
    agent = VerificationAgent()
    
    # Test Case 1: True Fact
    true_fact = {"subject": "Microsoft", "relation": "Acquire", "object": "Mojang", "timestamp": "2014-09-15", "ground_truth": True}
    res1 = agent.analyze_fact(true_fact, {})
    print("Test 1 (True Fact):", json.dumps(res1, indent=2))
    
    # Test Case 2: Adversarial Noise
    fake_fact = {"subject": "Apple", "relation": "Acquire", "object": "Nintendo", "timestamp": "2014", "ground_truth": False}
    res2 = agent.analyze_fact(fake_fact, {})
    print("Test 2 (Fake Fact):", json.dumps(res2, indent=2))