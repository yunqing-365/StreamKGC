"""
Base Agent Module for StreamKGC.

This module defines the abstract base class for all agents within the 
Multi-Agent debate framework. It handles common LLM API routing, 
prompt construction, and crucially, token/cost tracking for academic evaluation.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional

# Configure module-level logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    """
    Abstract base class enforcing a standard interface for all specialized agents.
    Tracks API costs to evaluate the economic efficiency of the Multi-Agent system.
    """

    def __init__(self, agent_name: str, model_name: str = "gpt-4-turbo", temperature: float = 0.2):
        """
        Initializes the agent's core parameters and cost trackers.

        Args:
            agent_name: Identifier for the agent (e.g., 'Verification_Agent').
            model_name: The LLM backbone to route requests to.
            temperature: Sampling temperature (lower is better for factual KGC).
        """
        self.agent_name = agent_name
        self.model_name = model_name
        self.temperature = temperature
        
        # Academic Cost Tracking (Crucial for WWW/KDD papers)
        self.total_tokens_used = 0
        self.total_api_calls = 0

    def _call_llm(self, prompt: str, max_retries: int = 3) -> str:
        """
        A robust wrapper for LLM API calls with backoff and error handling.
        
        Args:
            prompt: The formatted prompt string.
            max_retries: Number of attempts before failing gracefully.
            
        Returns:
            The string response from the LLM.
        """
        # Note: In a production environment, you would use the official openai or 
        # litellm SDK here. For the skeleton, we simulate the LLM interaction.
        # import openai
        
        attempt = 0
        while attempt < max_retries:
            try:
                # --- Simulated API Call Start ---
                logger.debug(f"[{self.agent_name}] Sending prompt to {self.model_name}...")
                
                # Mock token calculation (1 word ~= 1.3 tokens)
                estimated_tokens = int(len(prompt.split()) * 1.3) + 50 
                self.total_tokens_used += estimated_tokens
                self.total_api_calls += 1
                
                # Mock response structure based on the subclass's focus
                simulated_response = self._generate_mock_response(prompt)
                # --- Simulated API Call End ---
                
                return simulated_response

            except Exception as e:
                attempt += 1
                logger.warning(f"[{self.agent_name}] API call failed (Attempt {attempt}/{max_retries}): {e}")
                time.sleep(2 ** attempt) # Exponential backoff
                
        logger.error(f"[{self.agent_name}] Fatal: LLM call failed after {max_retries} retries.")
        return '{"Error": "API Timeout"}'

    @abstractmethod
    def analyze_fact(self, fact: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Core abstract method. Every specialized agent MUST implement this.
        
        Args:
            fact: The incoming knowledge triple from the stream.
            context: Environmental context (e.g., current graph state, retrieved documents).
            
        Returns:
            A structured JSON dictionary containing the agent's Toulmin argument.
        """
        pass

    def get_cost_report(self) -> Dict[str, Any]:
        """Returns the token usage statistics for academic evaluation."""
        return {
            "Agent": self.agent_name,
            "Total_Calls": self.total_api_calls,
            "Total_Tokens": self.total_tokens_used
        }

    def _generate_mock_response(self, prompt: str) -> str:
        """Internal mock generator for structural testing without burning API credits."""
        if "Ontology" in self.agent_name:
            return '{"Claim": "Reject", "Rebuttal": "Topological Conflict"}'
        elif "Verification" in self.agent_name:
            return '{"Claim": "Accept", "Data": "Found evidence in external source."}'
        return "{}"