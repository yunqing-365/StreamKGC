"""
Ontology Agent Module for StreamKGC.

This agent acts as the 'Institutional Memory' of the Knowledge Graph.
It evaluates new facts against existing ontological constraints and 
topological structures, formulating arguments using the Toulmin model.
"""

import json
import logging
from typing import Dict, Any, List
from .base_agent import BaseAgent

logger = logging.getLogger(__name__)

class OntologyAgent(BaseAgent):
    """
    Agent responsible for maintaining structural integrity and 
    logical consistency of the Knowledge Graph.
    """

    def __init__(self, agent_name: str = "Ontology_Guardian", model_name: str = "deepseek-chat"):
        super().__init__(agent_name, model_name)
        
        # Define functional constraints: relations that typically have 1-to-1 or 1-to-N mapping
        # In a full research setup, these would be loaded from an OWL/RDF ontology file.
        self.functional_relations = {
            "CEO_of": "A company usually has only one CEO at a specific time.",
            "Capital_of": "A country/region has only one capital city.",
            "Born_in": "An individual can only have one birth location."
        }

    def _check_topological_conflict(self, fact: Dict[str, Any], context: Dict[str, Any]) -> List[str]:
        """
        Performs a look-up in the existing graph context to find logical violations.
        """
        conflicts = []
        relation = fact.get("relation")
        subject = fact.get("subject")
        
        # Check if the relation is functional and if a conflict exists in the base_graph context
        if relation in self.functional_relations:
            existing_facts = context.get("historical_facts", [])
            for old_fact in existing_facts:
                if old_fact["subject"] == subject and old_fact["relation"] == relation:
                    if old_fact["object"] != fact["object"]:
                        conflicts.append(
                            f"Existing record shows {subject} is already {relation} {old_fact['object']}. "
                            f"Constraint: {self.functional_relations[relation]}"
                        )
        return conflicts

    def analyze_fact(self, fact: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyzes a new fact and produces a Toulmin-structured argument.
        """
        conflicts = self._check_topological_conflict(fact, context)
        
        # Construct the prompt specifically for the Toulmin structure
        prompt = self._construct_toulmin_prompt(fact, conflicts)
        
        # Call the LLM (BaseAgent handles the tracking and simulation)
        llm_response_raw = self._call_llm(prompt)
        
        try:
            argument = json.loads(llm_response_raw)
        except json.JSONDecodeError:
            logger.error(f"[{self.agent_name}] Failed to parse Toulmin response.")
            argument = {"Claim": "Reject", "Rebuttal": "Invalid Response Format"}

        return argument

    def _construct_toulmin_prompt(self, fact: Dict[str, Any], conflicts: List[str]) -> str:
        """
        Constructs a structured prompt to force the LLM to think in Toulmin terms.
        """
        conflict_str = "\n".join(conflicts) if conflicts else "No direct violations found."
        
        return f"""
        Analyze the following new knowledge triple based on graph constraints.
        New Fact: {fact}
        Topological Context: {conflict_str}

        You must respond in JSON format with the following Toulmin Argumentation structure:
        - Claim: (Accept/Reject/Quarantine)
        - Data: (The evidence or facts used to support the claim)
        - Warrant: (The logical bridge connecting Data to Claim)
        - Rebuttal: (Conditions or counter-arguments that would invalidate the claim)
        
        Focus on structural consistency and ontological rules.
        """

# Example usage for testing (if run directly)
if __name__ == "__main__":
    agent = OntologyAgent()
    sample_fact = {"subject": "OpenAI", "relation": "CEO_of", "object": "Sam Altman", "timestamp": "2024"}
    sample_context = {
        "historical_facts": [
            {"subject": "OpenAI", "relation": "CEO_of", "object": "Mira Murati", "timestamp": "2023"}
        ]
    }
    result = agent.analyze_fact(sample_fact, sample_context)
    print(json.dumps(result, indent=2))