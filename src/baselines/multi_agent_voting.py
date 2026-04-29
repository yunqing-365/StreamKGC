"""
Baseline 3: Multi-Agent Voting
3 identical LLMs process the same fact independently.
The final decision is made by majority voting (>=2 Accepts).
Simulates blind consensus without specialized roles or structural constraints.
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

class MultiAgentVotingBaseline:
    def __init__(self, num_agents=3, model_name="deepseek-chat"):
        self.client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
        self.num_agents = num_agents
        self.model_name = model_name
        self.accepted_facts = []
        self.api_calls = 0

    def _single_agent_vote(self, fact: dict, agent_id: int) -> bool:
        """单体智能体投票"""
        self.api_calls += 1
        prompt = f"""
        You are Expert Agent #{agent_id} in a Knowledge Graph voting committee.
        Evaluate the following fact:
        Subject: {fact['subject']}
        Relation: {fact['relation']}
        Object: {fact['object']}
        
        Is this fact true based on your internal knowledge?
        Respond in JSON format: {{"rationale": "brief reasoning", "vote": "ACCEPT" or "REJECT"}}
        """
        try:
            # 提高一点 temperature 让不同 Agent 产生些微不同的思考
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.4, 
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            return result.get("vote") == "ACCEPT"
        except Exception as e:
            logger.error(f"Agent {agent_id} API Call Failed: {e}")
            return False

    def process_fact(self, fact: dict) -> bool:
        """执行多数决投票"""
        accept_votes = 0
        logger.info(f"--- Voting started for: {fact['subject']} {fact['relation']} {fact['object']} ---")
        
        for i in range(self.num_agents):
            vote = self._single_agent_vote(fact, i+1)
            if vote:
                accept_votes += 1
            logger.info(f"Agent #{i+1} voted: {'ACCEPT' if vote else 'REJECT'}")
            
        # 少数服从多数
        final_decision = accept_votes >= (self.num_agents / 2)
        logger.info(f"Final Committee Decision: {'ACCEPT' if final_decision else 'REJECT'} ({accept_votes}/{self.num_agents})")
        return final_decision

    def run_stream(self, stream_path: Path, output_path: Path):
        logger.info(f"Running Baseline: Multi-Agent Voting ({self.num_agents} Agents) on {stream_path}")
        with open(stream_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            if not line.strip(): continue
            fact = json.loads(line)
            
            is_accepted = self.process_fact(fact)
            if is_accepted:
                self.accepted_facts.append(fact)
                
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for fact in self.accepted_facts:
                f.write(json.dumps(fact) + '\n')
                
        logger.info(f"Baseline completed. Total APIs called: {self.api_calls}")

if __name__ == "__main__":
    baseline = MultiAgentVotingBaseline()
    input_stream = Path("data/streaming/adversarial_stream.jsonl")
    output_graph = Path("data/processed/voting_output_graph.jsonl")
    
    baseline.run_stream(input_stream, output_graph)