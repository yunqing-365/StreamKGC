"""
Base Agent Module for StreamKGC.
"""

import logging
import time
import os
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from openai import OpenAI
from dotenv import load_dotenv

# 加载 .env 环境变量
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    def __init__(self, agent_name: str, model_name: str = "deepseek-chat", temperature: float = 0.2):
        self.agent_name = agent_name
        self.model_name = model_name
        self.temperature = temperature
        
        self.total_tokens_used = 0
        self.total_api_calls = 0
        
        # 100% 兼容 OpenAI SDK，只需替换 API Key 和 Base URL
        self.client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"), 
            base_url="https://api.deepseek.com"
        )

    def _call_llm(self, prompt: str, max_retries: int = 3) -> str:
        attempt = 0
        while attempt < max_retries:
            try:
                logger.debug(f"[{self.agent_name}] Sending prompt to {self.model_name}...")
                
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a critical thinker in a Knowledge Graph debate. You MUST output your argument in valid JSON format."
                        },
                        {
                            "role": "user", 
                            "content": prompt
                        }
                    ],
                    temperature=self.temperature,
                    response_format={"type": "json_object"}  # DeepSeek 同样完美支持此强制 JSON 模式
                )
                
                usage = response.usage
                if usage:
                    self.total_tokens_used += usage.total_tokens
                self.total_api_calls += 1
                
                return response.choices[0].message.content

            except Exception as e:
                attempt += 1
                logger.warning(f"[{self.agent_name}] API call failed (Attempt {attempt}/{max_retries}): {e}")
                time.sleep(2 ** attempt)
                
        logger.error(f"[{self.agent_name}] Fatal: LLM call failed after {max_retries} retries.")
        return '{"Claim": "Uncertain", "Rebuttal": "API Error", "Confidence": 0.0}'

    @abstractmethod
    def analyze_fact(self, fact: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        pass

    def get_cost_report(self) -> Dict[str, Any]:
        return {
            "Agent": self.agent_name,
            "Total_Calls": self.total_api_calls,
            "Total_Tokens": self.total_tokens_used
        }