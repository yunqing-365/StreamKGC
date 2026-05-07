"""
Base Agent Module for StreamKGC.
"""

import logging
import os
from abc import ABC, abstractmethod
from typing import Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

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
        
        # 100% 兼容 OpenAI SDK
        self.client = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"), 
            base_url="https://api.deepseek.com"
        )

    # 工业级重试装饰器：指数退避，最多重试6次，单次等待上限60秒
    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=60), 
        stop=stop_after_attempt(6),
        retry=retry_if_exception_type(Exception),
        reraise=True
    )
    def _robust_llm_call(self, prompt: str):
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
            response_format={"type": "json_object"}
        )
        return response

    def _call_llm(self, prompt: str) -> str:
        try:
            response = self._robust_llm_call(prompt)
            usage = response.usage
            if usage:
                self.total_tokens_used += usage.total_tokens
            self.total_api_calls += 1
            
            return response.choices[0].message.content

        except Exception as e:
            logger.error(f"[{self.agent_name}] Fatal: LLM call failed after max retries. Error: {e}")
            # 优雅降级，防止主程序崩溃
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