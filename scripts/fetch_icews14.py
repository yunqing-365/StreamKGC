"""
Real ICEWS14 Dataset Fetcher and Formatter.
Downloads the standard ICEWS14 benchmark dataset from public academic repositories
and formats it into our StreamKGC JSONL standard, decoding the time IDs.
"""

import os
import requests
import json
import logging
from pathlib import Path
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

def fetch_and_format_icews():
    url = "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/ICEWS14/train.txt"
    output_path = Path("data/raw/icews14_raw.jsonl")
    
    proxies = {
        "http": os.getenv("HTTP_PROXY"),
        "https": os.getenv("HTTPS_PROXY")
    }
    
    logger.info(f"Downloading real ICEWS14 dataset from {url}...")
    try:
        response = requests.get(url, proxies=proxies, timeout=30)
        response.raise_for_status()
        raw_text = response.text
    except Exception as e:
        logger.error(f"Download failed. Error: {e}")
        return

    lines = raw_text.strip().split('\n')
    logger.info(f"Successfully downloaded {len(lines)} raw facts. Formatting...")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # ICEWS14 起始日期为 2014年1月1日
    base_date = datetime(2014, 1, 1)
    
    valid_facts = 0
    with open(output_path, 'w', encoding='utf-8') as f:
        # 截取前 10,000 条真实数据进行大规模实验
        for line in lines[:10000]:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                subject, relation, obj, time_id = parts[0], parts[1], parts[2], parts[3]
                
                # [核心修复]: 将 Time ID (如 '0') 转换为真实日期 (如 '2014-01-01')
                try:
                    days_offset = int(time_id)
                    actual_date = base_date + timedelta(days=days_offset)
                    timestamp = actual_date.strftime("%Y-%m-%d")
                except ValueError:
                    timestamp = time_id # 兜底逻辑
                
                fact = {
                    "subject": subject,
                    "relation": relation,
                    "object": obj,
                    "timestamp": timestamp,
                    "ground_truth": True
                }
                f.write(json.dumps(fact) + '\n')
                valid_facts += 1

    logger.info(f"Successfully formatted and saved {valid_facts} real facts to {output_path}")

if __name__ == "__main__":
    fetch_and_format_icews()