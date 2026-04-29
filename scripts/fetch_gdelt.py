"""
Real GDELT Dataset Fetcher and Formatter.
Downloads the standard GDELT benchmark dataset (commonly used in TKGC) 
and formats it into the StreamKGC JSONL standard.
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

def fetch_and_format_gdelt():
    # 学术界常用的 GDELT 公开预处理版本
    url = "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/GDELT/train.txt"
    output_path = Path("data/raw/gdelt_raw.jsonl")
    
    proxies = {
        "http": os.getenv("HTTP_PROXY"),
        "https": os.getenv("HTTPS_PROXY")
    }
    
    logger.info(f"Downloading real GDELT dataset from {url}...")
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
    
    # GDELT 的基准时间通常设定为 2018-01-01 (具体视截取版本而定，这里统一映射)
    base_date = datetime(2018, 1, 1)
    
    valid_facts = 0
    with open(output_path, 'w', encoding='utf-8') as f:
        # 同样截取前 10,000 条数据进行实验
        for line in lines[:10000]:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                subject, relation, obj, time_id = parts[0], parts[1], parts[2], parts[3]
                
                # 将 Time ID 转换为真实日期
                try:
                    days_offset = int(time_id)
                    actual_date = base_date + timedelta(days=days_offset)
                    timestamp = actual_date.strftime("%Y-%m-%d")
                except ValueError:
                    timestamp = time_id 
                
                fact = {
                    "subject": subject,
                    "relation": relation,
                    "object": obj,
                    "timestamp": timestamp,
                    "ground_truth": True
                }
                f.write(json.dumps(fact) + '\n')
                valid_facts += 1

    logger.info(f"Successfully formatted and saved {valid_facts} GDELT facts to {output_path}")

if __name__ == "__main__":
    fetch_and_format_gdelt()