"""
Temporal Data Slicer for Streaming KGC.

This module loads raw temporal knowledge graph data (quadruples),
sorts it strictly by chronological order, and splits it into a static 
base graph and a sequential streaming dataset.
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Tuple

# Configure academic-standard logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

class TemporalDataSlicer:
    """Handles chronological sorting and splitting of temporal KG data."""

    def __init__(self, raw_data_path: str, output_dir: str, split_date: str, time_format: str = "%Y-%m-%d"):
        """
        Initializes the slicer.

        Args:
            raw_data_path: Path to the raw JSONL data file.
            output_dir: Directory to save the processed splits.
            split_date: The temporal boundary for splitting (e.g., '2014-09-30').
            time_format: The format of the timestamps in the dataset.
        """
        self.raw_data_path = Path(raw_data_path)
        self.output_dir = Path(output_dir)
        self.time_format = time_format
        
        try:
            self.split_timestamp = datetime.strptime(split_date, self.time_format)
        except ValueError as e:
            logger.error(f"Invalid split_date format. Expected {self.time_format}")
            raise e

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_and_sort_data(self) -> List[Dict[str, Any]]:
        """Loads data from JSONL and sorts it chronologically."""
        if not self.raw_data_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {self.raw_data_path}")

        logger.info(f"Loading raw data from {self.raw_data_path}...")
        dataset = []
        with open(self.raw_data_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    # Validate required keys
                    if not all(k in record for k in ("subject", "relation", "object", "timestamp")):
                        logger.warning(f"Line {line_num} missing required keys. Skipping.")
                        continue
                    
                    # Parse timestamp for sorting
                    record['_dt'] = datetime.strptime(record["timestamp"], self.time_format)
                    dataset.append(record)
                except json.JSONDecodeError:
                    logger.warning(f"Line {line_num} is not valid JSON. Skipping.")

        logger.info(f"Successfully loaded {len(dataset)} records. Sorting chronologically...")
        dataset.sort(key=lambda x: x['_dt'])
        return dataset

    def split_and_save(self, dataset: List[Dict[str, Any]]) -> Tuple[int, int]:
        """Splits the dataset based on the split_date and saves to disk."""
        base_graph_path = self.output_dir / "base_graph.jsonl"
        stream_data_path = self.output_dir / "streaming_data.jsonl"

        base_count = 0
        stream_count = 0

        logger.info(f"Splitting data at temporal boundary: {self.split_timestamp.strftime(self.time_format)}")

        with open(base_graph_path, 'w', encoding='utf-8') as f_base, \
             open(stream_data_path, 'w', encoding='utf-8') as f_stream:
            
            for record in dataset:
                dt = record.pop('_dt') # Remove the temporary datetime object before saving
                
                # Standardize format and add ground_truth tag
                standardized_record = {
                    "id": f"fact_{base_count + stream_count}",
                    "subject": record["subject"],
                    "relation": record["relation"],
                    "object": record["object"],
                    "timestamp": record["timestamp"],
                    "ground_truth": True  # Default to True, noise injected later
                }

                if dt <= self.split_timestamp:
                    f_base.write(json.dumps(standardized_record) + '\n')
                    base_count += 1
                else:
                    f_stream.write(json.dumps(standardized_record) + '\n')
                    stream_count += 1

        logger.info(f"Saved {base_count} records to {base_graph_path}")
        logger.info(f"Saved {stream_count} records to {stream_data_path}")
        
        return base_count, stream_count

def main():
    parser = argparse.ArgumentParser(description="Chronological Slicer for Temporal KGC Datasets.")
    parser.add_argument("--raw_data", type=str, required=True, help="Path to raw JSONL dataset.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save splits.")
    parser.add_argument("--split_date", type=str, required=True, help="Date to split Base Graph and Stream (e.g., 2014-09-30).")
    parser.add_argument("--time_format", type=str, default="%Y-%m-%d", help="Format of the timestamp string.")

    args = parser.parse_args()

    slicer = TemporalDataSlicer(
        raw_data_path=args.raw_data,
        output_dir=args.output_dir,
        split_date=args.split_date,
        time_format=args.time_format
    )

    dataset = slicer.load_and_sort_data()
    slicer.split_and_save(dataset)
    logger.info("Temporal slicing completed successfully.")

if __name__ == "__main__":
    main()