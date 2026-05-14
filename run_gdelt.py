import sys, json
sys.path.insert(0, '.')
from pathlib import Path
from src.env.streaming_env import StreamingEnvironment

env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.4, seed=42)
env.load_base_graph(Path('data/processed_gdelt/base_graph.jsonl'))
env.run_stream(
    Path('data/streaming/gdelt_adversarial_stream.jsonl'),
    Path('data/processed/gdelt_streamkgc_output.jsonl')
)
