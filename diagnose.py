import sys, json
sys.path.insert(0, '.')
from pathlib import Path

files = {
    'vanilla_output_graph':    'data/processed/vanilla_output_graph.jsonl',
    'self_refine_output':      'data/processed/self_refine_output_graph.jsonl',
    'voting_output':           'data/processed/voting_output_graph.jsonl',
    'single_rag_output':       'data/processed/single_rag_output_graph.jsonl',
    'streamkgc_output':        'data/processed/stream_output_seed_42.jsonl',
    'adversarial_stream':      'data/streaming/adversarial_stream.jsonl',
}

for name, path in files.items():
    lines = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    print(f'\n=== {name} ({len(lines)} lines) ===')
    if lines:
        print('Keys:', list(lines[0].keys()))
        print('Sample:', json.dumps(lines[0], ensure_ascii=False)[:200])
