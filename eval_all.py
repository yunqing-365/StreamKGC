import sys
sys.path.insert(0, '.')
from pathlib import Path
from scripts.run_all_evaluations import evaluate_system, get_ground_truth

stream_path = Path('data/streaming/adversarial_stream.jsonl')
gt_set = get_ground_truth(stream_path)
total = sum(1 for l in open(stream_path, encoding='utf-8') if l.strip())

systems = [
    ('Vanilla_LLM',      Path('data/processed/vanilla_output_graph.jsonl'),      500),
    ('Self_Refine',      Path('data/processed/self_refine_output_graph.jsonl'),   1000),
    ('Multi_Agent_Vote', Path('data/processed/voting_output_graph.jsonl'),        1500),
    ('Single_RAG',       Path('data/processed/single_rag_output_graph.jsonl'),    1500),
    ('StreamKGC',        Path('data/processed/stream_output_seed_42.jsonl'),      58),
    ('Ablation_NoGW',    Path('data/processed/ablation_no_gateway.jsonl'),        500),
    ('Ablation_NoQZ',    Path('data/processed/ablation_no_quarantine.jsonl'),     55),
]

print('System               | F1     | Precision | Recall | Cost Rate')
print('-' * 65)
for name, path, api_calls in systems:
    if path.exists():
        res = evaluate_system(name, path, gt_set, api_calls, total)
        print(name.ljust(20), '|', str(round(res['F1-Score'],4)).ljust(6), '|', str(round(res['Precision'],4)).ljust(9), '|', str(round(res['Recall'],4)).ljust(6), '|', res['Cost Rate'])
    else:
        print(name.ljust(20), '| 文件不存在')
