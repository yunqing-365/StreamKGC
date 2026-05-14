import sys, json
sys.path.insert(0, '.')
from pathlib import Path

def evaluate(name, output_path, stream_path):
    stream = [json.loads(l) for l in open(stream_path, encoding='utf-8') if l.strip()]
    output = [json.loads(l) for l in open(output_path, encoding='utf-8') if l.strip()]
    
    total_positives = sum(1 for f in stream if f['ground_truth'] == True)
    accepted_ids = {f['id'] for f in output}
    
    tp = sum(1 for f in stream if f['id'] in accepted_ids and f['ground_truth'] == True)
    fp = sum(1 for f in stream if f['id'] in accepted_ids and f['ground_truth'] == False)
    fn = sum(1 for f in stream if f['id'] not in accepted_ids and f['ground_truth'] == True)
    
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0
    cost = len(output) / len(stream)
    
    print(f'{name:<20} | TP={tp:3d} FP={fp:3d} FN={fn:3d} | '
          f'P={prec:.4f} R={rec:.4f} F1={f1:.4f} | '
          f'Accepted={len(output)}/{len(stream)}')
    return {'name':name,'tp':tp,'fp':fp,'fn':fn,'prec':prec,'rec':rec,'f1':f1}

stream = 'data/streaming/adversarial_stream.jsonl'
stream_data = [json.loads(l) for l in open(stream, encoding='utf-8') if l.strip()]
n_true  = sum(1 for f in stream_data if f['ground_truth'] == True)
n_false = sum(1 for f in stream_data if f['ground_truth'] == False)
print(f'Stream: {len(stream_data)} total | {n_true} clean | {n_false} noise ({n_false/len(stream_data)*100:.1f}%)\n')
print(f'{"System":<20} | Confusion Matrix       | Metrics                     | Acceptance')
print('-'*85)

systems = [
    ('Vanilla_LLM',      'data/processed/vanilla_output_graph.jsonl'),
    ('Self_Refine',      'data/processed/self_refine_output_graph.jsonl'),
    ('Multi_Agent_Vote', 'data/processed/voting_output_graph.jsonl'),
    ('Single_RAG',       'data/processed/single_rag_output_graph.jsonl'),
    ('StreamKGC',        'data/processed/stream_output_seed_42.jsonl'),
]
for name, path in systems:
    evaluate(name, path, stream)
