import sys, json
sys.path.insert(0, '.')
from pathlib import Path

stream = 'data/streaming/adversarial_stream.jsonl'
stream_data = [json.loads(l) for l in open(stream, encoding='utf-8') if l.strip()]
n_pos = sum(1 for f in stream_data if f['ground_truth'])

def evaluate(output_path):
    output = [json.loads(l) for l in open(output_path, encoding='utf-8') if l.strip()]
    ids = {f['id'] for f in output}
    tp = sum(1 for f in stream_data if f['id'] in ids and f['ground_truth'])
    fp = sum(1 for f in stream_data if f['id'] in ids and not f['ground_truth'])
    fn = n_pos - tp
    p = tp/(tp+fp) if tp+fp else 0
    r = tp/(tp+fn) if tp+fn else 0
    f1 = 2*p*r/(p+r) if p+r else 0
    cost = len(output)/len(stream_data)
    return p, r, f1, cost

from src.env.streaming_env import StreamingEnvironment

results = []
for tau in [0.60, 0.70, 0.80, 0.85, 0.90, 0.95]:
    env = StreamingEnvironment(tau_accept=tau, tau_reject=0.35, seed=42)
    out = Path(f'data/processed/sweep_tau_{int(tau*100)}.jsonl')
    env.load_base_graph(Path('data/processed/base_graph.jsonl'))
    env.run_stream(Path(stream), out)
    p, r, f1, cost = evaluate(out)
    results.append((tau, p, r, f1, cost))
    print(f'tau={tau:.2f} | P={p:.4f} R={r:.4f} F1={f1:.4f} Cost={cost*100:.1f}%')

import json
with open('evaluation/tau_sweep.json','w') as f:
    json.dump([{'tau':t,'P':p,'R':r,'F1':f1,'cost':c} for t,p,r,f1,c in results], f, indent=2)
print('Done. Saved to evaluation/tau_sweep.json')
