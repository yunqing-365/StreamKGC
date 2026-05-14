import sys, json
sys.path.insert(0, '.')
from pathlib import Path
from src.env.streaming_env import StreamingEnvironment

def evaluate(output_path, stream_path):
    stream = [json.loads(l) for l in open(stream_path, encoding='utf-8') if l.strip()]
    output = [json.loads(l) for l in open(output_path, encoding='utf-8') if l.strip()]
    key = lambda f: (f['subject'], f['relation'], f['object'])
    out_keys = {key(f) for f in output}
    n_pos = sum(1 for f in stream if f.get('ground_truth', True))
    tp = sum(1 for f in stream if key(f) in out_keys and f.get('ground_truth', True))
    fp = sum(1 for f in stream if key(f) in out_keys and not f.get('ground_truth', True))
    fn = n_pos - tp
    p  = tp/(tp+fp) if tp+fp else 0
    r  = tp/(tp+fn) if tp+fn else 0
    f1 = 2*p*r/(p+r) if p+r else 0
    return {'P':p,'R':r,'F1':f1,'cost':len(output)/len(stream),
            'accepted':len(output),'total':len(stream),'tp':tp,'fp':fp,'fn':fn}

print(f'{"Noise%":<8}{"F1":>7}{"Prec":>7}{"Rec":>7}{"Cost":>8}{"TP":>6}{"FP":>6}{"FN":>6}')
print('-'*60)

for ratio in [10, 20, 30, 50]:
    stream_path = f'data/streaming/adversarial_{ratio}pct.jsonl'
    full = [json.loads(l) for l in open(stream_path, encoding='utf-8') if l.strip()]
    sample = full[:1000]
    sample_path = f'data/streaming/sample_{ratio}pct.jsonl'
    with open(sample_path, 'w') as f:
        for line in sample:
            f.write(json.dumps(line) + '\n')

    out_path = Path(f'data/processed/noise_streamkgc_{ratio}pct.jsonl')
    env = StreamingEnvironment(tau_accept=0.8, tau_reject=0.35, seed=42)
    env.load_base_graph(Path('data/processed/base_graph.jsonl'))
    env.run_stream(Path(sample_path), out_path)
    r2 = evaluate(out_path, sample_path)
    print(f'{ratio}%{"":<5} {r2["F1"]:>7.4f}{r2["P"]:>7.4f}{r2["R"]:>7.4f}'
          f'{r2["cost"]*100:>7.1f}%{r2["tp"]:>6}{r2["fp"]:>6}{r2["fn"]:>6}')

print('\nDone.')
