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
            'tp':tp,'fp':fp,'fn':fn,'accepted':len(output),'total':len(stream)}

print('Noise%   F1      Prec    Rec     Cost    TP    FP    FN')
print('-'*65)

for ratio in [10, 20, 30, 50]:
    stream_path = f'data/streaming/sample_{ratio}pct.jsonl'
    out_path = Path(f'data/processed/noise_gw_{ratio}pct.jsonl')

    # tau_reject = tau_accept → 不确定区间为零，无 Arena 调用，纯网关
    env = StreamingEnvironment(
        tau_accept=0.80,
        tau_reject=0.80,
        seed=42
    )
    env.load_base_graph(Path('data/processed/base_graph.jsonl'))
    env.run_stream(Path(stream_path), out_path)

    r = evaluate(out_path, stream_path)
    print(f'{ratio}%{"":<5} {r["F1"]:.4f}  {r["P"]:.4f}  {r["R"]:.4f}  '
          f'{r["cost"]*100:.1f}%  {r["tp"]:4d}  {r["fp"]:4d}  {r["fn"]:4d}')

print('\nDone.')
