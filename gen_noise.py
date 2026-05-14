import sys
sys.path.insert(0, '.')
from pathlib import Path
from src.data.noise_injector import NoiseInjector

base = Path('data/raw/icews14_raw.jsonl')

for ratio in [0.10, 0.20, 0.30, 0.50]:
    out = Path(f'data/streaming/adversarial_{int(ratio*100)}pct.jsonl')
    if out.exists():
        print(f'Already exists: {out}')
        continue
    inj = NoiseInjector(noise_ratio=ratio, random_seed=42)
    inj.process_stream(base, out)
    lines = sum(1 for l in open(out) if l.strip())
    print(f'Generated {out} ({lines} facts, {ratio*100:.0f}% noise)')

print('Done.')
