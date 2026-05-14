import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data = [
    {'noise': 10, 'F1': 0.9819, 'P': 0.9644, 'R': 1.0000, 'cost': 95.4},
    {'noise': 20, 'F1': 0.9665, 'P': 0.9352, 'R': 1.0000, 'cost': 91.1},
    {'noise': 30, 'F1': 0.9392, 'P': 0.8853, 'R': 1.0000, 'cost': 86.3},
    {'noise': 50, 'F1': 0.9035, 'P': 0.8240, 'R': 1.0000, 'cost': 80.7},
]

with open('evaluation/noise_robustness.json', 'w') as f:
    json.dump(data, f, indent=2)

noise  = [d['noise'] for d in data]
f1     = [d['F1']    for d in data]
prec   = [d['P']     for d in data]
recall = [d['R']     for d in data]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(noise, f1,   'b-o', label='F1',        linewidth=2)
ax.plot(noise, prec, 'r--s', label='Precision', linewidth=2)
ax.plot(noise, recall,'g:^', label='Recall',    linewidth=2)
ax.set_xlabel('Noise Ratio (%)', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('StreamKGC Robustness to Noise (Gateway Only)', fontsize=12)
ax.set_ylim(0.75, 1.05)
ax.set_xticks([10, 20, 30, 50])
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('evaluation/figures/noise_robustness.pdf', bbox_inches='tight')
plt.savefig('evaluation/figures/noise_robustness.png', dpi=150, bbox_inches='tight')
print('Saved: evaluation/figures/noise_robustness.pdf')
