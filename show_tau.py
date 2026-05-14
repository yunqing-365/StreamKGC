import json
data = json.load(open('evaluation/tau_sweep.json'))
print('tau    F1      Prec    Rec     Cost')
print('-'*45)
for d in data:
    print(f'{d["tau"]:.2f}   {d["F1"]:.4f}  {d["P"]:.4f}  {d["R"]:.4f}  {d["cost"]*100:.1f}%')
