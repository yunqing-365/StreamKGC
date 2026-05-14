import json

tau_data = json.load(open('evaluation/tau_sweep.json'))
tau_data.sort(key=lambda d: d['tau'])

print('=== TAU SWEEP (Table 3) ===')
print('tau    F1      Prec    Rec     Cost    Savings')
print('-'*55)
for d in tau_data:
    savings = (1 - d['cost']) * 100
    print(f'{d["tau"]:.2f}   {d["F1"]:.4f}  {d["P"]:.4f}  {d["R"]:.4f}  {d["cost"]*100:.1f}%   {savings:.1f}%')

# 正确的 Pareto 分析：计算相邻点的边际代价
print('\n=== Marginal Analysis ===')
print('tau↑   ΔF1      ΔCost    F1-loss per 1% cost-save')
print('-'*55)
for i in range(1, len(tau_data)):
    prev, curr = tau_data[i-1], tau_data[i]
    df1   = curr['F1']  - prev['F1']     # 负数 = F1下降
    dcost = (curr['cost'] - prev['cost']) * 100  # 负数 = 成本下降
    ratio = abs(df1 / dcost) if dcost != 0 else float('inf')
    marker = ' ← ELBOW' if abs(df1) > 0.01 else ''
    print(f'{prev["tau"]:.2f}→{curr["tau"]:.2f}  {df1:+.4f}  {dcost:+.1f}%    {ratio:.5f}{marker}')

print('\n→ 推荐 tau=0.85: F1 与 0.80 完全相同，再便宜 1.2%')
print('→ tau=0.90 是真正的悬崖：F1 跌 0.016，是上一步的 8 倍损失')
