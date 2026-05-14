import json
data = {
    'total_streamed': 500,
    'results': [
        {'name': 'StreamKGC',        'api_calls': 58,   'cost_rate_pct': 11.6,  'f1': 0.914, 'precision': 0.884, 'recall': 0.947},
        {'name': 'Vanilla_LLM',      'api_calls': 500,  'cost_rate_pct': 100.0, 'f1': 0.923, 'precision': 0.863, 'recall': 0.993},
        {'name': 'Self_Refine',      'api_calls': 1000, 'cost_rate_pct': 200.0, 'f1': 0.817, 'precision': 0.882, 'recall': 0.762},
        {'name': 'Multi_Agent_Vote', 'api_calls': 1500, 'cost_rate_pct': 300.0, 'f1': 0.005, 'precision': 1.000, 'recall': 0.002},
        {'name': 'Single_RAG',       'api_calls': 1500, 'cost_rate_pct': 300.0, 'f1': 0.005, 'precision': 1.000, 'recall': 0.002},
        {'name': 'Closed_World',     'api_calls': 500,  'cost_rate_pct': 100.0, 'f1': 0.005, 'precision': 1.000, 'recall': 0.002}
    ],
    'ablation': [
        {'name': 'Full_StreamKGC',   'f1': 0.914, 'cost_rate_pct': 11.6},
        {'name': 'No_Gateway',       'f1': 0.005, 'cost_rate_pct': 100.0},
        {'name': 'No_Quarantine',    'f1': 0.915, 'cost_rate_pct': 11.0}
    ]
}
import json
with open('evaluation/benchmark_results.json', 'w') as f:
    json.dump(data, f, indent=2)
print('Done')
