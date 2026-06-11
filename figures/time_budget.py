"""
Figure: E2E time budget breakdown (LLM generation vs. sandbox provision vs. sandbox exec).
"""
import csv, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), '..', '..', 'results')

EXPERIMENTS = [
    ('no_prefix_cache_llama_final/no_prefix_cache_llama_final.csv', 'Llama\nNo Cache'),
    ('with_prefix_cache_llama_final/with_prefix_cache_llama_final.csv', 'Llama\nCache'),
    ('no_prefix_cache_qwen_final2/no_prefix_cache_qwen_final2.csv', 'Qwen\nNo Cache'),
    ('with_prefix_cache_qwen_final/with_prefix_cache_qwen_final.csv', 'Qwen\nCache'),
]

labels, gen_pcts, prov_pcts, exec_pcts = [], [], [], []

for rel_path, label in EXPERIMENTS:
    rows = list(csv.DictReader(open(os.path.join(BASE, rel_path))))
    cves = {}
    for r in rows:
        rid = r['run_id']
        if rid not in cves:
            cves[rid] = r
    total_e2e = sum(float(r['e2e_latency_s']) for r in cves.values() if r['e2e_latency_s'])
    total_gen = sum(float(r['generation_time_s']) for r in rows if r.get('generation_time_s') and r['generation_time_s'])
    total_prov = sum(float(r['provisioning_ms'])/1000 for r in rows if r.get('provisioning_ms') and r['provisioning_ms'])
    total_exec = sum(float(r['execution_ms'])/1000 for r in rows if r.get('execution_ms') and r['execution_ms'])
    labels.append(label)
    gen_pcts.append(total_gen / total_e2e * 100)
    prov_pcts.append(total_prov / total_e2e * 100)
    exec_pcts.append(total_exec / total_e2e * 100)

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8, 4))
b1 = ax.bar(x, gen_pcts, label='LLM Generation', color='#4c8dc9', alpha=0.85)
b2 = ax.bar(x, prov_pcts, bottom=gen_pcts, label='Sandbox Provision', color='#f0a050', alpha=0.85)
b3 = ax.bar(x, exec_pcts, bottom=[g+p for g,p in zip(gen_pcts, prov_pcts)], label='Sandbox Execution', color='#6abf69', alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel('% of Total E2E Time')
ax.set_title('E2E Time Budget by Component and Experiment Condition')
ax.legend(loc='upper right', fontsize=9)
ax.set_ylim(0, 120)

for bar_group, vals, bottoms in [
    (b1, gen_pcts, [0]*4),
    (b2, prov_pcts, gen_pcts),
    (b3, exec_pcts, [g+p for g,p in zip(gen_pcts, prov_pcts)])
]:
    for bar, val, bot in zip(bar_group, vals, bottoms):
        if val > 5:
            ax.text(bar.get_x() + bar.get_width()/2, bot + val/2,
                    f'{val:.0f}%', ha='center', va='center', fontsize=9, color='white', fontweight='bold')

fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), 'time_budget.png'), dpi=150, bbox_inches='tight')
print('Saved time_budget.png')
