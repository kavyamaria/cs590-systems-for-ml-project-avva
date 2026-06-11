"""
Figure: TTFT (Time to First Token) by node and caching condition.
Reads directly from project/results/ CSVs.
"""
import csv, os, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), '..', '..', 'results')

EXPERIMENTS = {
    'no_cache_llama':   ('no_prefix_cache_llama_final/no_prefix_cache_llama_final.csv', 'Llama', 'No Cache'),
    'cache_llama':      ('with_prefix_cache_llama_final/with_prefix_cache_llama_final.csv', 'Llama', 'Cache'),
    'no_cache_qwen':    ('no_prefix_cache_qwen_final2/no_prefix_cache_qwen_final2.csv', 'Qwen', 'No Cache'),
    'cache_qwen':       ('with_prefix_cache_qwen_final/with_prefix_cache_qwen_final.csv', 'Qwen', 'Cache'),
}

NODES = ['analyze', 'generate_poc', 'reflect']

data = {}
for key, (rel_path, model, cache) in EXPERIMENTS.items():
    full = os.path.join(BASE, rel_path)
    rows = list(csv.DictReader(open(full)))
    node_ttft = {}
    for r in rows:
        n = r.get('node', '')
        if n in NODES and r.get('ttft_s') and r['ttft_s'] not in ('', 'nan'):
            node_ttft.setdefault(n, []).append(float(r['ttft_s']))
    data[key] = {n: statistics.mean(v) for n, v in node_ttft.items()}

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
x = np.arange(len(NODES))
width = 0.35
node_labels = ['Analyze', 'Generate PoC', 'Reflect']

for ax, model, no_key, yes_key in [
    (axes[0], 'Llama-3.2-3B', 'no_cache_llama', 'cache_llama'),
    (axes[1], 'Qwen2.5-7B', 'no_cache_qwen', 'cache_qwen'),
]:
    vals_no = [data[no_key].get(n, 0) * 1000 for n in NODES]
    vals_yes = [data[yes_key].get(n, 0) * 1000 for n in NODES]
    b1 = ax.bar(x - width/2, vals_no, width, label='No Prefix Cache', color='#e07b54', alpha=0.85)
    b2 = ax.bar(x + width/2, vals_yes, width, label='Prefix Cache', color='#4c8dc9', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(node_labels, fontsize=10)
    ax.set_title(model, fontsize=11)
    ax.set_xlabel('Agent Node')
    ax.legend(fontsize=9)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=8)

axes[0].set_ylabel('Mean TTFT (ms)')
fig.suptitle('Time to First Token by Node and Prefix Caching Condition', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), 'ttft_by_node.png'), dpi=150, bbox_inches='tight')
print('Saved ttft_by_node.png')
