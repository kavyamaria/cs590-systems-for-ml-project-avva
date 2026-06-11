"""
Figure: CDF of per-CVE E2E latency across all 4 experiment conditions.
"""
import csv, os, statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), '..', '..', 'results')

EXPERIMENTS = [
    ('no_prefix_cache_llama_final/no_prefix_cache_llama_final.csv', 'Llama No Cache', '#e07b54', '--'),
    ('with_prefix_cache_llama_final/with_prefix_cache_llama_final.csv', 'Llama Cache', '#4c8dc9', '--'),
    ('no_prefix_cache_qwen_final2/no_prefix_cache_qwen_final2.csv', 'Qwen No Cache', '#c65b8a', '-'),
    ('with_prefix_cache_qwen_final/with_prefix_cache_qwen_final.csv', 'Qwen Cache', '#4ab58e', '-'),
]

fig, ax = plt.subplots(figsize=(7, 4))

for rel_path, label, color, ls in EXPERIMENTS:
    rows = list(csv.DictReader(open(os.path.join(BASE, rel_path))))
    cves = {}
    for r in rows:
        rid = r['run_id']
        if rid not in cves:
            cves[rid] = r
    e2e = sorted(float(r['e2e_latency_s']) for r in cves.values() if r['e2e_latency_s'])
    y = np.arange(1, len(e2e)+1) / len(e2e)
    ax.plot(e2e, y, label=label, color=color, linestyle=ls, linewidth=2)
    ax.axvline(statistics.mean(e2e), color=color, linestyle=':', alpha=0.5, linewidth=1)

ax.set_xlabel('E2E Latency per CVE (s)')
ax.set_ylabel('CDF')
ax.set_title('CDF of Per-CVE End-to-End Latency')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), 'e2e_latency_cdf.png'), dpi=150, bbox_inches='tight')
print('Saved e2e_latency_cdf.png')
