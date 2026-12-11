"""Recompute and verify original CSVs, then plot without overwriting originals."""
from pathlib import Path
import csv
from collections import defaultdict
from statistics import mean, geometric_mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
groups = defaultdict(list)
with (ROOT / 'raw_latency.csv').open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 600
for row in rows:
    groups[row['projection'], int(row['token_bs']), row['variant']].append(float(row['latency_us']))
assert len(groups) == 30 and all(len(v) == 20 for v in groups.values())
means = {key: mean(values) for key, values in groups.items()}
with (ROOT / 'latency_summary.csv').open() as f:
    for row in csv.DictReader(f):
        key = row['projection'], int(row['token_bs']), row['variant']
        assert abs(means[key] - float(row['mean_latency_us'])) < 1e-6

bs = [8, 16, 32, 64, 128]
projections = ['gate_up', 'down']
series = {}
for variant in ['+Pipeline', '+Pipeline+AEP']:
    series[variant] = [geometric_mean(means[p,b,'Base'] / means[p,b,variant] for p in projections) for b in bs]
with (ROOT / 'average_by_bs.csv').open() as f:
    for row in csv.DictReader(f):
        if row['token_bs'] == 'geomean':
            values = [geometric_mean(series[v]) for v in series]
        else:
            i = bs.index(int(row['token_bs']))
            values = [series[v][i] for v in series]
        assert abs(values[0] - float(row['pipeline_over_base'])) < 1e-6
        assert abs(values[1] - float(row['pipeline_aep_over_base'])) < 1e-6
        assert abs(values[1]/values[0] - float(row['aep_over_pipeline'])) < 1e-6

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5,
    'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7.5, 'axes.linewidth': .6,
    'axes.labelcolor': '#4E5961', 'text.color': '#242A2E',
    'xtick.color': '#4E5961', 'ytick.color': '#4E5961',
    'pdf.fonttype': 42, 'ps.fonttype': 42})
fig, ax = plt.subplots(figsize=(3.35, 2.02))
fig.subplots_adjust(left=.14, right=.99, bottom=.18, top=.86)
x = list(range(len(bs)))
ax.fill_between(x, 1, series['+Pipeline'], color='#9DBDD7', alpha=.23, linewidth=0, zorder=1)
ax.fill_between(x, series['+Pipeline'], series['+Pipeline+AEP'], color='#E7A28D', alpha=.25, linewidth=0, zorder=1)
for variant, color, marker, label in [
    ('+Pipeline', '#9DBDD7', 's', '+Pipeline'),
    ('+Pipeline+AEP', '#E7A28D', 'o', '+Pipeline+AEP')]:
    y = series[variant]
    ax.plot(x, y, color='#6189AA' if variant == '+Pipeline' else '#C47E68',
            markerfacecolor=color, lw=1.2, marker=marker, markersize=4,
            linestyle=(0,(4,2)) if variant == '+Pipeline' else '-',
            markeredgecolor='#4E5961', markeredgewidth=.55, label=label, zorder=3)
pipeline_gain = geometric_mean(series['+Pipeline'])
aep_gain = geometric_mean(series['+Pipeline+AEP']) / pipeline_gain
ax.text(3.85, 1.78, f'Pipeline gain: {pipeline_gain:.2f}'+r'$\times$',
        ha='right', va='center', color='#6189AA', fontsize=7.5)
ax.text(3.85, 2.96, 'AEP gain: '+f'{aep_gain:.2f}'+r'$\times$',
        ha='right', va='center', color='#C47E68', fontsize=7.5)
ax.axhline(1, color='#4E5961', lw=.65, ls=(0,(2,3)), zorder=2)
ax.text(.08, 1.08, 'Base', ha='left', va='bottom', fontsize=7.5, color='#4E5961')
ax.set(xlim=(-.2,4.2), ylim=(.88,4.25), xticks=x, xticklabels=bs,
       yticks=[1,2,3,4], xlabel='Batch size', ylabel='Speedup over Base')
ax.xaxis.labelpad=2
ax.yaxis.labelpad=3
ax.set_axisbelow(True)
ax.grid(axis='y', color='#E5E8EA', linewidth=.5)
for side in ['top','right']:
    ax.spines[side].set_visible(False)
for side in ['left','bottom']:
    ax.spines[side].set_color('#4E5961')
ax.tick_params(length=2.5, width=.6, color='#4E5961', pad=2)
ax.legend(loc='lower center', bbox_to_anchor=(.5,.985), ncol=2,
          frameon=False, handlelength=2, handletextpad=.5, columnspacing=1.5, borderaxespad=0)
out = ROOT / 'redrawn'
out.mkdir(exist_ok=True)
for ext in ['pdf','png']:
    fig.savefig(out / f'pipeline_aep_ablation_sys.{ext}', dpi=300, bbox_inches='tight', pad_inches=.025)
plt.close(fig)
print(f'Validated {len(rows)} samples, {len(groups)} configurations, and both supplied summaries.')
print('Pipeline/Base:', geometric_mean(series['+Pipeline']))
print('Full/Base:', geometric_mean(series['+Pipeline+AEP']))
print('AEP incremental:', geometric_mean(series['+Pipeline+AEP'])/geometric_mean(series['+Pipeline']))
