"""Figures of the paper, drawn from the result tables of the device-study branch.
usage: python make_figures.py GENERAL_IOT_RESULTS_DIR FIGURE_DIR"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RES, OUT = sys.argv[1:3]
INK, MUTED, GRID, BLUE, ORANGE = '#191919', '#666666', '#dddddd', '#257de0', '#f47230'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'stix', 'font.size': 9,
    'axes.edgecolor': MUTED, 'axes.linewidth': .6, 'xtick.color': MUTED, 'ytick.color': INK, 'ytick.major.size': 0,
    'xtick.major.size': 2.5, 'text.color': INK, 'axes.labelcolor': INK, 'pdf.fonttype': 42})
GROUPS = {'Packet size': ['len_up_mean', 'len_up_std', 'len_up_max', 'len_down_mean', 'len_down_std', 'len_down_max'],
    'Volume': ['pkts_up', 'pkts_down', 'bytes_up', 'bytes_down', 'payload_up', 'payload_down'],
    'Timing': ['duration', 'iat_mean', 'iat_std', 'iat_max', 'iat_min', 'iat_up_mean', 'iat_up_std', 'pkt_rate', 'byte_rate'],
    'TTL and\nTCP window': ['ttl_up', 'ttl_down', 'win_up_first', 'win_up_max', 'win_down_first', 'win_down_max'],
    'Flags and\nprotocol': ['syn_count', 'fin_count', 'rst_count', 'psh_count', 'proto']}
K = pd.read_csv(f'{RES}/flows/flow_ks.csv')

# Shift by comparison
rows = [('same device, other days (UNSW)', 'Same device, other days (UNSW)'), ('same device, other days (Deakin)', 'Same device, other days (Deakin)'),
    ('two units of one model, same network and days', 'Two units of one model (Deakin)'), ('same product, other network', 'Same product, other network'),
    ('same brand, other network', 'Same brand, other network'), ('same type only, other network', 'Same type only, other network'),
    ('different types, same network (UNSW)', 'Different types (UNSW)'), ('different types, same network (Deakin)', 'Different types (Deakin)'),
    ('different types, other network', 'Different types, other network')]
fig, ax = plt.subplots(figsize=(4.8, 2.75)); rng = np.random.default_rng(0)
for i, (k, lab) in enumerate(rows):
    v = K[K.comparison == k].mean_ks.values; cross = 'other network' in k and not k.startswith('different')
    ax.scatter(v, i + (rng.uniform(-.2, .2, len(v)) if len(v) > 10 else np.zeros(len(v))), s=15, color=ORANGE if cross else BLUE, alpha=.45 if len(v) > 10 else .85, lw=0, zorder=2)
    ax.plot([v.mean()]*2, [i - .33, i + .33], color=INK, lw=1.6, zorder=3); ax.text(.9, i, f'{v.mean():.2f}', va='center', ha='right')
ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, .92); ax.set_xticks(np.arange(0, .81, .2))
ax.set_xlabel('Mean KS distance over 32 flow features'); ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
fig.savefig(f'{OUT}/shift.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)

# Shift by device type and feature group
M = K[K.comparison.isin(['same product, other network', 'same brand, other network', 'same type only, other network'])]
H = pd.DataFrame({g: M.set_index('pair')[c].mean(axis=1) for g, c in GROUPS.items()})
fig, ax = plt.subplots(figsize=(4.8, 2.9)); cm = LinearSegmentedColormap.from_list('b', ['#f3f8fe', '#8fbdf0', '#257de0', '#123f73'])
ax.imshow(H.values, cmap=cm, vmin=0, vmax=1, aspect='auto')
for i in range(len(H)):
    for j in range(H.shape[1]): ax.text(j, i, f'{H.values[i, j]:.2f}', ha='center', va='center', color='white' if H.values[i, j] > .5 else INK)
ax.set_xticks(np.arange(-.5, H.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, len(H)), minor=True); ax.grid(which='minor', color='white', lw=1.5); ax.tick_params(which='both', length=0)
ax.set_xticks(range(H.shape[1]), H.columns, color=INK); ax.xaxis.tick_top(); ax.set_yticks(range(len(H)), H.index)
for y in (2.5, 7.5): ax.axhline(y, color=INK, lw=1)
for y, t in ((1, 'product'), (5, 'brand'), (8.5, 'type')): ax.text(4.62, y, t, rotation=270, va='center', ha='left', style='italic')
for s in ax.spines.values(): s.set_visible(False)
fig.savefig(f'{OUT}/groups.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)

# Random forest recall of unseen device models, trained on two and on three networks
D, D3 = [pd.read_csv(f'{RES}/{d}/dg_by_device.csv') for d in ('dg', 'three_networks/dg')]; k = ['protocol', 'category', 'tested_on', 'product']
D = D.merge(D3[k + ['rf']], on=k, suffixes=('', '3')); D = D[D.protocol == 'new model'].reset_index(drop=True)
D['lab'] = D['product'].str.replace(' speaker| camera| plug| switch', '', regex=True) + np.where(D['product'].isin(['Netatmo camera']), ' (' + D.tested_on + ')', '')
y = np.arange(len(D)) + D.category.map({'camera': 0, 'plug': .7, 'speaker': 1.4})
fig, ax = plt.subplots(figsize=(4.8, 3.2)); ax.hlines(y, D.rf, D.rf3, color='#bbbbbb', lw=1.5, zorder=1)
ax.scatter(D.rf, y, s=38, color=BLUE, edgecolor='white', lw=.8, zorder=2, label='Two networks'); ax.scatter(D.rf3, y, s=30, color=ORANGE, marker='D', edgecolor='white', lw=.8, zorder=3, label='Three networks')
ax.set_yticks(y, D.lab); ax.invert_yaxis(); ax.set_xlim(-.03, 1.03); ax.set_xlabel('Recall (brand absent from training)'); ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
for c, g in D.groupby('category'): ax.text(1.06, y[g.index].mean(), c.capitalize() + 's', rotation=270, va='center', style='italic')
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.legend(loc='lower center', bbox_to_anchor=(.5, 1), ncol=2, frameon=False, handletextpad=.2)
fig.savefig(f'{OUT}/unseen.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)
print(H.round(2).to_string()); print(H.mean().round(2).to_string()); print(M[['comparison', 'pair', 'mean_ks', 'service_distance']].round(2).to_string())
