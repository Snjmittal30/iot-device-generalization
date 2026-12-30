"""Compare the methods device by device. usage: python -I dg_compare.py RESULTS/dg"""
import sys, glob, numpy as np, pandas as pd
D = sys.argv[1]; R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(D + '/dg_*.csv')) if 'summary' not in f and 'by_device' not in f])
M = R.groupby(['selection', 'protocol', 'category', 'tested_on', 'product', 'method']).recall.mean().unstack(); order = ['rf', 'erm', 'randomize', 'mixup', 'mixstyle', 'groupdro', 'vrex']; M = M[order]
bal = lambda q: q.groupby('category').mean().mean()
rng = np.random.default_rng(0); rows = []
for (sel, pr), q in M.groupby(level=[0, 1]):
    q = q.droplevel([0, 1]); b = bal(q); prods = {c: sorted(set(g.index.get_level_values('product'))) for c, g in q.groupby('category')}; boot = []
    G = {(c, p): (g.values.sum(0), len(g)) for (c, p), g in q.groupby(['category', 'product'])}
    for _ in range(2000):                 # resample products within each category
        z = []
        for c, ps in prods.items(): pick = [G[c, p] for p in rng.choice(ps, len(ps))]; z.append(sum(v for v, _ in pick)/sum(k for _, k in pick))
        z = pd.Series(np.mean(z, axis=0), index=q.columns); boot.append(z - z['erm'])
    B = pd.DataFrame(boot)
    for m in order: rows.append(dict(selection=sel, protocol=pr, method=m, balanced_recall=b[m], gain_vs_erm=b[m]-b['erm'], ci_low=B[m].quantile(.025), ci_high=B[m].quantile(.975), devices=len(q), better=(q[m] > q['erm']+.05).sum(), worse=(q[m] < q['erm']-.05).sum(), above_half=(q[m] > .5).sum()))
S = pd.DataFrame(rows).round(3); S.to_csv(D + '/dg_summary.csv', index=False); print(S.to_string(index=False)); T = M.loc['held-out models'].round(2); T.to_csv(D + '/dg_by_device.csv'); print(T.to_string())
v = R[R.seed == 0].groupby(['method', 'selection', 'protocol', 'trained_on', 'category', 'product']).validation.first().groupby(level=[0, 1, 2]).mean().unstack().round(2); print('mean score on the validation devices\n', v.to_string())

u = M.loc['held-out models'].groupby(level=['protocol', 'tested_on', 'category']).mean(); u = u.groupby(level=[0, 1]).mean().round(3); u.to_csv(D + '/dg_by_network.csv'); print('balanced recall by tested network\n', u.to_string())
