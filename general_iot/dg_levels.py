"""Balanced recall of one method with a 95% bootstrap interval over products, and the same test cases with two and with three networks.
usage: python -I dg_levels.py TWO_NETWORK_DG_DIR THREE_NETWORK_DG_DIR [METHOD]"""
import sys, numpy as np, pandas as pd
two, three = sys.argv[1:3]; m = sys.argv[3] if len(sys.argv) > 3 else 'rf'
def cases(d, p):
    r = pd.read_csv(f'{d}/dg_{m}.csv'); r = r[(r.selection == 'held-out models') & (r.protocol == p)]
    return r.groupby(['category', 'tested_on', 'product']).recall.mean()
balanced = lambda s: s.groupby('category').mean().mean()
for p in ('new model', 'new model, new network'):
    a, b = cases(two, p), cases(three, p); j = pd.concat([a, b], axis=1, keys=['two', 'three']).dropna(); rng = np.random.default_rng(0)
    P = {c: {k: q.values for k, q in g.groupby('product')} for c, g in b.groupby('category')}
    B = [np.mean([np.concatenate([P[c][k] for k in rng.choice(list(P[c]), len(P[c]))]).mean() for c in P]) for _ in range(4000)]
    print(f'{m}, {p}: three networks {balanced(b):.3f} [{np.percentile(B, 2.5):.3f}, {np.percentile(B, 97.5):.3f}], {len(b)} cases; same {len(j)} cases: two {balanced(j.two):.3f}, three {balanced(j.three):.3f}')
