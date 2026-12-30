"""Domain generalization methods on camera / plug / speaker recognition for unseen device models.
usage: python -I dg_methods.py DATA.npz OUT_DIR METHOD   (METHOD: rf erm randomize mixup mixstyle groupdro vrex)
Domain = one product in one network. The test brand is always absent from training in every network.
 new model               train on all networks without the test brand
 new model, new network  train on the other networks only, without the test brand
Settings are chosen inside each training set by leaving out one more brand at a time; the test device is never used.
Every neural method gets the same network, the same number of settings (3 x 2 stopping points) and 5 seeds."""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from dg_data import DEV
Z = np.load(sys.argv[1]); OUT, METHOD = sys.argv[2:4]
X, A, dev, ds, day = Z['X'], Z['A'], Z['dev'], Z['ds'], Z['day']; CATS = ['camera', 'plug', 'speaker']
A = np.where(np.isnan(A).any(-1, keepdims=True), X[None, None], A)
y = np.array([CATS.index(DEV[d][0]) for d in dev]); prod = np.array([DEV[d][1] for d in dev]); brand = np.array([DEV[d][2] for d in dev])
unit = np.array([f'{a}|{b}' for a, b in zip(ds, prod)]); UN = sorted(set(unit)); uid = np.array([UN.index(u) for u in unit])
ucat = np.array([y[uid == i][0] for i in range(len(UN))]); uprod = np.array([u.split('|')[1] for u in UN]); BR = sorted(set(brand)); BC = {b: y[brand == b][0] for b in BR}
late = np.zeros(len(X), bool)
for d in set(dev): m = dev == d; ld = sorted(set(day[m])); late |= m & np.isin(day, ld[-max(1, len(ld)//4):])
full = lambda m: len(set(y[m])) == 3
OUTER, INNER = [], {}
for b in BR:
    m = brand != b
    if full(m): OUTER.append(('new model', b, m, brand == b))
for s in sorted(set(ds)):                # s is the unseen network; training uses all the others
    for b in BR:
        m = (ds != s) & (brand != b); t = (ds == s) & (brand == b)
        if t.any() and full(m): OUTER.append(('new model, new network', b, m, t))
def score(rec):                       # recall per unit -> mean per category -> mean over categories
    return np.mean([np.mean([r for u, r in rec.items() if ucat[u] == c]) for c in {ucat[u] for u in rec}])
def weights(m):                       # category, then product, then network copy all count equally
    w = np.zeros(len(UN)); on = np.array([(m & (uid == i)).any() for i in range(len(UN))])
    for c in range(3):
        ps = sorted(set(uprod[on & (ucat == c)]))
        for p in ps: q = on & (ucat == c) & (uprod == p); w[q] = 1/3/len(ps)/q.sum()
    return w
sets, key = [], {}
def add(m):
    k = m.tobytes()
    if k not in key: key[k] = len(sets); sets.append(m)
    return key[k]
PLAN = []
for pr, b, m, t in OUTER:
    inn = [(j, add(m & (brand != j)), m & (brand == j)) for j in sorted(set(brand[m])) if full(m & (brand != j))]
    PLAN.append(dict(protocol=pr, brand=b, train=add(m), test=t, inner=inn, src='+'.join(sorted(set(ds[m]))), early=add(m & ~late), latev=m & late))
outer_ids = {p['train'] for p in PLAN}
def unit_recall(pred, m): return {u: float((pred[m & (uid == u)] == y[m & (uid == u)]).mean()) for u in sorted(set(uid[m]))}

if METHOD == 'rf':
    from sklearn.ensemble import RandomForestClassifier
    CFG = [2, 20, 80]
    def fitpred(k, c, s):
        m = sets[k]; w = weights(m)[uid[m]] / np.bincount(uid[m], minlength=len(UN))[uid[m]]
        return RandomForestClassifier(100, min_samples_leaf=c, random_state=s, n_jobs=4).fit(X[m], y[m], sample_weight=w/w.mean()).predict(X)
    pred = {(k, c, s): fitpred(k, cc, s) for k in range(len(sets)) for c, cc in enumerate(CFG) for s in range(5 if k in outer_ids else 1)}
    names = [f'leaf={c}' for c in CFG]; nseed = 5
else:
    import jax, jax.numpy as jnp
    from functools import partial
    H, BS, STEPS, SNAP = 64, 256, 400, (100, 400); nU = len(UN); LX, LA, Ly, Lu = map(jnp.asarray, (X, A, y, uid)); CJ = jnp.asarray(ucat)
    same = jnp.asarray((ucat[:, None] == ucat[None]) & (uprod[:, None] != uprod[None]))
    GRID = dict(erm=[1e-4, 1e-2, 1e-1], randomize=[0, 1, 2], mixup=[.2, 1., 4.], mixstyle=[.1, .5, 2.], groupdro=[.01, .1, .5], vrex=[.3, 3., 30.])[METHOD]
    names = [f'{h}, {s} steps' for h in GRID for s in SNAP]; T = []; WT = []; MU = []; SD = []
    r0 = np.random.RandomState(0)
    for m in sets:
        w = weights(m); tab = np.zeros((nU, 320), int)
        for u in np.flatnonzero(w): ix = np.flatnonzero(m & (uid == u)); tab[u] = np.r_[r0.permutation(ix), r0.choice(ix, 320)][:320]
        q = w[uid]*m; q = q/np.bincount(uid[m], minlength=nU).clip(1)[uid]; q /= q.sum(); mu = (q[:, None]*X).sum(0); T.append(tab); WT.append(w); MU.append(mu); SD.append(np.sqrt((q[:, None]*(X-mu)**2).sum(0)) + 1e-3)
    T, WT, MU, SD = map(jnp.asarray, (np.array(T), np.array(WT, 'float32'), np.array(MU, 'float32'), np.array(SD, 'float32')))
    def init(k):
        ks = jax.random.split(k, 3); sh = [(X.shape[1], H), (H, H), (H, 3)]; return [(jax.random.normal(a, s)*np.sqrt(2/s[0]), jnp.zeros(s[1])) for a, s in zip(ks, sh)]
    def net(p, x, style=None):
        h = jax.nn.relu(x @ p[0][0] + p[0][1])
        if style is not None:
            u, v, lam, on = style; n = jnp.zeros(nU).at[u].add(1.)[:, None] + 1e-6; mu = jnp.zeros((nU, H)).at[u].add(h)/n; sd = jnp.sqrt(jnp.zeros((nU, H)).at[u].add((h-mu[u])**2)/n + 1e-4); mu, sd = jax.lax.stop_gradient((mu, sd))
            ok = (n[v] > 1.5) & on; h2 = (h-mu[u])/sd[u]*(lam*sd[u]+(1-lam)*sd[v]) + lam*mu[u]+(1-lam)*mu[v]; h = jnp.where(ok, h2, h)
        return jax.nn.relu(h @ p[1][0] + p[1][1]) @ p[2][0] + p[2][1]
    def train(key, tab, w, mu, sd, hp):
        k0, key = jax.random.split(key); p = init(k0); m1 = jax.tree.map(jnp.zeros_like, p); m2 = m1; wd = hp if METHOD == 'erm' else 1e-2; lw = jnp.log(w + 1e-30); clean = lambda x: jnp.clip((x-mu)/sd, -5, 5)
        logitp = jnp.where(same & (w > 0)[None], lw[None], -1e9); has = (same & (w > 0)[None]).any(1)
        def step(c, i):
            p, m1, m2, q = c; k = jax.random.split(jax.random.fold_in(key, i), 9)
            u = jax.random.categorical(k[0], lw, shape=(BS,)); ix = tab[u, jax.random.randint(k[1], (BS,), 0, 320)]; x = LX[ix]; Y = Ly[ix]
            if METHOD == 'randomize': j = jax.random.randint(k[2], (BS,), 0, A.shape[1]+1); x = jnp.where((j == 0)[:, None], x, LA[hp.astype(int), jnp.maximum(j-1, 0), ix])
            x = clean(x); v = jnp.where(has[u], jax.random.categorical(k[3], logitp[u]), u); st = None
            if METHOD == 'mixup': z = clean(LX[tab[v, jax.random.randint(k[4], (BS,), 0, 320)]]); l = jax.random.beta(k[5], hp, hp, (BS, 1)); x = l*x + (1-l)*z
            if METHOD == 'mixstyle': st = (u, v, jax.random.beta(k[5], hp, hp, (BS, 1)), jax.random.bernoulli(k[6], .5, (BS, 1)))
            def loss(p):
                e = -jnp.take_along_axis(jax.nn.log_softmax(net(p, x, st)), Y[:, None], 1)[:, 0]
                if METHOD not in ('groupdro', 'vrex'): return e.mean(), q
                n = jnp.zeros(nU).at[u].add(1.); g = jnp.zeros(nU).at[u].add(e)/jnp.maximum(n, 1); on = n > 0
                if METHOD == 'groupdro': q2 = jax.lax.stop_gradient(q*jnp.exp(hp*g*on)); q2 = q2/q2.sum(); return (q2*g).sum(), q2
                M = (g*on).sum()/on.sum(); return (e.mean() + hp*((g-M)**2*on).sum()/on.sum())/jnp.maximum(1., hp), q
            gr, q = jax.grad(loss, has_aux=True)(p); t = i+1.; m1 = jax.tree.map(lambda a, b: .9*a+.1*b, m1, gr); m2 = jax.tree.map(lambda a, b: .999*a+.001*b*b, m2, gr)
            p = jax.tree.map(lambda P, a, b: P - 2e-3*(a/(1-.9**t)/(jnp.sqrt(b/(1-.999**t))+1e-8) + wd*P), p, m1, m2); return (p, m1, m2, q), None
        c = (p, m1, m2, w); o = []; a = 0
        for s in SNAP: c, _ = jax.lax.scan(step, c, jnp.arange(a, s)); a = s; o.append(net(c[0], clean(LX)))
        return jnp.stack(o)
    run = jax.jit(jax.vmap(train, in_axes=(0, 0, 0, 0, 0, None))); jobs = [(k, s) for k in range(len(sets)) for s in range(5 if k in outer_ids else 1)]; pred = {}; t0 = time.time()
    pad = 24; J = jobs + [jobs[-1]]*(-len(jobs) % pad)
    for h, hp in enumerate(GRID):
        for a in range(0, len(J), pad):
            b = J[a:a+pad]; ix = jnp.array([k for k, _ in b]); L = np.asarray(run(jnp.stack([jax.random.PRNGKey(1000*s+k) for k, s in b]), T[ix], WT[ix], MU[ix], SD[ix], jnp.float32(hp)).argmax(-1))
            for (k, s), l in zip(b, L):
                for q in range(len(SNAP)): pred[k, h*len(SNAP)+q, s] = l[q].astype('int8')
        print(METHOD, hp, len(sets), 'training sets', round(time.time()-t0), 's', flush=True)
    nseed = 5
rows = []
for p in PLAN:
    def pick(f): sc = [f(c) for c in range(len(names))]; return int(np.argmax(sc)), max(sc)
    c, v = pick(lambda c: score({u: r for j, k, m in p['inner'] for u, r in unit_recall(pred[k, c, 0], m).items()}))
    c2, v2 = pick(lambda c: score(unit_recall(pred[p['early'], c, 0], p['latev'])))
    for how, cc, vv in (('held-out models', c, v), ('later days', c2, v2)):
        for s in range(nseed):
            for u, r in unit_recall(pred[p['train'], cc, s], p['test']).items(): rows.append((METHOD, how, p['protocol'], p['src'], UN[u].split('|')[0], uprod[u], CATS[ucat[u]], s, names[cc], vv, r))
R = pd.DataFrame(rows, columns=['method', 'selection', 'protocol', 'trained_on', 'tested_on', 'product', 'category', 'seed', 'setting', 'validation', 'recall']); R.to_csv(f'{OUT}/dg_{METHOD}.csv', index=False)
Q = R.groupby(['selection', 'protocol', 'category', 'tested_on', 'product'])[['recall', 'validation']].mean().groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean(); print(METHOD); print(Q.round(3).to_string())
