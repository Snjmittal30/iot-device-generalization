"""Three or more networks: does training on several networks at once help on an unseen one?
usage: python -I cross_network.py PACKET_DIR OUT_DIR [WINDOW_SECONDS] [wan] [daytime]
daytime = keep only 08:15 to 16:15 local time in every network, the hours covered by the CIC active captures
Every network is the unseen target once; the model is trained on each other network alone and on all of them pooled.
 1 device type, types present in every network     2 camera / plug / speaker, all devices
 5 active days against idle nights, for networks that have idle captures
 3 false alarms of a normal-only detector          4 second unit of a model, same network
Training sets have equal size, so pooling does not win by having more windows."""
import os, sys, glob, itertools, warnings, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import windows; from dg_data import DEV
P, OUT = sys.argv[1:3]; W = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 600.; WAN, DAY = 'wan' in sys.argv, 'daytime' in sys.argv; TAG = f'{int(W)}s' + '_wan'*WAN + '_daytime'*DAY
ZONE = {'UNSW': 'Australia/Sydney', 'Deakin': 'Australia/Melbourne', 'CIC': 'America/Moncton'}
TYPE = {'Netatmo weather station': ['Netatmo weather', 'CIC Netatmo Weather Station'], 'Netatmo indoor camera': ['Netatmo Welcome', 'Netatmo indoor camera', 'CIC Netatmo Camera'],
 'Amazon Echo family': [d for d, v in DEV.items() if v[0] == 'speaker' and v[2] == 'Amazon'], 'Smart plug': [d for d, v in DEV.items() if v[0] == 'plug']}
T = {d: t for t, ds in TYPE.items() for d in ds}
X = pd.concat([windows(f, W, WAN).assign(idle=f.endswith('-idle.parquet')) for f in sorted(glob.glob(P + '/*.parquet'))], ignore_index=True)
if DAY:
    X = X[~X.idle].reset_index(drop=True)
    h = np.concatenate([(lambda t: t.dt.hour + t.dt.minute/60)(pd.to_datetime(q.w*W, unit='s', utc=True).dt.tz_convert(ZONE[n])).values for n, q in X.groupby('ds', sort=False)]); X = pd.concat([q for _, q in X.groupby('ds', sort=False)], ignore_index=True)[(h >= 8.2) & (h < 16.25)].reset_index(drop=True)
F = [c for c in X if c not in ('ds', 'day', 'device', 'w', 'n', 'idle')]
big = [c for c in F if not c.endswith('_share')]; X[big] = np.log1p(X[big]); X['type'] = X.device.map(T); X['cat'] = X.device.map({d: v[0] for d, v in DEV.items()}); X['product'] = X.device.map({d: v[1] for d, v in DEV.items()}).fillna(X.device)
NET = sorted(X.ds.unique()); print('window', W, 's; windows and devices per network'); print(X.groupby('ds').agg(windows=('w', 'size'), devices=('device', 'nunique'), days=('day', 'nunique')).to_string()); print(X[X.type.notna()].groupby(['type', 'ds', 'device']).size().to_string())
def even(d, label, total, s):         # equal share per label, then network, then device; `total` windows per label
    o = []
    for _, g in d.groupby(label):
        u = list(g.groupby(['ds', 'device'])); w = g.groupby('ds').device.nunique()
        o += [q.sample(max(1, round(total/len(w)/w[k[0]])), replace=len(q) < total/len(w)/w[k[0]], random_state=s) for k, q in u]
    return pd.concat(o)
def rf(tr, te, y, s): return RandomForestClassifier(200, min_samples_leaf=2, class_weight='balanced', random_state=s, n_jobs=-1).fit(tr[F], tr[y]).predict(te[F])
def sources(t): o = [n for n in NET if n != t]; return [[n] for n in o] + ([o] if len(o) > 1 else [])
name = lambda s: ' + '.join(s)

print('\n1. DEVICE TYPE, unseen network'); common = sorted(t for t in TYPE if X[X.type == t].ds.nunique() == len(NET)); S = X[X.type.isin(common)]; rows, rec = [], []; print('types in every network:', common, 'chance', round(1/len(common), 2))
for s in range(5):
    for t in NET:
        te = even(S[S.ds == t], 'type', 300, s)
        for src in sources(t):
            p = rf(even(S[S.ds.isin(src)], 'type', 300, s), te, 'type', s); rows.append((t, name(src), f1_score(te.type, p, average='macro'))); rec += [(t, name(src), c, (p[te.type.values == c] == c).mean()) for c in common]
        q = S[S.ds == t]; days = sorted(q.day.unique())
        if len(days) < 2: continue                      # one captured day: no later day to test on
        a, b = q[q.day.isin(days[:len(days)//2])], q[q.day.isin(days[len(days)//2:])]; c = set(a.type) & set(b.type)
        a, b = even(a[a.type.isin(c)], 'type', 300, s), even(b[b.type.isin(c)], 'type', 300, s); rows.append((t, 'same network, earlier days', f1_score(b.type, rf(a, b, 'type', s), average='macro')))
R = pd.DataFrame(rows, columns=['tested_on', 'trained_on', 'f1']); R.to_csv(f'{OUT}/three_type_f1_{TAG}.csv', index=False); print(R.groupby(['tested_on', 'trained_on']).f1.agg(['mean', 'std']).round(2).to_string())
q = pd.DataFrame(rec, columns=['tested_on', 'trained_on', 'type', 'recall']); q.to_csv(f'{OUT}/three_type_recall_{TAG}.csv', index=False); print(q.groupby(['tested_on', 'trained_on', 'type']).recall.mean().unstack().round(2).to_string())

print('\n2. CAMERA / PLUG / SPEAKER, unseen network, all devices (constant answer 0.33)'); S = X[X.cat.notna()]; rows = []
for s in range(5):
    for t in NET:
        te = S[S.ds == t]; te = pd.concat([g.sample(min(200, len(g)), random_state=s) for _, g in te.groupby('device')])
        for src in sources(t):
            tr = S[S.ds.isin(src)]
            if tr.cat.nunique() == 3:
                ok = rf(even(tr, 'cat', 1000, s), te, 'cat', s) == te.cat.values; rows += [(t, name(src), c, d, pr in set(tr['product']), ok[(te.device == d).values].mean()) for (c, pr, d), _ in te.groupby(['cat', 'product', 'device'])]
R = pd.DataFrame(rows, columns=['tested_on', 'trained_on', 'category', 'device', 'product_in_training', 'recall']); R.to_csv(f'{OUT}/three_category_{TAG}.csv', index=False)
q = R.groupby(['tested_on', 'trained_on', 'category']).recall.mean().unstack(); q['balanced'] = q.mean(axis=1); print(q.round(2).to_string())

print('\n3. FALSE ALARMS of a normal-only detector (kNN, 1% target) on types present in every network'); rows = []
def alarm(tr, te, s, n):
    tr = pd.concat([g.sample(min(n, len(g)), random_state=s) for _, g in tr.groupby(['ds', 'device'])]).sample(frac=1, random_state=s); c = int(.7*len(tr)); z = StandardScaler().fit(tr[:c][F]); m = NearestNeighbors(n_neighbors=5).fit(z.transform(tr[:c][F]))
    f = lambda d: m.kneighbors(z.transform(d[F]))[0].mean(1); return f(te) > np.quantile(f(tr[c:]), .99)
for s in range(3):
    for t in NET:
        te = X[(X.ds == t) & X.type.isin(common)]
        for src in sources(t): y = alarm(X[X.ds.isin(src)], te, s, 300); rows += [(t, name(src), d, y[(te.device == d).values].mean()) for d in te.device.unique()]
R = pd.DataFrame(rows, columns=['tested_on', 'trained_on', 'device', 'fpr']).groupby(['tested_on', 'trained_on', 'device']).fpr.mean().reset_index(); R.to_csv(f'{OUT}/three_false_alarms_{TAG}.csv', index=False); print(R.groupby(['tested_on', 'trained_on']).fpr.agg(['mean', 'median', 'min', 'max', 'count']).round(2).to_string())

print('\n4. SECOND UNIT OF A MODEL, same network: one unit in training, the other held out; recall of the category'); rows = []
for (t, pr), q in S.groupby(['ds', 'product']):
    for d in q.device.unique() if q.device.nunique() > 1 else []:
        tr = S[(S.ds == t) & (S.device != d)]
        if tr.cat.nunique() == 3: rows.append((t, pr, d, np.mean([(rf(even(tr, 'cat', 1000, s), q[q.device == d], 'cat', s) == q.cat.iloc[0]).mean() for s in range(3)])))
R = pd.DataFrame(rows, columns=['network', 'product', 'held_out_unit', 'recall']); R.to_csv(f'{OUT}/three_second_unit_{TAG}.csv', index=False); print(R.round(2).to_string(index=False))

print('\n5. ACTIVE DAYS AGAINST IDLE NIGHTS, same network: camera / plug / speaker recall and false alarms (1% target)'); rows = []
for t in [n for n, q in X.groupby('ds') if q.idle.nunique() == 2]:
    q = X[X.ds == t]
    for lab, a, b in (('active -> idle', q[~q.idle], q[q.idle]), ('idle -> active', q[q.idle], q[~q.idle])):
        a = a[a.device.isin(b.device)]; b = b[b.device.isin(a.device)]; dev = a.groupby('device').size().loc[lambda n: n >= 60].index; a, b = a[a.device.isin(dev)], b[b.device.isin(dev)]
        for s in range(3):
            y = alarm(a, b, s, 300); c, d = a[a.cat.notna()], b[b.cat.notna()]; ok = rf(even(c, 'cat', 1000, s), d, 'cat', s) == d.cat.values
            rows += [(t, lab, 'false alarms', x, y[(b.device == x).values].mean()) for x in dev] + [(t, lab, 'recall', x, ok[(d.device == x).values].mean()) for x in d.device.unique()]
if rows:
    R = pd.DataFrame(rows, columns=['network', 'direction', 'measure', 'device', 'value']).groupby(['network', 'direction', 'measure', 'device']).value.mean().reset_index(); R.to_csv(f'{OUT}/three_active_idle_{TAG}.csv', index=False)
    print(R.groupby(['network', 'direction', 'measure']).value.agg(['mean', 'median', 'min', 'max', 'count']).round(2).to_string()); print(R[(R.measure == 'false alarms') & (R.value > .2)].round(2).to_string(index=False))
