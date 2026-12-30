"""Device-wise generalization of traffic features, UNSW (2016) <-> Deakin (2023-24), real devices.
usage: python -I device_study.py PACKET_DIR OUT_DIR [WINDOW_SECONDS] [wan]
wan = keep only packets exchanged with internet hosts"""
import os, sys, glob, warnings, numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from features import windows, K
P, OUT = sys.argv[1:3]; W = float(sys.argv[3]) if len(sys.argv) > 3 else 600.
TYPE = {'Netatmo weather':'Netatmo weather station','Netatmo Welcome':'Netatmo indoor camera','Netatmo indoor camera':'Netatmo indoor camera','Pix-Star frame':'Pix-Star photo frame',
 'Amazon Echo':'Amazon Echo family','Echo Show A':'Amazon Echo family','Echo Show B':'Amazon Echo family','SmartThings hub':'SmartThings hub','Aeotec hub':'SmartThings hub','HP printer':'HP printer','HP Envy':'HP printer',
 'Samsung SmartCam':'Samsung camera','Samsung camera':'Samsung camera','TP-Link camera':'TP-Link camera','TP-Link Tapo camera':'TP-Link camera',
 'TP-Link plug':'Smart plug','iHome plug':'Smart plug','Belkin Wemo switch':'Smart plug','Topersun plug A':'Smart plug','Topersun plug B':'Smart plug',
 'Belkin Wemo motion':'Motion sensor','Perfk motion A':'Motion sensor','Perfk motion B':'Motion sensor'}
TIER = {'Netatmo weather station':'same product','Netatmo indoor camera':'same product','Pix-Star photo frame':'same product','Amazon Echo family':'same brand','SmartThings hub':'same brand','HP printer':'same brand',
 'Samsung camera':'same brand','TP-Link camera':'same brand','Smart plug':'same type only','Motion sensor':'same type only'}
WAN = 'wan' in sys.argv
X = pd.concat([windows(f, W, WAN) for n in ('Deakin', 'UNSW') for f in sorted(glob.glob(f'{P}/{n}_*.parquet'))], ignore_index=True)     # these two networks only; cross_network.py covers three
GROUPS = {'volume': ['pkts_up', 'pkts_down', 'bytes_up', 'bytes_down', 'down_up_ratio'],
 'packet size': [c for c in X if c.startswith('len_')] + ['payload_share'], 'timing': [c for c in X if c.startswith('iat_')] + ['active_bins'],
 'protocol mix': ['tcp_share', 'udp_share', 'icmp_share', 'local_share', 'https_share', 'http_share', 'dns_share', 'ntp_share', 'discovery_share', 'n_peers', 'n_remote_ports'],
 'TCP/IP header': ['ttl_up_median', 'window_up_median', 'window_up_max', 'syn_share', 'push_share', 'fin_rst_share']}
F = sum(GROUPS.values(), []); BIG = [c for c in F if not c.endswith('_share')]; X[BIG] = np.log1p(X[BIG])
X['type'] = X.device.map(TYPE); X.to_csv(f'{OUT}/windows_{int(W)}s.csv.gz', index=False)
S = X[X.type.notna()]; U, D = S[S.ds == 'UNSW'], S[S.ds == 'Deakin']; TY = sorted(TIER)
print('window', W, 's; windows', len(X), 'devices', X.groupby('ds').device.nunique().to_dict()); print(S.groupby(['type', 'ds', 'device']).size().to_string())
cap = lambda d, s, n=300: pd.concat([g.sample(min(n, len(g)), random_state=s) for _, g in d.groupby('type')])
def rf(tr, te, c, s): return RandomForestClassifier(200, min_samples_leaf=2, class_weight='balanced', random_state=s, n_jobs=-1).fit(tr[c], tr.type).predict(te[c])
ud = sorted(U.day.unique()); SPL = {'UNSW, later days': (U[U.day.isin(ud[:4])], U[U.day.isin(ud[4:])]), 'Deakin, 2023 to 2024': (D[D.day < '2024'], D[D.day > '2024']), 'UNSW -> Deakin': (U, D), 'Deakin -> UNSW': (D, U)}
print('\n1. DEVICE TYPE RECOGNITION, macro F1 over types present in both train and test')
rows, rec, conf = [], [], None
for s in range(5):
    for lab, (a, b) in SPL.items():
        cm = sorted(set(a.type) & set(b.type)); a, b = cap(a[a.type.isin(cm)], s), cap(b[b.type.isin(cm)], s)
        for nm, c in {'all': F, **GROUPS}.items():
            p = rf(a, b, c, s); rows.append((lab, len(cm), nm, f1_score(b.type, p, average='macro')))
            if nm == 'all': rec += [(lab, t, (p[b.type.values == t] == t).mean()) for t in cm]
            if nm == 'all' and '->' in lab and s == 0: print(lab, '\n', pd.crosstab(b.type, p).to_string())
        if '->' in lab:                                    # scale each network by its own statistics (needs unlabelled target data)
            z = lambda d: d.assign(**{f: (d[f] - d[f].mean())/(d[f].std() + 1e-9) for f in F}); rows.append((lab, len(cm), 'all, each network rescaled', f1_score(b.type, rf(z(a), z(b), F, s), average='macro')))
R = pd.DataFrame(rows, columns=['split', 'types', 'features', 'f1']); R.to_csv(f'{OUT}/type_f1_{int(W)}s.csv', index=False)
print(R.groupby(['features', 'split']).f1.mean().unstack().round(2).to_string()); print('types per split', R.groupby('split').types.first().to_dict(), 'max seed sd', round(R.groupby(['features', 'split']).f1.std().max(), 3))
q = pd.DataFrame(rec, columns=['split', 'type', 'recall']).groupby(['type', 'split']).recall.mean().unstack().round(2); q['match'] = q.index.map(TIER); print(q.sort_values('match').to_string()); q.to_csv(f'{OUT}/type_recall_{int(W)}s.csv')
print('\n2. SECOND UNIT OF THE SAME MODEL (Deakin; unit A in training, unit B held out), recall')
for a, b in (('Echo Show A', 'Echo Show B'), ('Topersun plug A', 'Topersun plug B'), ('Perfk motion A', 'Perfk motion B')):
    te = D[D.device == b]; print(b, len(te), round(np.mean([(rf(cap(D[D.device != b], s), te, F, s) == TYPE[b]).mean() for s in range(3)]), 2))
print('\n3. FEATURE STABILITY (KS distance; 0 = same distribution)')
sub = {(n, t): g for n, q in (('U', U), ('D', D)) for t, g in q.groupby('type')}; ks = lambda a, b, f: ks_2samp(a[f], b[f], method='asymp').statistic; rows = []
for f in F:
    same = {t: ks(sub['U', t], sub['D', t], f) for t in TY}; diff = np.mean([ks(sub['U', t], sub['D', q], f) for t in TY for q in TY if t != q])
    rows.append(dict(feature=f, group=next(k for k, v in GROUPS.items() if f in v), same_type=np.mean(list(same.values())), same_product=np.mean([same[t] for t in TY if TIER[t] == 'same product']), diff_type=diff, rank_corr=spearmanr([sub['U', t][f].median() for t in TY], [sub['D', t][f].median() for t in TY])[0]))
T = pd.DataFrame(rows); T['gain'] = T.diff_type - T.same_type; T = T.sort_values('gain', ascending=False); T.to_csv(f'{OUT}/feature_stability_{int(W)}s.csv', index=False)
print(T.round(2).to_string(index=False)); print(T.groupby('group')[['same_type', 'same_product', 'diff_type', 'gain']].mean().round(2).to_string())
print('\n4. DO "STABLE" FEATURES HELP? pick 10 features on 5 types, test cross-network on the other 5 (20 random splits)')
KS = {(f, t, q): ks(sub['U', t], sub['D', q], f) for f in F for t in TY for q in TY}; rows = []
for s in range(20):
    r = np.random.RandomState(s); pick = list(r.permutation(TY)[:5]); test = [t for t in TY if t not in pick]
    sc = {f: np.mean([KS[f, t, q] for t in pick for q in pick if t != q]) - np.mean([KS[f, t, t] for t in pick]) for f in F}; best = sorted(F, key=sc.get)[::-1][:10]
    for lab, a, b in (('UNSW -> Deakin', U, D), ('Deakin -> UNSW', D, U)):
        a, b = cap(a[a.type.isin(test)], s), cap(b[b.type.isin(test)], s)
        for nm, c in (('all', F), ('10 most stable', best), ('10 random', list(r.choice(F, 10, replace=False)))): rows.append((lab, nm, f1_score(b.type, rf(a, b, c, s), average='macro')))
Z = pd.DataFrame(rows, columns=['split', 'features', 'f1']); print(Z.groupby(['features', 'split']).f1.agg(['mean', 'std']).unstack().round(2).to_string()); Z.to_csv(f'{OUT}/stable_features_{int(W)}s.csv', index=False)
print('\n5. FALSE ALARMS of a normal-only detector (kNN, 1% target)')
def alarm(tr, te, s, n=300):
    tr = pd.concat([g.sample(min(n, len(g)), random_state=s) for _, g in tr.groupby('device')]).sample(frac=1, random_state=s); c = int(.7*len(tr)); z = StandardScaler().fit(tr[:c][F]); m = NearestNeighbors(n_neighbors=5).fit(z.transform(tr[:c][F]))
    f = lambda d: m.kneighbors(z.transform(d[F]))[0].mean(1); return f(te) > np.quantile(f(tr[c:]), .99)
rows = []
for n, q in X.groupby('ds'):
    days = sorted(q.day.unique()); a, b = q[q.day.isin(days[:4])], q[q.day.isin(days[4:])]; b = b[b.device.isin(a.device)]
    for s in range(3):
        y = alarm(a, b, s); rows += [('later days, same devices', n, d, y[b.device.values == d].mean()) for d in b.device.unique()]
        for d in q.device.unique(): rows.append(('unseen device, same network', n, d, alarm(q[q.device != d], q[q.device == d], s).mean()))
        o = X[X.ds != n]; y = alarm(o, q[q.type.notna()], s); qq = q[q.type.notna()]; rows += [('other network, shared types', n, d, y[qq.device.values == d].mean()) for d in qq.device.unique()]
A = pd.DataFrame(rows, columns=['test', 'tested_on', 'device', 'fpr']).groupby(['test', 'tested_on', 'device']).fpr.mean().reset_index(); A.to_csv(f'{OUT}/false_alarms_{int(W)}s.csv', index=False)
print(A.groupby(['test', 'tested_on']).fpr.agg(['mean', 'median', 'min', 'max', 'count']).round(3).to_string())
