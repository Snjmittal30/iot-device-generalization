"""ICU <-> CICIoMT2024 on the eight sensor types both simulate.
usage: python -I cross_dataset.py ICU_DIR cic.parquet OUT_DIR [WINDOW_SECONDS]
Only packets with MQTT content are used (the ICU file holds no others). Sizes are TCP payload
sizes, because the ICU capture has a 2-byte-longer link header."""
import sys, warnings, numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
ICU, CIC, OUT = sys.argv[1:4]; W = float(sys.argv[4]) if len(sys.argv) > 4 else 60.
TOPIC = dict(AirFlow='airflow_data', ECG='EKG_data', EMG='EMG_data', Glucometer='blood_glucose_data', InfusionPump='infusion_data',
             Pulsoximeter='pulse_ox_data', BloodPressure='blood_pressure_data')
TOPIC['Body Temperature'] = 'temperature_data'
def icu():
    d = pd.read_csv(f'{ICU}/patientMonitoring.csv', low_memory=False)
    d['t'] = d['frame.time_relative'].astype(float); d['rec'] = (d.t.diff() < -1).cumsum(); d['up'] = d['tcp.dstport'].eq(1883)
    d['host'] = np.where(d.up, d['ip.src'], d['ip.dst']); d['port'] = np.where(d.up, d['tcp.srcport'], d['tcp.dstport'])
    d['mt'] = pd.to_numeric(d['mqtt.msgtype']); d['plen'] = d['tcp.len']
    tp = d[d.up & d.mt.eq(3)].groupby('host')['mqtt.topic'].agg(lambda s: s.mode()[0])
    d['tl'] = d.host.map(tp).str.len(); d['type'] = d.host.map(tp).replace({'Temperature': 'Body Temperature'}); d['ds'] = 'ICU'
    return d
def cic():
    d = pd.read_parquet(CIC); d = d[d.plen > 0].copy(); d['rec'] = 0; d['ds'] = 'CIC'; d['host'] = d.host.astype(str)
    d['tl'] = d.type.map({k: len(v) for k, v in TOPIC.items()}); return d
K = ['ds', 'type', 'host', 'rec', 'port', 'w']
def windows(d):
    d = d[d.type.isin(TOPIC)].copy(); d['w'] = (d.t // W).astype(int); d = d.sort_values(K + ['t'], kind='stable')
    d['iat'] = d.groupby(K).t.diff()
    u = d[d.up].copy(); u['iatu'] = u.groupby(K).t.diff(); p = u[u.mt == 3]
    g, gu, gp = d.groupby(K), u.groupby(K), p.groupby(K)
    X = pd.DataFrame({'pkts_up': gu.size(), 'pkts_all': g.size(), 'publishes': gp.size(), 'bytes_up': gu.plen.sum(),
        'size_up_mean': gu.plen.mean(), 'size_up_max': gu.plen.max(), 'size_up_std': gu.plen.std(ddof=0),
        'iat_up_mean': gu.iatu.mean(), 'iat_up_max': gu.iatu.max(), 'iat_up_std': gu.iatu.std(ddof=0), 'iat_all_mean': g.iat.mean()})
    X['ping_share'] = 1 - X.publishes.fillna(0)/X.pkts_up
    X['value_size'] = gp.plen.mean() - gp.tl.first() - 4      # publish size with topic name and headers removed
    X = X.fillna({'publishes': 0, 'value_size': 0, 'ping_share': 1}).fillna({c: W for c in X if c.startswith('iat')}).fillna(0).reset_index()
    k = X.groupby(['ds', 'host', 'rec', 'port']).w; X = X[(X.w > k.transform('min')) & (X.w < k.transform('max'))]
    return X
X = pd.concat([windows(icu()), windows(cic())], ignore_index=True)
X.to_csv(f'{OUT}/cross_windows_{int(W)}s.csv', index=False)
TIME = ['pkts_up', 'pkts_all', 'publishes', 'iat_up_mean', 'iat_up_max', 'iat_up_std', 'iat_all_mean', 'ping_share']
SIZE = ['size_up_mean', 'size_up_max', 'size_up_std']
SETS = {'all': TIME + SIZE + ['bytes_up'], 'timing and counts': TIME, 'packet size': SIZE, 'value size only (topic name removed)': ['value_size']}
I, C = X[X.ds == 'ICU'], X[X.ds == 'CIC']
print('window', W, 's | windows ICU', len(I), 'CIC', len(C))
med = X.groupby(['type', 'ds'])[['publishes', 'size_up_max', 'value_size']].mean().unstack().round(2); print(med.to_string())

print('\n1. SENSOR TYPE RECOGNITION, macro F1 (8 types, chance about 0.125)')
def clf(tr, te, c, s):
    m = RandomForestClassifier(200, min_samples_leaf=2, class_weight='balanced', random_state=s, n_jobs=-1).fit(tr[c], tr.type); return m.predict(te[c])
cap = lambda d, s, n=400: d.groupby('type', group_keys=False).apply(lambda g: g.assign(type=g.name).sample(min(n, len(g)), random_state=s))
rows, rec = [], []
bed = I.host.isin([f'10.5.126.{i}' for i in range(141, 149)])
half = C.w > C.w.median()
for s in range(5):
    for nm, c in SETS.items():
        for lab, tr, te in (('ICU, other bed', I[bed], I[~bed]), ('CIC, later half', C[~half], C[half]), ('ICU -> CIC', I, C), ('CIC -> ICU', C, I)):
            te = cap(te, s); p = clf(cap(tr, s), te, c, s); rows.append((nm, lab, f1_score(te.type, p, average='macro')))
            if nm == 'all' and '->' in lab: rec += [(lab, t, (p[te.type.values == t] == t).mean()) for t in sorted(TOPIC)]
R = pd.DataFrame(rows, columns=['features', 'split', 'f1']); R.to_csv(f'{OUT}/cross_type_f1_{int(W)}s.csv', index=False)
print(R.groupby(['features', 'split']).f1.mean().unstack().round(3).to_string()); print('max sd over seeds', R.groupby(['features', 'split']).f1.std().max().round(3))
print('recall by type, all features'); print(pd.DataFrame(rec, columns=['dir', 'type', 'recall']).groupby(['type', 'dir']).recall.mean().unstack().round(2).to_string())

print('\n2. FEATURE STABILITY: distance between distributions (KS, 0 = same, 1 = no overlap)')
rows = []
ty = sorted(TOPIC)
for f in SETS['all'] + ['value_size']:
    g = {(d, t): x[f].values for (d, t), x in X.groupby(['ds', 'type'])}
    b1, b2 = I[bed], I[~bed]
    rows.append((f, np.mean([ks_2samp(b1[b1.type == t][f], b2[b2.type == t][f], method='asymp').statistic for t in ty]),
        np.mean([ks_2samp(g['ICU', t], g['CIC', t], method='asymp').statistic for t in ty]),
        np.mean([ks_2samp(g['ICU', t], g['CIC', q], method='asymp').statistic for t in ty for q in ty if t != q]),
        spearmanr([g['ICU', t].mean() for t in ty], [g['CIC', t].mean() for t in ty])[0]))
S = pd.DataFrame(rows, columns=['feature', 'same_type_other_bed', 'same_type_other_dataset', 'diff_type_other_dataset', 'rank_corr_of_type_means'])
S.to_csv(f'{OUT}/cross_feature_stability_{int(W)}s.csv', index=False); print(S.round(2).to_string(index=False))

print('\n3. FALSE ALARMS of a normal-only kNN detector (1% target)')
def knn(tr, te, c, s):
    tr = tr.sample(frac=1, random_state=s); n = int(.7*len(tr)); sc = StandardScaler().fit(tr[:n][c]); nn = NearestNeighbors(n_neighbors=5).fit(sc.transform(tr[:n][c]))
    f = lambda d: nn.kneighbors(sc.transform(d[c]))[0].mean(1); th = np.quantile(f(tr[n:]), .99); return f(te) > th
rows = []
for s in range(5):
    for nm, c in list(SETS.items())[:3]:
        for lab, tr, te in (('ICU, other bed', I[bed], I[~bed]), ('CIC, later half', C[~half], C[half]), ('ICU -> CIC', I, C), ('CIC -> ICU', C, I)):
            te = cap(te, s); a = knn(cap(tr, s), te, c, s)
            rows += [(nm, lab, s, t, a[te.type.values == t].mean()) for t in ty]
Q = pd.DataFrame(rows, columns=['features', 'split', 'seed', 'type', 'fpr']); Q.to_csv(f'{OUT}/cross_false_alarms_{int(W)}s.csv', index=False)
print(Q.groupby(['features', 'split']).fpr.mean().unstack().round(3).to_string()); print('by type, all features'); print(Q[Q.features == 'all'].groupby(['type', 'split']).fpr.mean().unstack().round(2).to_string())
