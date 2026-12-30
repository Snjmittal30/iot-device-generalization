"""Why do models trained on one network fail on the other? Flow statistics of matching devices, normal traffic only.
usage: python -I flow_shift.py FLOWS.parquet OUT_DIR [NETWORK_A NETWORK_B]   (default: UNSW Deakin)"""
import sys, warnings, numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
warnings.filterwarnings('ignore'); pd.set_option('display.width', 220)
f = pd.read_parquet(sys.argv[1]); OUT = sys.argv[2]; NA, NB = sys.argv[3:5] if len(sys.argv) > 4 else ('UNSW', 'Deakin')
DEVS = {'UNSW': {'Netatmo weather station': ['Netatmo weather'], 'Netatmo camera': ['Netatmo Welcome'], 'Pix-Star frame': ['Pix-Star frame'], 'Amazon Echo': ['Amazon Echo'], 'SmartThings hub': ['SmartThings hub'], 'HP printer': ['HP printer'],
  'Samsung camera': ['Samsung SmartCam'], 'TP-Link camera': ['TP-Link camera'], 'Smart plug': ['TP-Link plug', 'iHome plug', 'Belkin Wemo switch'], 'Motion sensor': ['Belkin Wemo motion'], 'Nest camera': ['Dropcam', 'Nest Dropcam']},
 'Deakin': {'Netatmo weather station': ['Netatmo weather'], 'Netatmo camera': ['Netatmo indoor camera'], 'Pix-Star frame': ['Pix-Star frame'], 'Amazon Echo': ['Echo Show A', 'Echo Show B'], 'SmartThings hub': ['Aeotec hub'], 'HP printer': ['HP Envy'],
  'Samsung camera': ['Samsung camera'], 'TP-Link camera': ['TP-Link Tapo camera'], 'Smart plug': ['Topersun plug A', 'Topersun plug B'], 'Motion sensor': ['Perfk motion A', 'Perfk motion B']},
 'CIC': {'Netatmo weather station': ['CIC Netatmo Weather Station'], 'Netatmo camera': ['CIC Netatmo Camera'], 'Nest camera': ['CIC Nest Indoor Camera'],
  'Amazon Echo': ['CIC Amazon Alexa Echo Dot 1', 'CIC Amazon Alexa Echo Dot 2', 'CIC Amazon Alexa Echo Spot', 'CIC Amazon Alexa Echo Studio'],
  'Smart plug': ['CIC Amazon Plug', 'CIC Teckin Plug 1', 'CIC Teckin Plug 2', 'CIC Yutron Plug 1', 'CIC Yutron Plug 2'] + [f'CIC Gosund ESP_{i}' for i in ('039AAF Socket', '032979 Plug', '10098F Socket', '0C3994 Plug', '1ACEE1 Socket', '147FF9 Plug', '10ACD8 Plug')]}}
MATCH = {'Netatmo weather station': 'same product', 'Netatmo camera': 'same product', 'Pix-Star frame': 'same product', 'Smart plug': 'same type only', 'Motion sensor': 'same type only'}
on = set(zip(f.ds, f.device)); keep = lambda d, t: [x for x in DEVS[d].get(t, []) if (d, x) in on]
PAIR = {t: (keep(NA, t), keep(NB, t), MATCH.get(t, 'same brand')) for t in DEVS['UNSW'] if keep(NA, t) and keep(NB, t)}; f = f[f.ds.isin([NA, NB])].copy()
UNITS = [('Echo Show A', 'Echo Show B'), ('Topersun plug A', 'Topersun plug B'), ('Perfk motion A', 'Perfk motion B'), ('CIC Amazon Alexa Echo Dot 1', 'CIC Amazon Alexa Echo Dot 2'), ('CIC Teckin Plug 1', 'CIC Teckin Plug 2'), ('CIC Yutron Plug 1', 'CIC Yutron Plug 2')]
T = list(PAIR); MAP = {(NA, d): t for t, p in PAIR.items() for d in p[0]} | {(NB, d): t for t, p in PAIR.items() for d in p[1]}
G = {'packet size': ['len_up_mean', 'len_up_std', 'len_up_max', 'len_down_mean', 'len_down_std', 'len_down_max'], 'volume': ['pkts_up', 'pkts_down', 'bytes_up', 'bytes_down', 'payload_up', 'payload_down'],
 'timing': ['duration', 'iat_mean', 'iat_std', 'iat_max', 'iat_min', 'iat_up_mean', 'iat_up_std', 'pkt_rate', 'byte_rate'], 'TTL and TCP window': ['ttl_up', 'ttl_down', 'win_up_first', 'win_up_max', 'win_down_first', 'win_down_max'], 'TCP flags and protocol': ['syn_count', 'fin_count', 'rst_count', 'psh_count', 'proto']}
F = sum(G.values(), []); f['type'] = [MAP.get(k) for k in zip(f.ds, f.device)]
name = {53: 'DNS', 123: 'NTP', 67: 'DHCP', 5353: 'discovery', 1900: 'discovery', 137: 'discovery', 138: 'discovery', 443: 'HTTPS', 80: 'HTTP'}
pr = f.proto.map({6: 'TCP', 17: 'UDP', 1: 'ping/ICMP', 58: 'ping/ICMP', 2: 'multicast control', 0: 'multicast control'}).fillna('other')
f['svc'] = np.where(f.proto.isin([6, 17]) & f.rport.isin(name), f.rport.map(name), np.where(f.proto.isin([6, 17]), np.where(f.local, 'local ', 'internet ') + pr.astype(str) + ' app', pr)); f.loc[f.svc.isin(['HTTPS', 'HTTP']) & f.local, 'svc'] = 'local TCP app'
s = f[f.type.notna()]; N = 600
def smp(q, n=N, seed=0): return q.sample(min(n, len(q)), random_state=seed)
def ksv(a, b, c=F): return np.array([ks_2samp(a[x], b[x], method='asymp').statistic for x in c])
def tv(a, b): return .5*a.svc.value_counts(normalize=True).sub(b.svc.value_counts(normalize=True), fill_value=0).abs().sum()
B = {(d, t): smp(q) for (d, t), q in s.groupby(['ds', 'type'])}; full = dict(list(s.groupby(['ds', 'type'])))

print('1. HOW BIG IS THE SHIFT? mean KS distance over', len(F), 'flow features (0 same, 1 no overlap), and service-mix distance')
rows = []; early = {'UNSW': lambda d: d < '16-10-02', 'Deakin': lambda d: d < '2024'}; mid = sorted(f[f.ds == 'CIC'].day.unique()); early['CIC'] = lambda d: d < mid[len(mid)//2]   # first half of the CIC days
for (d, t), q in full.items():
    a, b = q[early[d](q.day)], q[~early[d](q.day)]
    if min(len(a), len(b)) > 50: rows.append((f'same device, other days ({d})', t, ksv(smp(a), smp(b)), tv(a, b)))
for x, y in UNITS:
    a, b = f[(f.device == x)], f[(f.device == y)]
    if min(len(a), len(b)) < 50: continue
    m = a.day.isin(b.day.unique()); rows.append(('two units of one model, same network and days', x, ksv(smp(a[m]), smp(b)), tv(a[m], b)))
for t in T: rows.append((f'{PAIR[t][2]}, other network', t, ksv(B[NA, t], B[NB, t]), tv(full[NA, t], full[NB, t])))
for d in (NA, NB):
    for i, t in enumerate(T):
        for q in T[i+1:]: rows.append((f'different types, same network ({d})', t + ' / ' + q, ksv(B[d, t], B[d, q]), tv(full[d, t], full[d, q])))
for t in T:
    for q in T:
        if t != q: rows.append(('different types, other network', t + ' / ' + q, ksv(B[NA, t], B[NB, q]), tv(full[NA, t], full[NB, q])))
K = pd.DataFrame([(a, b, v.mean(), m, *v) for a, b, v, m in rows], columns=['comparison', 'pair', 'mean_ks', 'service_distance'] + F); K.to_csv(f'{OUT}/flow_ks.csv', index=False)
print(K.groupby('comparison', sort=False)[['mean_ks', 'service_distance']].agg(['mean', 'min', 'max']).round(2).to_string())
D = np.array([[ksv(B[NA, a], B[NB, b]).mean() for a in T] for b in T]); r = [(D[i] < D[i, i]).sum() + 1 for i in range(len(T))]; print('\nclosest type in the first network for each type of the second'); print(pd.DataFrame(dict(type=T, closest=[T[i] for i in D.argmin(1)], rank_of_true_match=r, ks_true=np.diag(D).round(2), ks_closest=D.min(1).round(2))).to_string(index=False))

print('\n2. SERVICE MIX, % of flows'); mix = s.groupby(['type', 'ds']).svc.value_counts(normalize=True).unstack(fill_value=0).mul(100).round(0).astype(int); print(mix.to_string()); mix.to_csv(f'{OUT}/flow_service_mix.csv')
print('\n3. SHIFT LEFT AFTER MATCHING THE SERVICE MIX'); rows = []
for t in T:
    a, b = full[NA, t], full[NB, t]; ca, cb = a.svc.value_counts(), b.svc.value_counts(); cm = [x for x in ca.index if ca[x] >= 20 and cb.get(x, 0) >= 20]
    row = dict(type=t, raw=ksv(B[NA, t], B[NB, t]).mean(), flows_in_common_a=ca[cm].sum()/ca.sum(), flows_in_common_b=cb[cm].sum()/cb.sum())
    if cm: row['same_service_mix'] = np.mean([ksv(smp(a[a.svc == x], 300), smp(b[b.svc == x], 300)).mean() for x in cm]); row['services'] = ', '.join(cm)
    rows.append(row)
M = pd.DataFrame(rows).round(2); print(M.to_string(index=False)); M.to_csv(f'{OUT}/flow_matched_service.csv', index=False)
print('per service, mean KS between the matching devices'); rows = []
for x in ('HTTPS', 'DNS', 'NTP', 'DHCP', 'discovery', 'internet TCP app', 'HTTP'):
    v = {t: ksv(smp(full[NA, t][full[NA, t].svc == x], 300), smp(full[NB, t][full[NB, t].svc == x], 300)) for t in T if min((full[d, t].svc == x).sum() for d in (NA, NB)) >= 20}
    if v: m = pd.DataFrame(v, index=F).mean(axis=1); rows.append(dict(service=x, pairs=len(v), mean_ks=m.mean(), **{g: m[c].mean() for g, c in G.items()}))
print(pd.DataFrame(rows).round(2).to_string(index=False))

print('\n4. MEDIANS ON THE SAME SERVICE'); C = ['pkts_up', 'pkts_down', 'bytes_up', 'bytes_down', 'len_down_max', 'len_up_max', 'duration', 'iat_mean', 'rtt', 'ttl_up', 'ttl_down', 'win_up_first', 'win_down_first']
q = s[s.svc.isin(['HTTPS', 'DNS', 'NTP', 'internet TCP app'])].groupby(['svc', 'type', 'ds'])[C].median(); n = s.groupby(['svc', 'type', 'ds']).size(); q['n'] = n; q = q[q.n >= 20]; q = q[q.groupby(level=[0, 1]).n.transform('size') == 2]; print(q.round(3).to_string()); q.to_csv(f'{OUT}/flow_medians_same_service.csv')
tcp = f[(f.proto == 6) & ~f.local & (f.pkts_down > 0)]; print('largest incoming internet TCP packet per device'); print(tcp.groupby(['ds', 'device']).len_down_max.max().groupby('ds').agg(lambda v: v.value_counts().to_dict()).to_string()); print('incoming TTL > 128 share', tcp.groupby('ds').ttl_down.agg(lambda v: (v > 128).mean()).round(2).to_dict(), ' DNS answered by local resolver', f[f.svc == 'DNS'].groupby('ds').local.mean().round(2).to_dict())

print('\n5. MODEL TEST: device type from single flows, macro F1,', len(T), 'types, chance about', round(1/len(T), 2))
cap = lambda q, s, n=N: pd.concat([smp(g, n, s) for _, g in q.groupby('type')])
fit = lambda a, s, c=F: RandomForestClassifier(150, min_samples_leaf=2, class_weight='balanced', random_state=s, n_jobs=-1).fit(a[c], a.type); mf = lambda m, b, c=F: f1_score(b.type, m.predict(b[c]), average='macro', labels=sorted(b.type.unique()))
rows = []; U, V = s[s.ds == NA], s[s.ds == NB]
for sd in range(5):
    for d, q in ((NA, U), (NB, V)):
        a, b = q[early[d](q.day)], q[~early[d](q.day)]; cm = set(a.type) & set(b.type); a, b = a[a.type.isin(cm)], b[b.type.isin(cm)]; rows.append(('within network, later days', d, mf(fit(cap(a, sd), sd), cap(b, sd))))
    for d, a, b in ((f'{NA} -> {NB}', U, V), (f'{NB} -> {NA}', V, U)):
        A0, B0 = cap(a, sd), cap(b, sd); m = fit(A0, sd); rows.append(('across networks', d, mf(m, B0))); R = np.random.default_rng(sd)
        donor = B0.type.map(lambda t: 0).values; ix = np.empty(len(B0), int); tv_ = A0.type.values
        for t in T: k = B0.type.values == t; ix[k] = R.choice(np.flatnonzero(tv_ == t), k.sum())
        for g, c in G.items():
            z = B0.copy(); z[c] = A0[c].values[ix]; rows.append((f'repair only {g}', d, mf(m, z)))
            o = [x for x in F if x not in c]; z = B0.copy(); z[o] = A0[o].values[ix]; rows.append((f'repair all except {g}', d, mf(m, z)))
        # train and test on a shared service only, or without device-stack features
        for x in ('HTTPS', 'DNS', 'NTP'):
            p, q = a[a.svc == x], b[b.svc == x]; cm = [t for t in T if (p.type == t).sum() >= 20 and (q.type == t).sum() >= 20]
            if len(cm) > 2: rows.append((f'only {x} flows ({len(cm)} types)', d, mf(fit(cap(p[p.type.isin(cm)], sd), sd), cap(q[q.type.isin(cm)], sd))))
        # change the training mix of services to the target's, using the target's labels (diagnostic only)
        w = []
        for t in T:
            p = a[a.type == t]; h = b[b.type == t].svc.value_counts(normalize=True); e = p.svc.map(h).fillna(0)/p.svc.map(p.svc.value_counts()); w.append(p.sample(N, replace=True, weights=e, random_state=sd) if e.sum() > 0 else smp(p, N, sd))
        rows.append(('training flows resampled to the target service mix', d, mf(fit(pd.concat(w), sd), B0)))
R = pd.DataFrame(rows, columns=['test', 'direction', 'f1']); R.to_csv(f'{OUT}/flow_model_tests.csv', index=False); print(R.groupby(['test', 'direction'], sort=False).f1.mean().unstack().round(2).to_string())
print('\n6. CAN A MODEL TELL THE NETWORK from a flow of the matching device? AUC (0.5 = no), and top features. Control: tell early from late days of one network'); rows = []
def auc(a, yy): k = np.random.default_rng(0).random(len(a)) < .6; m = RandomForestClassifier(150, min_samples_leaf=2, class_weight='balanced', random_state=0, n_jobs=-1).fit(a[F][k], yy[k]); return roc_auc_score(yy[~k], m.predict_proba(a[F][~k])[:, 1]), m
def ctrl(d, t):
    q = full[d, t]; e = early[d](q.day); a = pd.concat([smp(q[e]), smp(q[~e])]) if min(e.sum(), (~e).sum()) > 50 else None; return np.nan if a is None else auc(a, early[d](a.day).values)[0]
for t in T:
    a = pd.concat([smp(full[NA, t]), smp(full[NB, t])]); v, m = auc(a, (a.ds == NA).values); rows.append((t, v, ctrl(NA, t), ctrl(NB, t), ', '.join(pd.Series(m.feature_importances_, F).nlargest(3).index)))
print(pd.DataFrame(rows, columns=['type', 'auc_network', f'auc_days_{NA}', f'auc_days_{NB}', 'top features']).round(2).to_string(index=False))
