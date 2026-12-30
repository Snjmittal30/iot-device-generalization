"""Balanced sample of windows for cameras, plugs and speakers, plus randomized copies rebuilt from packets.
usage: python -I dg_data.py PACKET_DIR OUT.npz [NETWORKS]   (for example UNSW,Deakin; default: every network)
Randomization draws, per window: hop count (TTL), packet loss, timing scale and jitter, and how much local
traffic is visible. Three strengths, four copies each."""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from features import windows, K
# device: (category, product, group held out together: one brand within a category)
# Topersun, Teckin, Yutron and Gosund plugs all run on the Tuya / Smart Life platform (MAC vendor or companion app),
# so they share firmware and cloud servers and are held out as one group.
DEV = {'Netatmo Welcome': ('camera', 'Netatmo camera', 'Netatmo'), 'Netatmo indoor camera': ('camera', 'Netatmo camera', 'Netatmo'), 'Samsung SmartCam': ('camera', 'Samsung SmartCam', 'Samsung'), 'Samsung camera': ('camera', 'Samsung Pan/Tilt', 'Samsung'),
 'TP-Link camera': ('camera', 'TP-Link camera', 'TP-Link cam'), 'TP-Link Tapo camera': ('camera', 'TP-Link Tapo', 'TP-Link cam'), 'Dropcam': ('camera', 'Dropcam', 'Dropcam'), 'Insteon camera': ('camera', 'Insteon camera', 'Insteon'),
 'TP-Link plug': ('plug', 'TP-Link plug', 'TP-Link plug'), 'iHome plug': ('plug', 'iHome plug', 'iHome'), 'Belkin Wemo switch': ('plug', 'Belkin Wemo switch', 'Belkin'), 'Topersun plug A': ('plug', 'Topersun plug', 'Topersun/Tuya'), 'Topersun plug B': ('plug', 'Topersun plug', 'Topersun/Tuya'),
 'Amazon Echo': ('speaker', 'Amazon Echo', 'Amazon'), 'Echo Show A': ('speaker', 'Echo Show', 'Amazon'), 'Echo Show B': ('speaker', 'Echo Show', 'Amazon'), 'Triby speaker': ('speaker', 'Triby speaker', 'Triby')}
_G = [f'Gosund ESP_{i}' for i in ('039AAF Socket', '032979 Plug', '10098F Socket', '0C3994 Plug', '1ACEE1 Socket', '147FF9 Plug', '10ACD8 Plug')]
# The Arlo base station is left out: it relays battery cameras and is not a camera itself.
DEV.update({'CIC ' + d: v for d, v in {
 'Netatmo Camera': ('camera', 'Netatmo camera', 'Netatmo'), 'Nest Indoor Camera': ('camera', 'Nest camera', 'Dropcam'), 'AMCREST WiFi Camera': ('camera', 'Amcrest camera', 'Amcrest'), 'Arlo Q Camera': ('camera', 'Arlo Q', 'Arlo'),
 'Borun/Sichuan-AI Camera': ('camera', 'Borun camera', 'Borun'), 'DCS8000LHA1 D-Link Mini Camera': ('camera', 'D-Link camera', 'D-Link'), 'HeimVision Smart WiFi Camera': ('camera', 'HeimVision camera', 'HeimVision'),
 'Home Eye Camera': ('camera', 'Home Eye camera', 'Home Eye'), 'Luohe Cam Dog': ('camera', 'Luohe camera', 'Luohe'), 'SIMCAM 1S (AMPAKTec)': ('camera', 'SimCam', 'SimCam'),
 'Amazon Plug': ('plug', 'Amazon plug', 'Amazon plug'), **{g: ('plug', 'Gosund plug', 'Topersun/Tuya') for g in _G}, **{f'{b} Plug {i}': ('plug', f'{b} plug', 'Topersun/Tuya') for b in ('Teckin', 'Yutron') for i in (1, 2)},
 'Amazon Alexa Echo Dot 1': ('speaker', 'Echo Dot', 'Amazon'), 'Amazon Alexa Echo Dot 2': ('speaker', 'Echo Dot', 'Amazon'), 'Amazon Alexa Echo Spot': ('speaker', 'Echo Spot', 'Amazon'), 'Amazon Alexa Echo Studio': ('speaker', 'Echo Studio', 'Amazon'),
 'Google Nest Mini': ('speaker', 'Nest Mini', 'Google'), 'Sonos One Speaker': ('speaker', 'Sonos One', 'Sonos')}.items()})
N, W, REP, S = 160, 600., 4, (.5, 1., 2.)
def randomize(p, s, r):
    k = p.w.values - p.w.min(); p = p.sort_values(K + ['ts'], kind='stable').copy(); g = p.groupby(K, sort=False).ngroup().values; m = g.max() + 1
    hops = r.integers(0, int(4*s) + 1, m); loss = r.uniform(0, .05*s, m); scale = np.exp(r.normal(0, .3*s, m)); jit = r.uniform(0, .05*s, m); hide = r.uniform(0, min(1, .5*s), m)
    p['ttl'] = np.maximum(p.ttl.values.astype(int) - hops[g], 1); w0 = p.w.values * W
    p['ts'] = w0 + np.minimum((p.ts.values - w0) * scale[g] + r.exponential(1, len(p)) * jit[g], W - 1e-3)
    seen = r.random((m, 4096))[g, p.peer.values % 4096] >= hide[g]                    # a hidden local peer is hidden for the whole window
    return p[(r.random(len(p)) >= loss[g]) & (~p.local.values | seen)]
if __name__ == '__main__':
    base, aug = [], {(i, j): [] for i in range(3) for j in range(REP)}
    def load(f):
        d = pd.read_parquet(f); d['device'] = d.device.astype(str); d = d[d.device.isin(DEV) & (d.len >= 20)].copy(); d['w'] = (d.ts // W).astype(np.int64); return d
    files = [f for f in sorted(glob.glob(sys.argv[1] + '/*.parquet')) if len(sys.argv) < 4 or os.path.basename(f).split('_')[0] in sys.argv[3].split(',')]; X = pd.concat([windows(load(f), W) for f in files], ignore_index=True).sort_values(K)
    X = pd.concat([g.sample(min(N, len(g)), random_state=0) for _, g in X.groupby(['ds', 'device'])]).sort_values(K).reset_index(drop=True)
    P = pd.concat([load(f).merge(X[K], on=K) for f in files], ignore_index=True)          # keep only packets of the sampled windows
    F = [c for c in X if c not in K + ['n']]
    tr = lambda q: X[K].merge(q, on=K, how='left')[F]
    def fix(q):
        q = q.copy(); big = [c for c in F if not c.endswith('_share')]; q[big] = np.log1p(q[big]); return q.values.astype('float32')
    A = np.stack([[fix(tr(windows(randomize(P, s, np.random.default_rng(100*i + j)), W))) for j in range(REP)] for i, s in enumerate(S)])
    np.savez_compressed(sys.argv[2], X=fix(X[F]), A=A, F=np.array(F), dev=X.device.to_numpy(dtype='U40'), ds=X.ds.to_numpy(dtype='U40'), day=X.day.to_numpy(dtype='U40'))
    print('windows', len(X), 'features', len(F), 'augmented windows lost', np.isnan(A).any(-1).mean((1, 2)).round(3)); print(X.groupby(['ds', 'device']).size().to_string())
