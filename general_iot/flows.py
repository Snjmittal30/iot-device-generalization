"""Bidirectional flows from the packet tables: same device, protocol, peer and ports.
A flow ends after 120 s without packets or after 30 min. usage: python -I flows.py PACKET_DIR OUT.parquet"""
import sys, glob, numpy as np, pandas as pd
def flows(f, idle=120., active=1800.):
    d = pd.read_parquet(f); d['device'] = d.device.astype(str); d = d[d.len >= 20].copy()
    k = ['device', 'proto', 'peer', 'lport', 'rport']; d['k'] = d.groupby(k, sort=False).ngroup(); d = d.sort_values(['k', 'ts'], kind='stable')
    gap = d.groupby('k').ts.diff(); new = gap.isna() | (gap > idle); s = new.cumsum(); t0 = d.groupby(s).ts.transform('first'); d['fid'] = pd.factorize(pd.MultiIndex.from_arrays([s, ((d.ts - t0) // active).astype(int)]))[0]
    d['iat'] = d.groupby('fid').ts.diff(); d['tcp'] = d.proto.eq(6)
    for n, b in dict(syn=2, fin=1, rst=4, psh=8).items(): d[n] = ((d['flags'] & b) > 0) & d.tcp
    u, v = d[d.up], d[~d.up]; u = u.assign(iatu=u.groupby('fid').ts.diff()); g, gu, gv = d.groupby('fid'), u.groupby('fid'), v.groupby('fid')
    X = g.agg(ds=('ds', 'first'), day=('day', 'first'), device=('device', 'first'), proto=('proto', 'first'), rport=('rport', 'first'), lport=('lport', 'first'), peer=('peer', 'first'), local=('local', 'first'), start=('ts', 'first'), end=('ts', 'last'), pkts=('ts', 'size'),
        syn_count=('syn', 'sum'), fin_count=('fin', 'sum'), rst_count=('rst', 'sum'), psh_count=('psh', 'sum'), iat_mean=('iat', 'mean'), iat_std=('iat', 'std'), iat_max=('iat', 'max'), iat_min=('iat', 'min'))
    X['duration'] = X.end - X.start
    for n, q in (('up', gu), ('down', gv)):
        X[f'pkts_{n}'] = q.size(); X[f'bytes_{n}'] = q.len.sum(); X[f'len_{n}_mean'] = q.len.mean(); X[f'len_{n}_std'] = q.len.std(ddof=0); X[f'len_{n}_max'] = q.len.max(); X[f'payload_{n}'] = q.plen.sum(); X[f'ttl_{n}'] = q.ttl.median(); X[f'win_{n}_first'] = q.win.first(); X[f'win_{n}_max'] = q.win.max()
    X['iat_up_mean'] = gu.iatu.mean(); X['iat_up_std'] = gu.iatu.std()
    # network round trip as seen at the gateway: device SYN to server SYN-ACK
    a = u[(u['flags'] & 18) == 2].groupby('fid').ts.first(); b = v[(v['flags'] & 18) == 18].groupby('fid').ts.first(); X['rtt'] = b - a
    X = X.reset_index(drop=True); num = X.columns.difference(['ds', 'day', 'device', 'local', 'rtt', 'peer']); X[num] = X[num].fillna(0); X['pkt_rate'] = X.pkts/X.duration.clip(lower=1e-3); X['byte_rate'] = (X.bytes_up+X.bytes_down)/X.duration.clip(lower=1e-3)
    return X
if __name__ == '__main__':
    X = pd.concat([flows(f) for f in sorted(glob.glob(sys.argv[1] + '/*.parquet'))], ignore_index=True); X.to_parquet(sys.argv[2]); print(len(X), 'flows'); print(X.groupby(['ds', 'device']).agg(flows=('pkts', 'size'), pkts=('pkts', 'median'), one_way=('pkts_down', lambda s: (s == 0).mean())).round(2).to_string())
