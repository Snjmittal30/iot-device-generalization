"""Traffic features per device and time window, shared by all scripts."""
import numpy as np, pandas as pd
K = ['ds', 'day', 'device', 'w']
def windows(d, W=600., WAN=False):
    if isinstance(d, str): d = pd.read_parquet(d)
    d['device'] = d.device.astype(str); d = d[d.len >= 20].copy()     # shorter "IP" records are link-layer frames
    if WAN: d = d[~d.local]
    d['w'] = (d.ts // W).astype(np.int64); d = d.sort_values(K + ['ts'], kind='stable'); d['iat'] = d.groupby(K).ts.diff()
    d['sec'] = (d.ts // 10).astype(np.int64); tcp, udp = d.proto.eq(6), d.proto.eq(17)
    for n, m in dict(tcp_share=tcp, udp_share=udp, icmp_share=d.proto.isin([1, 58]), local_share=d.local, https_share=tcp & d.rport.eq(443), http_share=tcp & d.rport.eq(80), dns_share=d.rport.eq(53), ntp_share=d.rport.eq(123),
        discovery_share=d.rport.isin([1900, 5353]), syn_share=tcp & (d['flags'] & 2 > 0), push_share=tcp & (d['flags'] & 8 > 0), fin_rst_share=tcp & (d['flags'] & 5 > 0), payload_share=d.plen > 0).items(): d[n] = m.astype(float)
    g = d.groupby(K); X = g[[c for c in d if c.endswith('_share')]].mean()
    u = d[d.up].copy(); v = d[~d.up]; u['iatu'] = u.groupby(K).ts.diff(); gu, gv = u.groupby(K), v.groupby(K); gt = u[u.proto == 6].groupby(K)
    X = X.assign(pkts_up=gu.size(), pkts_down=gv.size(), bytes_up=gu.len.sum(), bytes_down=gv.len.sum(), len_up_mean=gu.len.mean(), len_up_std=gu.len.std(ddof=0), len_up_max=gu.len.max(), len_up_median=gu.len.median(),
        len_down_mean=gv.len.mean(), len_down_std=gv.len.std(ddof=0), len_down_max=gv.len.max(), iat_up_mean=gu.iatu.mean(), iat_up_std=gu.iatu.std(ddof=0), iat_up_median=gu.iatu.median(), iat_up_max=gu.iatu.max(), iat_all_std=g.iat.std(ddof=0),
        active_bins=g.sec.nunique(), ttl_up_median=gu.ttl.median(), window_up_median=gt.win.median(), window_up_max=gt.win.max(), n_peers=g.peer.nunique(), n_remote_ports=gu.rport.nunique())
    X['down_up_ratio'] = X.pkts_down.fillna(0) / X.pkts_up; X['n'] = g.size()
    return X[(X.n >= 5) & (X.pkts_up >= 2)].fillna(0).reset_index()
