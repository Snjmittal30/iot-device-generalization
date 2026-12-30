"""Keep header fields of packets to or from listed devices. No payload is stored.
usage: python -I extract_packets.py CAPTURE.pcap DATASET DAY OUT.parquet
DATASET is UNSW or Deakin (device names and MAC addresses from each dataset's own list)"""
import sys, struct, numpy as np, pandas as pd
UNSW = {'d0:52:a8:00:67:5e':'SmartThings hub','44:65:0d:56:cc:d3':'Amazon Echo','70:ee:50:18:34:43':'Netatmo Welcome','f4:f2:6d:93:51:f1':'TP-Link camera',
 '00:16:6c:ab:6b:88':'Samsung SmartCam','30:8c:fb:2f:e4:b2':'Dropcam','00:62:6e:51:27:2e':'Insteon camera','e8:ab:fa:19:de:4f':'Insteon camera','00:24:e4:11:18:a8':'Withings baby monitor',
 'ec:1a:59:79:f4:89':'Belkin Wemo switch','50:c7:bf:00:56:39':'TP-Link plug','74:c6:3b:29:d7:1d':'iHome plug','ec:1a:59:83:28:11':'Belkin Wemo motion','18:b4:30:25:be:e4':'Nest Protect',
 '70:ee:50:03:b8:ac':'Netatmo weather','00:24:e4:1b:6f:96':'Withings scale','74:6a:89:00:2e:25':'Blipcare BP','00:24:e4:20:28:c6':'Withings Aura sleep','d0:73:d5:01:83:08':'LiFX bulb',
 '18:b7:9e:02:20:44':'Triby speaker','e0:76:d0:33:bb:85':'Pix-Star frame','70:5a:0f:e4:9b:c0':'HP printer','30:8c:fb:b6:ea:45':'Nest Dropcam'}
DEAKIN = {'40:f6:bc:bc:89:7b':'Echo Dot 4','68:3a:48:0d:d4:1c':'Aeotec hub','70:ee:50:57:95:29':'Netatmo indoor camera','54:af:97:bb:8d:8f':'TP-Link Tapo camera','70:09:71:9d:ad:10':'Samsung monitor',
 '00:16:6c:d7:d5:f9':'Samsung camera','40:ac:bf:29:04:d4':'EZVIZ camera','10:5a:17:b8:a2:0b':'Topersun plug A','10:5a:17:b8:9f:70':'Topersun plug B','fc:67:1f:53:fa:6e':'Perfk motion A','1c:90:ff:bf:89:46':'Perfk motion B',
 'cc:a7:c1:6a:b5:78':'Nest Protect','70:ee:50:96:bb:dc':'Netatmo weather','00:24:e4:e3:15:6e':'Withings Body+ A','00:24:e4:e4:55:26':'Withings Body+ B','00:24:e4:f6:91:38':'Withings BP A','00:24:e4:f7:ee:ac':'Withings BP B',
 '70:3a:2d:4a:48:e2':'Tuya doorbell','b0:02:47:6f:63:37':'Pix-Star frame','84:69:93:27:ad:35':'HP Envy','18:48:be:31:4b:49':'Echo Show A','74:d4:23:32:a2:d7':'Echo Show B','6e:fe:2f:5a:d7:7e':'Galaxy Watch','90:48:6c:08:da:8a':'Ring doorbell'}
MAPS = {'UNSW': UNSW, 'Deakin': DEAKIN}
M = {bytes.fromhex(k.replace(':', '')): v for k, v in MAPS[sys.argv[2]].items()}
f = open(sys.argv[1], 'rb', buffering=1 << 22); h = f.read(24); mg = h[:4]
if mg == b'\x0a\x0d\x0d\x0a':
    import dpkt; LT = 1
    f.seek(0); it = ((t, b, len(b)) for t, b in dpkt.pcapng.Reader(f))
else:
    e = '<' if mg in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1') else '>'; div = 1e9 if mg in (b'\x4d\x3c\xb2\xa1', b'\xa1\xb2\x3c\x4d') else 1e6
    LT = struct.unpack(e+'I', h[20:24])[0] & 0xffff; assert LT in (1, 113), LT
    def it_():
        S = struct.Struct(e+'IIII')
        while True:
            q = f.read(16)
            if len(q) < 16: return
            a, b, c, w = S.unpack(q); yield a + b/div, f.read(c), w
    it = it_()
# Deakin was captured in "cooked" mode: only the sender's MAC is stored, and a bridged packet is
# recorded once per interface. Replies are matched by the device's current IP address, and copies
# of one packet (same addresses, IP id, ports/sequence, length) within 50 ms are dropped.
R = []; n = dup = 0; U = struct.Struct('!H').unpack_from; IP2DEV = {}; seen = {}; OFF = 14 if LT == 1 else 16
for ts, b, w in it:
    n += 1
    if len(b) < OFF + 20: continue
    src = b[6:12]; et = U(b, OFF-2)[0]; o3 = OFF
    if et == 0x8100: et = U(b, OFF+2)[0]; o3 += 4
    if et not in (0x0800, 0x86dd): continue
    x = b[o3:o3+80]
    if et == 0x0800:
        if len(x) < 20: continue
        s_, d_ = x[12:16], x[16:20]; hl = (x[0] & 15)*4; pr = x[9]; ttl = x[8]; tot = U(x, 2)[0]; frag = U(x, 6)[0] & 0x1fff; key = x[4:6]
    else:
        if len(x) < 40: continue
        s_, d_ = x[8:24], x[24:40]; hl = 40; pr = x[6]; ttl = x[7]; tot = U(x, 4)[0] + 40; frag = 0; key = b''
    up = src in M
    if up: dev = M[src]
    elif LT == 1: dev = M.get(b[:6])
    else: dev = IP2DEV.get(d_)
    if dev is None: continue
    if up and LT == 113 and et == 0x0800 and s_[0] in (10, 172, 192): IP2DEV[s_] = dev
    k = (s_, d_, key, pr, tot, x[hl:hl+6] + x[hl+8:hl+16] if pr == 17 else x[hl:hl+12])   # the gateway's own UDP replies are captured before and after their checksum is filled in
    if ts - seen.get(k, 0) < .05: dup += 1; continue
    seen[k] = ts
    if len(seen) > 200000: seen = {q: v for q, v in seen.items() if ts - v < 1}
    peer = d_ if up else s_
    if et == 0x86dd: loc = peer[0] >= 0xfc
    else: loc = peer[0] in (10, 127) or peer[0] >= 224 or peer[:2] in (b'\xc0\xa8', b'\xa9\xfe') or peer[0] == 172 and 16 <= peer[1] < 32
    sp = dp = fl = win = pl = 0
    if not frag and len(x) >= hl+8:
        if pr == 6 and len(x) >= hl+16: sp, dp = U(x, hl)[0], U(x, hl+2)[0]; fl = x[hl+13]; win = U(x, hl+14)[0]; pl = tot - hl - (x[hl+12] >> 4)*4
        elif pr == 17: sp, dp = U(x, hl)[0], U(x, hl+2)[0]; pl = U(x, hl+4)[0] - 8
    R.append((ts, dev, up, tot, et, pr, ttl, dp if up else sp, sp if up else dp, fl, win, pl, int.from_bytes(peer[-4:], 'big'), bool(loc)))
D = pd.DataFrame(R, columns=['ts','device','up','len','eth','proto','ttl','rport','lport','flags','win','plen','peer','local'])
D['day'] = sys.argv[3]; D['ds'] = sys.argv[2]; D['device'] = D.device.astype('category'); D.to_parquet(sys.argv[4])
print(sys.argv[2], sys.argv[3], 'packets', n, 'duplicates', dup, 'kept', len(D), 'devices', D.device.nunique(), 'hours', round((D.ts.max()-D.ts.min())/3600, 1), flush=True)
