"""Keep header fields of packets to or from listed devices. No payload is stored.
usage: python -I extract_packets.py CAPTURE.pcap DATASET DAY OUT.parquet
DATASET is UNSW, Deakin or CIC (device names and MAC addresses from each dataset's own list); DAY can be auto"""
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
CIC = {'1c:fe:2b:98:16:dd': 'CIC Amazon Alexa Echo Dot 1', 'a0:d0:dc:c4:08:ff': 'CIC Amazon Alexa Echo Dot 2', '1c:12:b0:9b:0c:ec': 'CIC Amazon Alexa Echo Spot',
 '08:7c:39:ce:6e:2a': 'CIC Amazon Alexa Echo Studio', 'cc:f4:11:9c:d0:00': 'CIC Google Nest Mini', '48:a6:b8:f9:1b:88': 'CIC Sonos One Speaker',
 '9c:8e:cd:1d:ab:9f': 'CIC AMCREST WiFi Camera', '3c:37:86:6f:b9:51': 'CIC Arlo Base Station', '40:5d:82:35:14:c8': 'CIC Arlo Q Camera',
 'c0:e7:bf:0a:79:d1': 'CIC Borun/Sichuan-AI Camera', 'b0:c5:54:59:2e:99': 'CIC DCS8000LHA1 D-Link Mini Camera', '44:01:bb:ec:10:4a': 'CIC HeimVision Smart WiFi Camera',
 '34:75:63:73:f3:36': 'CIC Home Eye Camera', '7c:a7:b0:cd:18:32': 'CIC Luohe Cam Dog', '44:bb:3b:00:39:07': 'CIC Nest Indoor Camera',
 '70:ee:50:68:0e:32': 'CIC Netatmo Camera', '10:2c:6b:1b:43:be': 'CIC SIMCAM 1S (AMPAKTec)', 'b8:5f:98:d0:76:e6': 'CIC Amazon Plug',
 '68:57:2d:56:ac:47': 'CIC Atomi Coffee Maker', '8c:85:80:6c:b6:47': 'CIC Eufy HomeBase 2', '50:02:91:b1:68:0c': 'CIC Globe Lamp ESP_B1680C',
 'b8:f0:09:03:9a:af': 'CIC Gosund ESP_039AAF Socket', 'b8:f0:09:03:29:79': 'CIC Gosund ESP_032979 Plug', '50:02:91:10:09:8f': 'CIC Gosund ESP_10098F Socket',
 'c4:dd:57:0c:39:94': 'CIC Gosund ESP_0C3994 Plug', '50:02:91:1a:ce:e1': 'CIC Gosund ESP_1ACEE1 Socket', '24:a1:60:14:7f:f9': 'CIC Gosund ESP_147FF9 Plug',
 '50:02:91:10:ac:d8': 'CIC Gosund ESP_10ACD8 Plug', 'd4:a6:51:30:64:b7': 'CIC HeimVision SmartLife Radio/Lamp', '00:17:88:60:d6:4f': 'CIC Philips Hue Bridge',
 'b0:09:da:3e:82:6c': 'CIC Ring Base Station AC:1236', '50:14:79:37:80:18': 'CIC iRobot Roomba', '00:02:75:f6:e3:cb': 'CIC Smart Board',
 'd4:a6:51:76:06:64': 'CIC Teckin Plug 1', 'd4:a6:51:78:97:4e': 'CIC Teckin Plug 2', 'd4:a6:51:20:91:d1': 'CIC Yutron Plug 1',
 'd4:a6:51:21:6c:29': 'CIC Yutron Plug 2', 'f0:b4:d2:f9:60:95': 'CIC D-Link DCHS-161 Water Sensor', 'ac:f1:08:4e:00:82': 'CIC LG Smart TV',
 '70:ee:50:6b:a8:1a': 'CIC Netatmo Weather Station'}
MAPS = {'UNSW': UNSW, 'Deakin': DEAKIN, 'CIC': CIC}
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
COLS = ['ts','device','up','len','eth','proto','ttl','rport','lport','flags','win','plen','peer','local']
def table(R):                          # compact chunks, so that a capture of several GB fits in memory
    D = pd.DataFrame(R, columns=COLS); D['device'] = pd.Categorical(D.device, categories=sorted(set(M.values()))); return D
R, parts = [], []; n = dup = 0; U = struct.Struct('!H').unpack_from; IP2DEV = {}; seen = {}; OFF = 14 if LT == 1 else 16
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
    if len(R) >= 1000000: parts.append(table(R)); R = []
    R.append((ts, dev, up, tot, et, pr, ttl, dp if up else sp, sp if up else dp, fl, win, pl, int.from_bytes(peer[-4:], 'big'), bool(loc)))
D = pd.concat(parts + [table(R)], ignore_index=True)
DAY = sys.argv[3] if sys.argv[3] != 'auto' else str(pd.to_datetime(D.ts.min(), unit='s').date())      # auto: UTC date of the first kept packet
D['day'] = DAY; D['ds'] = sys.argv[2]; D['device'] = D.device.cat.remove_unused_categories(); D.to_parquet(sys.argv[4])
print(sys.argv[2], DAY, 'packets', n, 'duplicates', dup, 'kept', len(D), 'devices', D.device.nunique(), 'hours', round((D.ts.max()-D.ts.min())/3600, 1), flush=True)
