"""Extract MQTT packets of the 15 simulated CICIoMT2024 devices to a small table.
usage: python -I cic_extract.py Benign_train.pcap OUT.parquet"""
import sys, socket, dpkt, pandas as pd
NAMES = {1:'BloodPressure',2:'Body Temperature',3:'AirFlow',4:'ECG',5:'Fall',6:'UricAcid',7:'SleepRing',8:'Scale',9:'Glucometer',10:'EMG',11:'GSR',12:'Pulsoximeter',13:'InfusionPump',14:'Spirometer',15:'BabyPosition'}
f = open(sys.argv[1], 'rb')
try: r = dpkt.pcap.Reader(f)
except ValueError: f.seek(0); r = dpkt.pcapng.Reader(f)
rows, t0 = [], None
for ts, b in r:
    t0 = t0 or ts
    if b[12:14] != b'\x08\x00' or b[23] != 6: continue
    s, d = socket.inet_ntoa(b[26:30]), socket.inet_ntoa(b[30:34])
    if not (s.startswith('10.0.0.') and d.startswith('10.0.0.')): continue
    o = 14 + (b[14] & 15)*4; sp, dp = int.from_bytes(b[o:o+2], 'big'), int.from_bytes(b[o+2:o+4], 'big')
    if 1883 not in (sp, dp): continue
    p = b[o + (b[o+12] >> 4)*4: 14 + int.from_bytes(b[16:18], 'big')]
    up = dp == 1883; h = int((s if up else d).split('.')[-1])
    if h in NAMES: rows.append((ts - t0, h, NAMES[h], sp if up else dp, up, len(p), p[0] >> 4 if p else 0, (p[0] >> 1) & 3 if p else 0))
pd.DataFrame(rows, columns=['t','host','type','port','up','plen','mt','qos']).to_parquet(sys.argv[2])
