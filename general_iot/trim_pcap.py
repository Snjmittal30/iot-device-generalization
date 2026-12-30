"""Make small header-only copies of large captures. Standard library only; the originals are only read.
usage: python trim_pcap.py CAPTURE_FOLDER OUT_FOLDER
Keeps the first 128 bytes of each packet, which covers all headers the study uses, and compresses the result.
Files that are still downloading (cut off, or changed in the last 2 minutes) are skipped and named."""
import gzip, os, pathlib, struct, sys, time
SNAP = 128; src, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob('*.pcap')):
    o = out / (f.stem.replace(' ', '_') + '.trim.pcap.gz'); size = f.stat().st_size
    if o.exists(): print('ALREADY DONE', f.name); continue
    if time.time() - f.stat().st_mtime < 120: print('SKIPPED, changed less than 2 minutes ago', f.name); continue
    tmp = o.with_suffix('.part'); n = 0; pos = 24; ok = True
    with open(f, 'rb', buffering=1 << 22) as i, open(tmp, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=4, mtime=0) as g:
        h = i.read(24); e = {b'\xd4\xc3\xb2\xa1': '<', b'\x4d\x3c\xb2\xa1': '<', b'\xa1\xb2\xc3\xd4': '>', b'\xa1\xb2\x3c\x4d': '>'}.get(h[:4])
        if e is None: print('SKIPPED, not a classic pcap file', f.name); ok = False
        else:
            g.write(h); S = struct.Struct(e + 'IIII'); buf = []
            while True:
                q = i.read(16)
                if not q: break
                if len(q) < 16: ok = False; break
                a, b, c, w = S.unpack(q); d = i.read(c)
                if len(d) < c or c > 1 << 20: ok = False; break
                k = min(c, SNAP); buf.append(S.pack(a, b, k, w)); buf.append(d[:k]); n += 1
                if n % 50000 == 0: g.write(b''.join(buf)); buf = []
            g.write(b''.join(buf))
            if not ok: print('SKIPPED, cut off or damaged after', n, 'packets', f.name)
    if ok and f.stat().st_size == size: os.replace(tmp, o); print('DONE', f.name, n, 'packets', size, 'bytes ->', o.stat().st_size, 'bytes', flush=True)
    else: os.remove(tmp)
