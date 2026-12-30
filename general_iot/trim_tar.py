"""Make small header-only copies of the captures inside a .tar.gz, without unpacking it to disk.
Standard library only; the archive is only read. usage: python trim_tar.py ARCHIVE.tar.gz OUT_FOLDER PREFIX
Keeps the first 128 bytes of each packet. Stops if less than 3 GB of disk space is left."""
import gzip, os, pathlib, re, shutil, struct, sys, tarfile, time
SNAP = 128; src, out, prefix = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
MAGIC = {b'\xd4\xc3\xb2\xa1': '<', b'\x4d\x3c\xb2\xa1': '<', b'\xa1\xb2\xc3\xd4': '>', b'\xa1\xb2\x3c\x4d': '>'}
with tarfile.open(src, 'r|gz') as t:
    for m in t:
        if not m.isfile(): continue
        base = m.name.replace('\\', '/').split('/')[-1]
        if not base.lower().endswith(('.pcap', '.pcapng')) or base.startswith('._'): print('OTHER FILE', m.name, m.size, flush=True); continue
        o = out / (prefix + re.sub(r'[^A-Za-z0-9_-]+', '_', base.rsplit('.', 1)[0]) + '.trim.pcap.gz')
        if o.exists(): print('ALREADY DONE', m.name, m.size, flush=True); continue
        if shutil.disk_usage(out).free < 3e9: print('STOPPED, less than 3 GB of disk space left'); break
        i = t.extractfile(m); h = i.read(24); e = MAGIC.get(h[:4])
        if e is None: print('SKIPPED, not a classic pcap file', m.name, m.size, flush=True); continue
        tmp = str(o) + '.part'; S = struct.Struct(e + 'IIII'); buf = []; n = 0; ok = True; first = last = None
        with open(tmp, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=4, mtime=0) as g:
            g.write(h); data = b''; p = 0; end = False
            while True:
                if len(data) - p < 16 + (1 << 18) and not end:       # refill, so that one whole packet is always in memory
                    d = i.read(1 << 22); end = not d; data = data[p:] + d; p = 0
                if p == len(data): break
                if len(data) - p < 16: ok = False; break
                a, b, c, w = S.unpack_from(data, p)
                if p + 16 + c > len(data): ok = False; break
                k = min(c, SNAP); buf.append(S.pack(a, b, k, w)); buf.append(data[p+16:p+16+k]); p += 16 + c; n += 1; first = first or a; last = a
                if n % 50000 == 0: g.write(b''.join(buf)); buf = []
            g.write(b''.join(buf))
        utc = lambda s: time.strftime('%Y-%m-%d %H:%M', time.gmtime(s or 0))
        if ok and n: os.replace(tmp, o); print('DONE', m.name, n, 'packets', m.size, 'bytes ->', o.stat().st_size, 'bytes,', utc(first), 'to', utc(last), 'UTC', flush=True)
        else: os.remove(tmp); print('SKIPPED, cut off or damaged after', n, 'packets', m.name, flush=True)
print('FINISHED', round(time.time() - t0), 's')
