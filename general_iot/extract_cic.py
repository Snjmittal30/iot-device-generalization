"""Extract packet headers from every CIC IoT 2022 capture under a folder. Works on Windows, macOS and Linux.
usage: python extract_cic.py CAPTURE_FOLDER [OUT_FOLDER]
The dataset needs a personal download form: http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2022/
Use 5-Active (and 2-Idle). Files under 6-Attacks are skipped, because the study uses normal traffic only."""
import pathlib, re, subprocess, sys
here = pathlib.Path(__file__).resolve().parent; src = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else here / 'data' / 'packets'
out.mkdir(parents=True, exist_ok=True); files = [f for f in sorted(src.rglob('*')) if f.suffix.lower() in ('.pcap', '.pcapng') and 'attack' not in str(f.relative_to(src)).lower()]
if not files: sys.exit(f'no .pcap or .pcapng files under {src}')
bad = 0
for f in files:
    name = re.sub(r'[^A-Za-z0-9]+', '-', str(f.relative_to(src).with_suffix(''))); idle = 'idle' in name.lower()
    o = out / f"CIC_{name}{'-idle' if idle and not name.endswith('-idle') else ''}.parquet"      # cross_network.py knows idle nights by this ending
    if o.exists(): print('already done', o.name); continue
    bad += subprocess.run([sys.executable, '-I', str(here / 'extract_packets.py'), str(f), 'CIC', 'auto', str(o)]).returncode != 0
sys.exit(f'{bad} of {len(files)} captures failed' if bad else 0)
