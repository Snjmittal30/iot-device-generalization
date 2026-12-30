#!/bin/bash
# Download the 16 capture days (about 9 GB) and extract packet headers. Needs curl, tar and python3 with dpkt.
# usage: bash download.sh CAPTURE_DIR
set -euo pipefail
RAW=${1:?give a folder for the raw captures}; HERE=$(cd "$(dirname "$0")" && pwd); OUT="$HERE/data/packets"; mkdir -p "$OUT"
unsw="16-09-23 16-09-26 16-09-29 16-10-01 16-10-03 16-10-05 16-10-08 16-10-11"
deakin="2023-08-02=52073096 2023-08-10=52073093 2023-08-19=52073108 2023-08-27=52073114 2023-09-03=52080587 2024-04-13=52080632 2024-05-11=52084907 2024-05-26=52084910"
for d in $unsw; do
  t="$RAW/unsw/$d"; mkdir -p "$t"
  [ -s "$t/a.tgz" ] || curl -fsSL --retry 3 -o "$t/a.tgz" "https://iotanalytics.unsw.edu.au/iottestbed/pcap/$d.tar.gz"
  tar xzf "$t/a.tgz" -C "$t" --no-same-owner
  p=$(find "$t" -type f -name '*.pcap*' -print -quit); python3 -I "$HERE/extract_packets.py" "$p" UNSW "$d" "$OUT/UNSW_$d.parquet"
done
for x in $deakin; do
  d=${x%=*}; t="$RAW/deakin/$d"; mkdir -p "$t"
  [ -s "$t/a.pcap" ] || curl -fsSL --retry 3 -o "$t/a.pcap" "https://ndownloader.figshare.com/files/${x#*=}"
  python3 -I "$HERE/extract_packets.py" "$t/a.pcap" Deakin "$d" "$OUT/Deakin_$d.parquet"
done
