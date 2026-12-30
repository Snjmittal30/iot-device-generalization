#!/bin/bash
# Run every three-network experiment once data/packets holds UNSW, Deakin and CIC. usage: bash run_three_networks.sh
set -euo pipefail
cd "$(dirname "$0")"; O=results/three_networks; mkdir -p $O/dg $O/flows_unsw_cic $O/flows_deakin_cic; T=$(mktemp -d)
ls data/packets/CIC_*.parquet > /dev/null
python3 -I cross_network.py data/packets $O | tee $O/cross_600s.txt
python3 -I cross_network.py data/packets $O 3600 > $O/cross_3600s.txt
python3 -I cross_network.py data/packets $O 600 wan > $O/cross_600s_wan.txt
python3 -I cross_network.py data/packets $O 600 daytime > $O/cross_600s_daytime.txt
python3 -I flows.py data/packets $T/flows.parquet
python3 -I flow_shift.py $T/flows.parquet $O/flows_unsw_cic UNSW CIC > $O/flows_unsw_cic/flow_output.txt
python3 -I flow_shift.py $T/flows.parquet $O/flows_deakin_cic Deakin CIC > $O/flows_deakin_cic/flow_output.txt
python3 -I dg_data.py data/packets $T/dg.npz
for m in rf erm randomize mixup mixstyle groupdro vrex; do python3 -I dg_methods.py $T/dg.npz $O/dg $m; done
python3 -I dg_compare.py $O/dg | tee $O/dg/dg_output.txt
