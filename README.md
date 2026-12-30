# IoT device generalization across networks

Code and result tables for the study "Same Device, Different Network: When and Why Learned IoT Traffic Models Fail to Generalize Across Datasets".

The study asks whether models of benign IoT traffic carry over to later days, to another network and to unseen device models, and which differences in flow statistics accompany the failure.

## Contents
| Folder | Study | Data |
|---|---|---|
| `general_iot` | Real smart-home devices | UNSW IoT traces (2016), Deakin IoT Traffic (2023-24), CIC IoT 2022 (2021) |
| `medical_iot` | Simulated medical sensors | ICU dataset, CICIoMT2024 |

No traffic data are included: neither captures, packet tables nor per-window feature tables. The scripts rebuild them from the original sources.

## Setup
Tested with Python 3.13.
```
pip install -r requirements.txt
```

## Real devices, two networks (UNSW and Deakin)
```
cd general_iot
bash download.sh /path/to/captures        # 16 capture days, about 9 GB; writes data/packets/*.parquet
mkdir -p out/internet_only out/flows out/dg out/figures

# recognition, feature stability and false alarms
python -I device_study.py data/packets out 600
python -I device_study.py data/packets out 3600
python -I device_study.py data/packets out/internet_only 600 wan

# flow statistics and repair test
python -I flows.py data/packets flows.parquet
python -I flow_shift.py flows.parquet out/flows > out/flows/flow_output.txt

# domain generalization
python -I dg_data.py data/packets data/dg_windows.npz UNSW,Deakin
for m in rf erm randomize mixup mixstyle groupdro vrex; do python -I dg_methods.py data/dg_windows.npz out/dg $m; done
python -I dg_compare.py out/dg
```

## Real devices, three networks (with CIC IoT 2022)
CIC IoT 2022 needs a personal download form (see Data sources). We used the seven captures of the "active" folder (2, 3, 9, 12, 16, 22 and 26 November 2021) and ten nights of the "idle" folder (file dates 2, 3, 8, 12, 16, 22 and 26 November and 7, 15 and 23 December 2021). The nights were chosen before looking at results. Extracted idle files must end in `-idle.parquet`; `extract_cic.py` adds this when the path contains "idle". Run the two-network download first, then:
```
cd general_iot
python -I extract_cic.py FOLDER_WITH_CAPTURES     # adds data/packets/CIC_*.parquet
bash run_three_networks.sh                        # overwrites results/three_networks/, about 45 minutes
python -I dg_levels.py results/dg results/three_networks/dg
mkdir -p figures && python make_figures.py results figures
```
`trim_pcap.py` and `trim_tar.py` make small header-only copies of captures that are too large to move, the latter directly from a `.tar.gz` archive.

`results/` holds the tables reported in the paper:

| Paper | File in `general_iot/results` |
|---|---|
| Recognition across time and networks | `type_f1_*.csv`, `internet_only/type_f1_600s.csv` |
| Recall per device type | `type_recall_*.csv`, `internet_only/type_recall_600s.csv` |
| False alarms | `false_alarms_600s.csv` |
| Shift of flow statistics, services, repair test | `flows/` |
| Domain generalization | `dg/dg_summary.csv`, `dg/dg_by_device.csv` |
| Three networks: recognition, recall, false alarms, second units | `three_networks/three_*.csv` |
| CIC active days against idle nights | `three_networks/three_active_idle_*.csv` |
| Three networks: flow statistics | `three_networks/flows_unsw_cic/`, `three_networks/flows_deakin_cic/` |
| Three networks: domain generalization | `three_networks/dg/`, with `dg_levels.txt` for intervals and identical test cases |

`dg_summary.csv` is rounded to three decimals.

## Medical sensors
Get `patientMonitoring.csv` of the ICU dataset (Hussain et al., Sensors 2021) and the benign MQTT capture `Benign_train.pcap` of CICIoMT2024 (Dadkhah et al., Internet of Things 2024). We used redistributed copies: Kaggle `faisalmalik/iot-healthcare-security-dataset` and Hugging Face `somnath0100/CICIoMT2024Small`.
```
cd medical_iot
mkdir -p out
python -I cic_extract.py Benign_train.pcap cic.parquet
python -I cross_dataset.py ICU_DIR cic.parquet out 60
python -I cross_dataset.py ICU_DIR cic.parquet out 300
```

## Data sources
- UNSW IoT traces: https://iotanalytics.unsw.edu.au/iottraces.html (Sivanathan et al., IEEE Trans. Mob. Comput. 18(8), 2019)
- Deakin IoT Traffic: https://doi.org/10.26187/deakin.28013234.v2 (Pasquini et al., IEEE Data Descriptions, 2025; CC BY 4.0)
- CIC IoT 2022: http://cicresearch.ca/IOTDataset/CIC_IOT_Dataset2022/ (Dadkhah et al., PST 2022, https://doi.org/10.1109/PST55820.2022.9851966)

Please cite the original datasets when you use them, and follow their terms.

## Limits
UNSW is the only old network, recorded about five and seven years before the others, so its age cannot be separated from other properties of that network. Only four device types occur in all three networks. The shared Tuya platform of several plugs is inferred from MAC vendors and the companion app. Most types have one device per network. Only benign traffic was analysed.

## Licence
The code is released under the MIT licence, see `LICENSE`. The licence does not cover the original datasets.
