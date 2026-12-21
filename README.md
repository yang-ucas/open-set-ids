# Open-set intrusion detection experiments

Code for leave-one-class-out open-set experiments on flow datasets. For each
withheld attack class a model is trained on the remaining classes and the
withheld class is scored at test time.

## Layout

```
pilot/
  common.py        model, losses, training and scoring
  prep_cic.py      build the CIC-IDS2017 subset from raw CSVs
  b1_family.py     CIC-IDS2017 loader
  b1_diag.py       main leave-one-class-out sweep
  iotid20_diag.py  IoTID20 sweep
  edge_diag.py     Edge-IIoTset sweep
  label_free.py    batch-level estimate on mixed traffic
results/           JSON outputs
```

## Requirements

Python 3.9+, PyTorch 2.x (GPU recommended).

```
pip install numpy pandas scikit-learn scipy
```

## Data

Place the datasets under `data/`:

```
data/cicids/*.csv     CIC-IDS2017 raw CSV files
data/iotid20.csv      IoTID20
data/edge_ml.csv      Edge-IIoTset (ML CSV)
```

Then build the CIC-IDS2017 subset:

```
python pilot/prep_cic.py     # writes data/cic_sub.csv.gz
```

## Usage

```
cd pilot
python b1_diag.py --seeds 3 --out b1_diag.json --holdouts "Web-BruteForce,Web-XSS,Bot,PortScan"
python iotid20_diag.py --seeds 3
python edge_diag.py --seeds 1 --out edge_diag.json --holdouts "XSS,DDoS_ICMP,MITM"
python label_free.py --seeds 2
```

Outputs are written to `../results/`. Default epochs and model settings are set
in each script.
