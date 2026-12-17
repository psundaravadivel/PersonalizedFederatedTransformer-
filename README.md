# FedGridFormer-RL: experiment code and results

Data: UCI ElectricityLoadDiagrams2011-2014 (`LD2011_2014.txt`), https://doi.org/10.24432/C58C86

## Reproduce

    pip install torch numpy pandas scipy matplotlib xgboost opacus
    python code/fedgridformer.py --data LD2011_2014.txt --out results     # all configurations and seeds (GPU)
    python code/analyze.py results tables                                  # all result tables
    python code/extra_stats.py results tables                              # paired comparisons
    python code/accounting.py tables/privacy_accounting.csv               # privacy budgets
    python code/figures.py results tables figs LD2011_2014.txt             # figures

`--smoke` runs a short functional check. Configurations are defined in `code/fedgridformer.py`.

## Contents

- `results/clients.csv`: the 317 clients and their training statistics
- `results/run_info.json`: split boundaries, settings and evaluation window start indices
- `results/eval_<configuration>_s<seed>.npz`: per-client, per-horizon sufficient statistics of every run
- `results/history_<configuration>_s<seed>.csv`: per-round training history
- `tables/`: the values reported in the paper
