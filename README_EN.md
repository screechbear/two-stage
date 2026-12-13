# SEE-GNN Beamforming — Quick-Start Guide

Neural-network solver for joint beamforming (RIS phase-shift matrix Φ and base-station
beamforming vector w) in an RIS-assisted multi-user system. The training objective is the
secrecy energy efficiency (SEE), computed in `loss_function/SEE.py`.

> 中文版说明见 [`README_一键运行.md`](README_一键运行.md)。

## 1. One-click run (recommended)

1. Install Python 3.10 / 3.11 and check *Add python.exe to PATH* during setup.
2. If the dependencies are not installed yet, double-click **`install_deps.bat`**
   (first run downloads roughly 1–2 GB).
3. Double-click **`run_demo.bat`**.

The script selects a GPU automatically (falling back to CPU) and runs a 2-epoch smoke test of
**MyNetBeamforming** on `data/8_120_demo.mat` — 2000 samples extracted from the real dataset
`8_120.mat`, with exactly the same configuration (N_t=8, R=8, K=3, L=4). It prints the
validation and test SEE losses and writes the convergence curve into `output/`.
A full run takes about 1–2 minutes.

Equivalent command line (`--network` selects the model; the name must match
`@network("...")` in the source exactly and is case-sensitive):

```bash
python run_demo.py --network MyNetBeamforming                          # smoke test: 2 epochs, batch 64
python run_demo.py --network MyNetBeamforming --epoch 100              # full training (the subset is only for smoke tests)
python run_demo.py --network MyNetBeamforming --data_path data/your_dataset.mat --batch_size 256
python run_demo.py --network CO-GNN --epoch 100                        # switch this line to run a baseline
```

Every parameter preset in `run_demo.py` can be overridden on the command line. The original
entry point is also usable (all parameters must then be passed explicitly):

```bash
python main.py --func train --network MyNetBeamforming --dataset TrainDataset \
    --loss_function SEE_Beamforming --data_path data/8data_3_4_8.mat \
    --epoch 100 --batch_size 64 --device cuda:0
```

## 2. Environment (verified with this repository)

| Component | Version |
|---|---|
| Python | 3.11.5 |
| torch | 2.1.0+cu121 (CPU build also works) |
| torch-geometric | 2.4.0 |
| numpy / scipy / matplotlib | 1.26.4 / 1.11.4 / 3.8.2 |
| Others | tqdm, sympy |

## 3. Directory layout

```
.
├─ run_demo.py / run_demo.bat     one-click entry point
├─ install_deps.bat               dependency installation
├─ requirements.txt
├─ main.py / argument.py          original entry point and arguments (--network, --data_path)
├─ net/                           network definitions (registered via @network("name"))
│   ├─ MyNetBeamforming.py        ★ proposed method: two-stage GNN (semantic-attention aggregation)
│   ├─ MyNetBeamformingNoRes / OneStage / MyNetHybrid
│   ├─ CO-GNN.py / BHGNN.py       GNN baselines
│   ├─ MLPBeamforming.py / MLPHybrid.py   MLP baselines
│   ├─ GAT.py / EGAT.py / Normalize.py / graphUtils.py
├─ loss_function/SEE.py           SEE_Beamforming / SEE_Hybrid losses
├─ util/                          training loop, data splitting, plotting (auto-registered via decorators)
├─ abstract/                      BaseNet / BaseLoss / BaseDataset base classes
└─ data/                          dataset definitions + bundled small .mat files
```

Available `--network` names (case-sensitive; must match `@network("...")`):

`MyNetBeamforming`, `MyNetBeamformingNoRes`, `MyNetBeamformingOneStage`, `MyNetHybrid`,
`CO-GNN`, `BHGNN`, `MLPBeamforming`, `MLPHybrid`, `NoNo`

Writing `--network mynetbeamforming` (all lowercase) fails with
`TypeError: 'NoneType' object is not callable` because no registered name matches.

Adding a new network / dataset / loss: create `xxx.py` in the corresponding directory and
decorate the subclass with `@network("name") / @dataset("name") / @loss_function("name")`.
It is then picked up by the automatic scanner and can be selected via
`--network / --dataset / --loss_function` without touching framework code.

## 4. Data

The default dataset `data/8_120_demo.mat` is **the first 2000 samples extracted from the real
training set `8_120.mat`** (the original file contains 1,200,000 samples / 3.0 GB and is not
bundled). Fields, dimensions and numeric precision (complex128) match the original file
exactly; the configuration is N_t=8, R=8, K=3, L=4, total size 5.4 MB. It is intended only to
**verify that the code runs and to reproduce the experimental pipeline**. The sample count is
far smaller than in the paper's experiments, so the resulting SEE values are not comparable
with the paper's tables.

`data/8data_3_4_8.mat` (1005 samples, 2.7 MB) is bundled as well; it has the same dimensions
and can be swapped in directly:

```bash
python run_demo.py --network MyNetBeamforming --data_path data/8data_3_4_8.mat
```

To train on your own data, simply override `--data_path`:

```bash
python run_demo.py --network MyNetBeamforming --data_path data/your_dataset.mat --batch_size 256 --epoch 100
```

The `.mat` file must contain the following complex-valued fields: `H_dataset` (N,R,N_t),
`h_b_dataset` (N,N_t,K), `h_r_dataset` (N,R,K), `f_b_dataset` (N,N_t,L), `f_r_dataset` (N,R,L).

> Note: `util/DataUtil.py` uses `drop_last=True`, so the validation/test split must contain at
> least `batch_size` samples; otherwise the number of batches is 0 and a `ZeroDivisionError`
> is raised. With 2000 samples split 8:1:1, validation and test hold 200 samples each, which is
> why the smoke test defaults to `--batch_size 64` (using 256 requires a larger dataset).

## 5. Output

Each run creates `output/<network>/<func>/<YYYY_MM_DD_HH_MM_SS>/` containing

- `net.pth`: final-epoch weights
- `<test_loss>.pth` / `<test_loss>_net.pth`: best-validation weights and the training record
  (including loss-curve data)
- `image.png`: train/val loss curves

This package **contains no pre-trained results** (`output/` and the large `.mat` files have
been removed).

## 6. Troubleshooting

- **`ModuleNotFoundError: torch_geometric`**: run `install_deps.bat` first, or make sure the
  active `python` is the environment where the dependencies were installed.
- **Out of GPU memory**: reduce `--batch_size` (the network builds its graph structure for the
  whole batch in `__init__`, so a smaller batch uses less memory).
- **No GPU available**: `run_demo.py` falls back to CPU automatically; a CPU-only torch build
  also works.
- **No plot window appears**: this is expected — `run_demo.py` uses the Agg backend and saves
  `image.png` directly.
