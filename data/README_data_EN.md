# data directory

> 中文版说明见 [`README_data.md`](README_data.md).

## Bundled with this package

| File | Samples | N_t | R | K | L | Size | Note |
|---|---|---|---|---|---|---|---|
| `8_120_demo.mat` (default) | 2000 | 8 | 8 | 3 | 4 | 5.4 MB | **First 2000 samples extracted from `8_120.mat`**, used to emulate the real experiments |
| `8data_3_4_8.mat` | 1005 | 8 | 8 | 3 | 4 | 2.7 MB | Earlier small dataset; interchangeable with `8_120_demo.mat` (same dimensions) |

Both files share identical dimensions (N_t=8, R=8, K=3, L=4), so switching only requires
changing `--data_path`; no need to touch `--K/--L/--R/--N_t`.

How `8_120_demo.mat` was produced: the original `8_120.mat` holds 1,200,000 samples
(3.0 GB, MATLAB v5 compressed format). The **first 2000 samples** of
`H_dataset / h_b_dataset / h_r_dataset / f_b_dataset / f_r_dataset` were exported verbatim in
Fortran (column-major) storage order — complex128, with no rescaling or reordering — so fields
and dimensions are identical to the original file. After extraction the result was verified
element by element through an independent decompression path (bit-identical to the original
bytes, error 0).

> If you add other `8data_K_L_R.mat` files yourself (naming: N_t is fixed at 8, then the number
> of users K and eavesdroppers L, and finally the number of receive antennas R), you must pass
> the matching arguments, e.g. `--R 7` / `--K 4` / `--L 5`; otherwise training fails at a
> reshape step.

Each `.mat` file must contain complex-valued fields:

- `H_dataset`: BS→RIS channel, `(N, R, N_t)`
- `h_b_dataset` / `h_r_dataset`: BS→user / RIS→user (K users), `(N, N_t, K)` / `(N, R, K)`
- `f_b_dataset` / `f_r_dataset`: same as above but for the L eavesdroppers, `(N, N_t, L)` / `(N, R, L)`

Optional: `SEE_dataset`, `time_dataset` (only used for plotting comparison curves; never read
during training).

## Not bundled (too large)

To keep the upload small, the following datasets were removed. Put the same-named files back
into `data/` and point `--data_path` at them — no code changes are needed:

- `8_120.mat` (3.0 GB, 1,200,000 samples): the full training/test set — the 2000-sample subset
  `8_120_demo.mat` is used by default
- `8.mat` (2.1 GB), `4_80.mat` (1.4 GB): datasets of other scales
- `K2.mat … K8.mat`, `L2.mat … L8.mat`, `M4.mat … M16.mat` (about 320 MB in total): K/L/R sweep data
- `1.mat`: an early toy sample

Note: the default `argument.py: --data_path` still points to the full `data/8_120.mat`, so
running `python main.py` without `--data_path` raises a file-not-found error. `run_demo.py`
already points to `8_120_demo.mat`.
