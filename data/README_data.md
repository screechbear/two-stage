# data 目录说明

> English version: [`README_data_EN.md`](README_data_EN.md)

## 随包提供

| 文件 | 样本数 | N_t | R | K | L | 大小 | 说明 |
|---|---|---|---|---|---|---|---|
| `8_120_demo.mat`（默认） | 2000 | 8 | 8 | 3 | 4 | 5.4 MB | **从 `8_120.mat` 截取的前 2000 个样本**，用于模拟真实实验 |
| `8data_3_4_8.mat` | 1005 | 8 | 8 | 3 | 4 | 2.7 MB | 早期小样本，可与 `8_120_demo.mat` 互相替代（维度相同） |

两者维度完全一致（N_t=8, R=8, K=3, L=4），切换只需改 `--data_path`，无需改 `--K/--L/--R/--N_t`。

`8_120_demo.mat` 的生成方式：原文件 `8_120.mat` 共 1,200,000 个样本（3.0 GB，MATLAB v5 压缩格式），
按 Fortran 存储顺序取**前 2000 个样本**的 `H_dataset / h_b_dataset / h_r_dataset / f_b_dataset / f_r_dataset`
原样导出（complex128，未做任何缩放或重排），字段与维度与原文件完全一致。
截取后已用独立解压路径逐元素核对（与原始字节一致，误差 0）。

> 若你自己补充其它 `8data_K_L_R.mat`（命名规则：N_t 固定 8，中间是用户数 K、窃听者数 L，末尾是接收天线数 R），
> 必须同步传对应参数，例如 `--R 7` / `--K 4` / `--L 5`，否则会在 reshape 处报错。


每个 `.mat` 需含复数场量：

- `H_dataset`：基站→RIS 信道，`(N, R, N_t)`
- `h_b_dataset` / `h_r_dataset`：基站→用户 / RIS→用户（K 个用户），`(N, N_t, K)` / `(N, R, K)`
- `f_b_dataset` / `f_r_dataset`：同上（L 个窃听者），`(N, N_t, L)` / `(N, R, L)`

可选：`SEE_dataset`、`time_dataset`（仅用于画对比曲线，训练不读取）。

## 未随包提供（体积过大）

为控制上传体积，以下数据已剔除，请把本地同名文件放回 `data/` 后用
`--data_path` 指定即可，代码无需改动：

- `8_120.mat`（3.0 GB，1,200,000 个样本）：完整训练/测试集 —— 默认用其 2000 样本子集 `8_120_demo.mat`
- `8.mat`（2.1 GB）、`4_80.mat`（1.4 GB）：其它规模的数据集
- `K2.mat … K8.mat`、`L2.mat … L8.mat`、`M4.mat … M16.mat`（合计约 320 MB）：K/L/R 扫参实验数据
- `1.mat`：早期小样例

注意：默认参数 `argument.py: --data_path` 仍指向完整的 `data/8_120.mat`，
所以直接用 `python main.py` 而不传 `--data_path` 会报文件不存在；用 `run_demo.py` 则已指向 `8_120_demo.mat`。
