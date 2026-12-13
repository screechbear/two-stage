# SEE-GNN 波束赋形代码 · 一键运行说明

> English version: [`README_EN.md`](README_EN.md)

RIS 辅助多用户系统的联合波束赋形（相位矩阵 Φ + 基站波束赋形 w）神经网络求解代码。
训练目标为安全能效（secrecy energy efficiency, SEE），由 `loss_function/SEE.py` 计算。

## 1. 一键运行（推荐）

1. 安装 Python 3.10 / 3.11（勾选 *Add python.exe to PATH*）。
2. 若机器上还没装依赖：双击 **`install_deps.bat`**（首次约需下载 1–2 GB）。
3. 双击 **`run_demo.bat`**。

脚本会自动选择 GPU（无 GPU 时退回 CPU），用 `data/8_120_demo.mat`（从真实数据集 `8_120.mat` 截取的 2000 个样本，
配置与原数据完全一致：N_t=8, R=8, K=3, L=4）跑 **MyNetBeamforming** 的 2 个 epoch 冒烟训练，
并在结束后打印验证集与测试集的 SEE 损失、把收敛曲线写入 `output/`。整轮约 1–2 分钟。

命令行等价写法（`--network` 选模型，名字必须与代码里 `@network("...")` 完全一致、区分大小写）：

```bash
python run_demo.py --network MyNetBeamforming                          # 冒烟：2 epoch，batch 64
python run_demo.py --network MyNetBeamforming --epoch 100              # 正式训练（子集仅用于跑通）
python run_demo.py --network MyNetBeamforming --data_path data/your_dataset.mat --batch_size 256
python run_demo.py --network CO-GNN --epoch 100                        # 想跑对比基线就换这一行
```

`run_demo.py` 里预设的参数都可以被命令行覆盖，也可直接使用仓库原有的入口（需自行传全部参数）：

```bash
python main.py --func train --network MyNetBeamforming --dataset TrainDataset \
    --loss_function SEE_Beamforming --data_path data/8data_3_4_8.mat \
    --epoch 100 --batch_size 64 --device cuda:0
```

## 2. 环境（已在本仓库验证）

| 组件 | 版本 |
|---|---|
| Python | 3.11.5 |
| torch | 2.1.0+cu121（CPU 版亦可） |
| torch-geometric | 2.4.0 |
| numpy / scipy / matplotlib | 1.26.4 / 1.11.4 / 3.8.2 |
| 其它 | tqdm, sympy |

## 3. 目录结构

```
.
├─ run_demo.py / run_demo.bat     一键运行入口
├─ install_deps.bat               依赖安装
├─ requirements.txt
├─ main.py / argument.py          原有入口与参数（--network 选网络，--data_path 选数据）
├─ net/                           网络定义（按 @network("名字") 注册）
│   ├─ MyNetBeamforming.py        ★ 主方法：两阶段 GNN（语义注意力聚合）
│   ├─ MyNetBeamformingNoRes / OneStage / MyNetHybrid
│   ├─ CO-GNN.py / BHGNN.py       GNN 对比方法
│   ├─ MLPBeamforming.py / MLPHybrid.py   MLP 基线
│   ├─ GAT.py / EGAT.py / Normalize.py / graphUtils.py
├─ loss_function/SEE.py           SEE_Beamforming / SEE_Hybrid 损失
├─ util/                          训练流程、数据划分、绘图（扫描 @注解 自动注册）
├─ abstract/                      BaseNet / BaseLoss / BaseDataset 基类
└─ data/                          数据集定义 + 附带的小样本 .mat
```

可用 `--network` 名称（严格区分大小写，需与 `@network("...")` 一致）：

`MyNetBeamforming`、`MyNetBeamformingNoRes`、`MyNetBeamformingOneStage`、`MyNetHybrid`、
`CO-GNN`、`BHGNN`、`MLPBeamforming`、`MLPHybrid`、`NoNo`

写成 `--network mynetbeamforming`（全小写）会因查不到注册名而报
`TypeError: 'NoneType' object is not callable`。

新增网络/数据集/损失函数：在对应目录下新建 `xxx.py`，用
`@network("名字") / @dataset("名字") / @loss_function("名字")` 装饰子类即可被自动扫描到，
再通过 `--network / --dataset / --loss_function` 选择，无需改动框架代码。

## 4. 数据

默认数据 `data/8_120_demo.mat` 是**从真实训练集 `8_120.mat` 中截取的前 2000 个样本**
（原文件 1,200,000 个样本 / 3.0 GB，已剔除），字段、维度、数值精度（complex128）与原文件一一对应，
配置为 N_t=8, R=8, K=3, L=4，共 5.4 MB。它只用于**验证代码可运行、复现实验流程**，
样本量远小于论文实验，因此跑出的 SEE 数值不能与论文表格直接对标。

另附 `data/8data_3_4_8.mat`（1005 个样本，2.7 MB），维度与默认数据相同，可直接互换：

```bash
python run_demo.py --network MyNetBeamforming --data_path data/8data_3_4_8.mat
```

用自己的数据训练只需覆盖 `--data_path`：

```bash
python run_demo.py --network MyNetBeamforming --data_path data/your_dataset.mat --batch_size 256 --epoch 100
```

`.mat` 需要包含字段：`H_dataset`(N,R,N_t)、`h_b_dataset`(N,N_t,K)、`h_r_dataset`(N,R,K)、
`f_b_dataset`(N,N_t,L)、`f_r_dataset`(N,R,L)，复数。

> 注意：`util/DataUtil.py` 用的是 `drop_last=True`，验证/测试集样本数必须 ≥ `batch_size`，
> 否则 batch 数为 0 会触发 `ZeroDivisionError`。2000 个样本按 8:1:1 划分后验证/测试各 200 条，
> 所以冒烟训练默认 `--batch_size 64`（改用 256 需先换更大数据集）。

## 5. 输出

每次训练新建 `output/<network>/<func>/<年_月_日_时_分_秒>/`，内含

- `net.pth`：最后一轮权重
- `<test_loss>.pth` / `<test_loss>_net.pth`：验证最优权重与训练记录（含 loss 曲线数据）
- `image.png`：train/val 损失曲线

本包**不含任何已训练结果**（`output/` 与大体积 `.mat` 均已剔除）。

## 6. 常见问题

- **`ModuleNotFoundError: torch_geometric`**：先运行 `install_deps.bat`，或确认当前 `python` 是装了依赖的那个环境。
- **显存不足**：减小 `--batch_size`（网络在 `__init__` 时按 batch 预构建图结构，batch 越小越省）。
- **没有显卡**：`run_demo.py` 会自动用 CPU；也可装 CPU 版 torch。
- **曲线不弹窗**：属正常，`run_demo.py` 用 Agg 后端直接保存 `image.png`。
