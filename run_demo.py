"""一键运行入口（无需手动改 argument.py）。

用法:
    python run_demo.py                      # 2 个 epoch 的冒烟训练, 用于验证环境
    python run_demo.py --epoch 100          # 覆盖任意参数, 追加的参数优先级更高
    python run_demo.py --network MyNetBeamforming --epoch 100

说明: 默认使用仓库自带的小数据集 data/8data_3_4_8.mat (N_t=8, R=8, K=3, L=4),
      以便在任意机器上快速验证代码可运行; 论文级训练请换成自己的数据文件。
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)                      # 保证 data/ net/ 等相对路径有效
sys.path.insert(0, ROOT)

import warnings

import matplotlib

matplotlib.use("Agg")               # 无界面环境也能保存曲线, 避免 plt.show() 阻塞
warnings.filterwarnings("ignore", message=".*FigureCanvasAgg is non-interactive.*")

# 冒烟训练默认参数(均可被命令行覆盖)
DEMO_ARGS = [
    "--func", "train",
    "--network", "MyNetBeamforming",
    "--dataset", "TrainDataset",
    "--loss_function", "SEE_Beamforming",
    "--data_path", os.path.join("data", "8_120_demo.mat"),
    "--epoch", "2",
    "--batch_size", "64",
    "--lr", "1e-4",
]


def main() -> int:
    try:
        import torch
        import torch_geometric  # noqa: F401
    except ImportError as e:
        print("[错误] 缺少依赖: %s" % e)
        print("       请先运行 install_deps.bat, 或手动执行:")
        print("       pip install torch==2.1.0 torch-geometric==2.4.0 numpy==1.26.4 "
              "scipy==1.11.4 matplotlib==3.8.2 tqdm sympy")
        return 1

    from argument import parser
    from util.starter import Starter

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    argv = DEMO_ARGS + ["--device", device] + sys.argv[1:]

    args = parser.parse_args(argv)

    if not os.path.exists(args.data_path):
        print("[错误] 数据文件不存在: %s" % args.data_path)
        print("       可用数据见 data/README_data.md")
        return 1

    print("=" * 68)
    print(" network      : %s" % args.network)
    print(" dataset      : %s (%s)" % (args.dataset, args.data_path))
    print(" loss         : %s" % args.loss_function)
    print(" device       : %s" % args.device)
    print(" epoch / batch: %s / %s" % (args.epoch, args.batch_size))
    print("=" * 68)

    Starter(args).start()
    print("\n[完成] 训练结果与曲线位于 output/%s/train/<时间戳>/" % args.network)
    return 0


if __name__ == "__main__":
    sys.exit(main())
