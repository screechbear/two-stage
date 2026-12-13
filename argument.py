import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--net_dir', type=str, default='net/')
parser.add_argument('--data_dir', type=str, default='data/')
parser.add_argument('--loss_function_dir', type=str, default='loss_function/')

parser.add_argument('--save_path', type=str, default='output/')

parser.add_argument('--lr', type=float, default='1e-4')
parser.add_argument('--optimizer', type=str, default="Adam")
parser.add_argument('--epoch', type=int, default=100)

parser.add_argument('--train_ratio', type=float, default='0.8')
parser.add_argument('--val_ratio', type=float, default='0.1')
parser.add_argument('--batch_size', type=int, default=256)

parser.add_argument('--device', type=str, default='cuda:0')

parser.add_argument('--early_stop', type=bool, default=True)
parser.add_argument('--early_stop_epoch', type=int, default=10)

parser.add_argument('--network', type=str, default='CO-GNN')
parser.add_argument('--dataset', type=str, default='TrainDataset')
parser.add_argument('--loss_function', type=str, default='SEE_Beamforming')
parser.add_argument('--func', type=str, default='train')

parser.add_argument('--use_exist_net', type=bool, default=False)
parser.add_argument('--exist_net_path', type=str, default='output/MyNetHybrid/train/2026_2_24_13_28_42/net.pth')

# 以上为必备
# 以下为自定义
parser.add_argument('--data_path', type=str, default='data/8_120.mat')
parser.add_argument('--gama', type=float, default="0.1")
parser.add_argument('--N_t', type=int, default='8')
parser.add_argument('--R', type=int, default='8')
parser.add_argument('--K', type=int, default='3')
parser.add_argument('--L', type=int, default='4')
parser.add_argument('--dropout', type=float, default='0.0')
parser.add_argument('--zero_K', type=int, default='0')
parser.add_argument('--zero_L', type=int, default='0')
parser.add_argument('--p_max', type=float, default='30')    # the power budget for each user
parser.add_argument('--p_c', type=float, default=0.5)     # the constant power consumption
parser.add_argument('--noise', type=float, default='-80')
parser.add_argument('--base', type=float, default='1e5')

#
# import argparse
#
# parser = argparse.ArgumentParser()
#
# parser.add_argument('--net_dir', type=str, default='net/')
# parser.add_argument('--data_dir', type=str, default='data/')
# parser.add_argument('--loss_function_dir', type=str, default='loss_function/')
#
# parser.add_argument('--save_path', type=str, default='output/')
#
# parser.add_argument('--lr', type=float, default='1e-4')
# parser.add_argument('--optimizer', type=str, default="Adam")
# parser.add_argument('--epoch', type=int, default=100)
#
# parser.add_argument('--train_ratio', type=float, default='0.8')
# parser.add_argument('--val_ratio', type=float, default='0.1')
# parser.add_argument('--batch_size', type=int, default=100)
#
# parser.add_argument('--device', type=str, default='cuda:0')
#
# parser.add_argument('--early_stop', type=bool, default=True)
# parser.add_argument('--early_stop_epoch', type=int, default=6)
#
# parser.add_argument('--network', type=str, default='MyNetHybrid2')
# parser.add_argument('--dataset', type=str, default='TrainDataset2')
# parser.add_argument('--loss_function', type=str, default='SEE_Hybrid')
# parser.add_argument('--func', type=str, default='test')
#
# parser.add_argument('--use_exist_net', type=bool, default=False)
# parser.add_argument('--exist_net_path', type=str, default='output/MyNetHybrid2/train/end/net.pth')
#
# # 以上为必备
# # 以下为自定义
# parser.add_argument('--data_path', type=str, default='data/K3.mat')
# parser.add_argument('--gama', type=float, default="0.1")
# parser.add_argument('--N_t', type=int, default='8')
# parser.add_argument('--R', type=int, default='8')
# parser.add_argument('--K', type=int, default='3')
# parser.add_argument('--L', type=int, default='4')
# parser.add_argument('--dropout', type=float, default='0.0')
# parser.add_argument('--zero_K', type=int, default='0')
# parser.add_argument('--zero_L', type=int, default='0')
# parser.add_argument('--p_max', type=float, default='1')    # the power budget for each user
# parser.add_argument('--p_c', type=float, default=0.5)     # the constant power consumption
# parser.add_argument('--noise', type=float, default='-80')
# parser.add_argument('--base', type=float, default='1e5')
# parser.add_argument('--use_data_num', type=int, default='1000')