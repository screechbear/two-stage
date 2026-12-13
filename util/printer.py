import torch
from torch import nn
from matplotlib import pyplot as plt
import numpy as np
import os
import time
from abstract.BaseClass import BaseClass
class DLPrinter(BaseClass):
    def __init__(self, args):
        BaseClass.__init__(self, args)
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    def print(self, path, result, net):
        self.plot_process(path, result)
        self.save_pth(path, result, net)
        return

    def print_test(self, path, result):
        print('test result:')
        print(f'test loss: {result:.4f}')
        torch.save({}, path + f'{result}')
        return

    def plot_process(self, path, result):
        train_process = np.array(result["train_loss_list"])
        val_process = np.array(result["val_loss_list"])
        plt.plot(train_process, label='train', linewidth=1.5)
        plt.plot(val_process, label='val', linewidth=1.5)
        plt.ylabel('loss')
        plt.legend()
        plt.savefig(path + 'image')
        plt.show()

    def save_pth(self, path, result, net):
        dic = {
            'args': self.args,
            'net': net.state_dict(),
            'train_loss_list': result["train_loss_list"],
            'val_loss_list': result["val_loss_list"],
            'test_loss': result["test_loss"],
            'epoch_time': result["epoch_time"],
        }

        torch.save(dic, path + f'{result["test_loss"]:.4f}.pth')
        torch.save(net.state_dict(), path + f'{result["test_loss"]:.4f}_net.pth')
        return

