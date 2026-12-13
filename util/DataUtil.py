from abstract.BaseDataset import BaseDataset
from util.annotation import dataset
import torch
from torch import nn
from torch.utils import data
import scipy.io as scio
import numpy as np
import os
import time
from torch.utils.data import random_split
from abstract.BaseClass import BaseClass
from torch.utils import data

class TrainDataUtil(BaseClass):
    def __init__(self, args, dataset):
        BaseClass.__init__(self, args)
        self.dataset = dataset

    def get_data_loader(self):
        train_num = int(self.args.train_ratio * len(self.dataset))
        val_num = int(self.args.val_ratio * len(self.dataset))
        test_num = len(self.dataset) - train_num - val_num

        train_dataset, val_dataset, test_dataset = random_split(
            dataset=self.dataset,
            lengths=[train_num, val_num, test_num],
        )

        train_dataLoader = data.DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True, drop_last=True)
        val_dataLoader = data.DataLoader(val_dataset, batch_size=self.args.batch_size, shuffle=False, drop_last=True)
        test_dataLoader = data.DataLoader(test_dataset, batch_size=self.args.batch_size, shuffle=False, drop_last=True)
        return {
            'train': train_dataLoader,
            'val': val_dataLoader,
            'test': test_dataLoader,
        }



class TestDataUtil(BaseClass):
    def __init__(self, args, dataset):
        BaseClass.__init__(self, args)
        self.dataset = dataset

    def get_data_loader(self):

        test_dataLoader = data.DataLoader(self.dataset, batch_size=self.args.batch_size, shuffle=False, drop_last=True)

        return {
            'test': test_dataLoader,
        }