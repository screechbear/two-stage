from util.annotation import dataset
import torch
from torch import nn
from torch.utils import data
import scipy.io as scio
import numpy as np
import os
import time

from torch.utils.data import random_split
from abstract.BaseDataset import BaseDataset
class MyDataset(data.Dataset):
    def __init__(self, H, s_u, r_u):
        self.H = H
        self.s_u = s_u
        self.r_u = r_u
        self.target = torch.ones(self.s_u.shape[0], 1)

    def __getitem__(self, index):
        return {
            "H": self.H[index],
            "s_u": self.s_u[index],
            "r_u": self.r_u[index],
            "target": self.target[index]
        }

    def __len__(self):
        return self.s_u.shape[0]

@dataset("TestDatasetExample")
class TestDatasetExample(BaseDataset):
    def __init__(self, args):
        super().__init__(args)

    def get_data(self):
        mat = scio.loadmat(self.args.data_path)
        h_b_real = torch.tensor(mat['h_b_dataset'].real, dtype=torch.float32)
        h_b_imag = torch.tensor(mat['h_b_dataset'].imag, dtype=torch.float32)
        f_b_real = torch.tensor(mat['f_b_dataset'].real, dtype=torch.float32)
        f_b_imag = torch.tensor(mat['f_b_dataset'].imag, dtype=torch.float32)
        h_r_real = torch.tensor(mat['h_r_dataset'].real, dtype=torch.float32)
        h_r_imag = torch.tensor(mat['h_r_dataset'].imag, dtype=torch.float32)
        f_r_real = torch.tensor(mat['f_r_dataset'].real, dtype=torch.float32)
        f_r_imag = torch.tensor(mat['f_r_dataset'].imag, dtype=torch.float32)
        H_real = torch.tensor(mat['H_dataset'].real, dtype=torch.float32)
        H_imag = torch.tensor(mat['H_dataset'].imag, dtype=torch.float32)
        h_b = torch.complex(h_b_real, h_b_imag)
        h_r = torch.complex(h_r_real, h_r_imag)
        f_b = torch.complex(f_b_real, f_b_imag)
        f_r = torch.complex(f_r_real, f_r_imag)
        H = torch.complex(H_real, H_imag)
        s_u = torch.cat((h_b, f_b), dim=2).transpose(1, 2).reshape((-1, self.args.K + self.args.L, self.args.N_t))
        r_u = torch.cat((h_r, f_r), dim=2).transpose(1, 2).reshape((-1, self.args.K + self.args.L, self.args.R))

        return MyDataset(H, s_u, r_u)



