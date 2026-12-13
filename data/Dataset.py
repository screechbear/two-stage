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
class MyTrainDataset(data.Dataset):
    def __init__(self, H, s_u, r_u):
        self.H = H
        self.s_u = s_u
        self.r_u = r_u

    def __getitem__(self, index):
        return {
            "H": self.H[index],
            "s_u": self.s_u[index],
            "r_u": self.r_u[index],
        }

    def __len__(self):
        return self.s_u.shape[0]

@dataset("TrainDataset")
class TrainDataset(BaseDataset):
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
        s_u = torch.cat((h_b, f_b), dim=2).transpose(1, 2).reshape(
            (-1, self.args.K + self.args.L - self.args.zero_K - self.args.zero_L, self.args.N_t))
        r_u = torch.cat((h_r, f_r), dim=2).transpose(1, 2).reshape(
            (-1, self.args.K + self.args.L - self.args.zero_K - self.args.zero_L, self.args.R))
        n = s_u.shape[0]
        if self.args.zero_K > 0:
            s_u = torch.cat(
                (
                    s_u[:, :self.args.K - self.args.zero_K, :],
                    torch.complex(torch.zeros(n, self.args.zero_K, self.args.N_t),
                                  torch.zeros(n, self.args.zero_K, self.args.N_t)),
                    s_u[:, self.args.K - self.args.zero_K:, :]
                ), dim=1
            )
            r_u = torch.cat(
                (
                    r_u[:, :self.args.K - self.args.zero_K, :],
                    torch.complex(torch.zeros(n, self.args.zero_K, self.args.R),
                                  torch.zeros(n, self.args.zero_K, self.args.R)),
                    r_u[:, self.args.K - self.args.zero_K:, :]
                ), dim=1
            )
        if self.args.zero_L > 0:
            s_u = torch.cat(
                (
                    s_u,
                    torch.complex(torch.zeros(n, self.args.zero_L, self.args.N_t),
                                  torch.zeros(n, self.args.zero_L, self.args.N_t))
                ), dim=1
            )
            r_u = torch.cat(
                (
                    r_u,
                    torch.complex(torch.zeros(n, self.args.zero_L, self.args.R),
                                  torch.zeros(n, self.args.zero_L, self.args.R))
                ), dim=1
            )
        return MyTrainDataset(H, s_u, r_u)


@dataset("TrainDataset2")
class TrainDataset2(BaseDataset):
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
        s_u = torch.cat((h_b, f_b), dim=2).transpose(1, 2).reshape(
            (-1, self.args.K + self.args.L - self.args.zero_K - self.args.zero_L, self.args.N_t))
        r_u = torch.cat((h_r, f_r), dim=2).transpose(1, 2).reshape(
            (-1, self.args.K + self.args.L - self.args.zero_K - self.args.zero_L, self.args.R))
        n = s_u.shape[0]
        if self.args.zero_K > 0:
            s_u = torch.cat(
                (
                    s_u[:, :self.args.K - self.args.zero_K, :],
                    torch.complex(torch.zeros(n, self.args.zero_K, self.args.N_t),
                                  torch.zeros(n, self.args.zero_K, self.args.N_t)),
                    s_u[:, self.args.K - self.args.zero_K:, :]
                ), dim=1
            )
            r_u = torch.cat(
                (
                    r_u[:, :self.args.K - self.args.zero_K, :],
                    torch.complex(torch.zeros(n, self.args.zero_K, self.args.R),
                                  torch.zeros(n, self.args.zero_K, self.args.R)),
                    r_u[:, self.args.K - self.args.zero_K:, :]
                ), dim=1
            )
        if self.args.zero_L > 0:
            s_u = torch.cat(
                (
                    s_u,
                    torch.complex(torch.zeros(n, self.args.zero_L, self.args.N_t),
                                  torch.zeros(n, self.args.zero_L, self.args.N_t))
                ), dim=1
            )
            r_u = torch.cat(
                (
                    r_u,
                    torch.complex(torch.zeros(n, self.args.zero_L, self.args.R),
                                  torch.zeros(n, self.args.zero_L, self.args.R))
                ), dim=1
            )
        return MyTrainDataset(H, torch.complex(torch.zeros(s_u.shape), torch.zeros(s_u.shape)), r_u)



class MyTestDataset(data.Dataset):
    def __init__(self, H, s_u, r_u, target, n):
        self.H = H[:n]
        self.s_u = s_u[:n]
        self.r_u = r_u[:n]
        self.target = target[:n]

    def __getitem__(self, index):
        return {
            "H": self.H[index],
            "s_u": self.s_u[index],
            "r_u": self.r_u[index],
            "target": self.target[index],
        }

    def __len__(self):
        return self.s_u.shape[0]

@dataset("TestDataset")
class TestDataset(BaseDataset):
    def __init__(self, args):
        super().__init__(args)
        self.args = args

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
        s_u = torch.cat((h_b, f_b), dim=2).transpose(1, 2).reshape(
            (-1, self.args.K + self.args.L - self.args.zero_K - self.args.zero_L, self.args.N_t)) * torch.sqrt(
            torch.tensor(0.00000000001)) / torch.sqrt(torch.tensor(0.00001))
        r_u = torch.cat((h_r, f_r), dim=2).transpose(1, 2).reshape(
            (-1, self.args.K + self.args.L - self.args.zero_K - self.args.zero_L, self.args.R)) * torch.sqrt(
            torch.tensor(0.00000000001)) / torch.sqrt(torch.tensor(0.00001))
        n = s_u.shape[0]
        if self.args.zero_K > 0:
            s_u = torch.cat(
                (
                    s_u[:, :self.args.K - self.args.zero_K, :],
                    torch.complex(torch.zeros(n, self.args.zero_K, self.args.N_t),
                                  torch.zeros(n, self.args.zero_K, self.args.N_t)),
                    s_u[:, self.args.K - self.args.zero_K:, :]
                ), dim=1
            )
            r_u = torch.cat(
                (
                    r_u[:, :self.args.K - self.args.zero_K, :],
                    torch.complex(torch.zeros(n, self.args.zero_K, self.args.R),
                                  torch.zeros(n, self.args.zero_K, self.args.R)),
                    r_u[:, self.args.K - self.args.zero_K:, :]
                ), dim=1
            )
        if self.args.zero_L > 0:
            s_u = torch.cat(
                (
                    s_u,
                    torch.complex(torch.zeros(n, self.args.zero_L, self.args.N_t),
                                  torch.zeros(n, self.args.zero_L, self.args.N_t))
                ), dim=1
            )
            r_u = torch.cat(
                (
                    r_u,
                    torch.complex(torch.zeros(n, self.args.zero_L, self.args.R),
                                  torch.zeros(n, self.args.zero_L, self.args.R))
                ), dim=1
            )
        res = torch.tensor(mat['SEE_dataset'])
        return MyTestDataset(H, s_u, r_u, res, self.args.use_data_num)