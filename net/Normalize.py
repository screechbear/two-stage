import torch
from torch import nn


def db_num(db):
    return 10 ** (db / 10)


class Normalize(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.p_max = torch.tensor(db_num(args.p_max)).to(self.device)
        self.batch_size = args.batch_size


    def get_w_w(self, x):
        """
        对于每个batch_size求每个用户的波束赋形向量2范式之和         0402转置了
        :param x:[batch_size, N_t, K]
        :return: s[batch_size, 1]
        """
        '''# 循环方式
        batch_size = x.shape[0]
        n = x.shape[2]
        x_conj = torch.conj(x)
        s = torch.complex(torch.zeros(batch_size, n), torch.zeros(batch_size, n)).to(self.device)
        for i in range(batch_size):
            for j in range(n):
                s[i, j] += (x_conj[i, :, j] * x[i, :, j]).sum()
        res = s.sum(axis=1)
        '''
        # 向量化
        res = (torch.conj(x) * x).sum(axis=2)
        res = res.sum(axis=1).reshape(-1, 1)
        return res.real

    def get_p_t(self, w):
        """

        :param w: [batch_size, Nt, K]
        :param z: [batch_size, Nt, L]
        :return: [batch_size, 1]
        """
        return self.get_w_w(w)

    def normalize(self, w):
        """
        最后一层激活函数，放在了这里,（算法已经实现了向量化）      0402转置了
        :param w:[batch_size, Nt, K]
        :param z:[batch_size, Nt, L(1)]
        :return: normal_w, normal_z
        """
        '''
        # 此向量化方法梯度有问题
        p_t = self.get_p_t(w, z)
        # 大于的 more_flag=para, 小于的 more_flag=0.
        # 大于的 low_flag=0, 小于的 low_flag=1.
        # a = p_t.max()
        more_flag = torch.sqrt((p_t > self.p_max).float() * self.p_max / p_t)
        low_flag = (p_t <= self.p_max).float()
        para = (more_flag + low_flag).reshape(self.batch_size, 1, 1)
        # 大于的 para=para, 小于的 para=1.
        return para * w, para * z'''
        p_t = self.get_p_t(w)
        flag = torch.max(self.p_max, p_t)
        para = torch.sqrt(self.p_max / flag).reshape((self.batch_size, 1, 1))
        return w * para

    def forward(self, w):
        return self.normalize(w)