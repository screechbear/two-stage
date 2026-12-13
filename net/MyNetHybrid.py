import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from util.annotation import network
from abstract.BaseNet import BaseNet
import torch
from torch import nn
import torch_geometric as pyg
import torch.nn.functional as F
from net.Normalize import *
from net.GAT import GAT
from net.EGAT import GAT2
from net.graphUtils import *

class GATEdgeLayer(nn.Module):
    def __init__(self, in_channels, out_channels, heads, edge_dim=2, alpha=0.1, dropout=0, concat=True, add_self_loops=False):
        super().__init__()
        self.net = GAT2(in_channels=in_channels,
                                    out_channels=out_channels,
                                    heads=heads,
                                    negative_slope=alpha,
                                    dropout=dropout,
                                    edge_dim=edge_dim,
                                    add_self_loops=add_self_loops,
                                    bias=True,
                                    concat=concat)

    def forward(self, x, edge, edge_attr):
        res = self.net(x, edge, edge_attr)
        return res

class GATLayer(nn.Module):
    def __init__(self, in_channels, out_channels, heads, alpha=0.1, dropout=0, concat=True, share_weights=False,
                 add_self_loops=False):
        super().__init__()
        self.net = GAT(in_channels=in_channels,
                                    out_channels=out_channels,
                                    heads=heads,
                                    dropout=dropout,
                                    negative_slope=alpha,
                                    share_weights=share_weights,
                                    add_self_loops=add_self_loops,
                                    concat=concat)

    def forward(self, x, edge):
        res = self.net(x, edge)
        return res


class SemanticAttention(nn.Module):
    def __init__(self, in_channels, hidden_size):
        super(SemanticAttention, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False),
        )

    def forward(self, z):
        # [batch_size, n, g, feature]
        a, b, c, d = z.shape
        w = self.net(z).mean(1)
        # (batch_size, g, 1)
        beta = torch.softmax(w, dim=1)
        # (batch_size, g, 1)
        beta = beta.repeat(1, b, 1).reshape(a, b, c, 1)
        # (batch_size, n, g, 1)
        res = (beta * z).sum(2).reshape(-1, d)

        return res  # (-1, feature)


class FeatureEnhancementNet(nn.Module):
    def __init__(self, args, in_feature, out_feature, heads):
        super().__init__()
        self.N_t = args.N_t
        self.R = args.R
        self.K = args.K
        self.L = args.L
        self.U = args.K + args.L
        self.batch_size = args.batch_size
        self.device = args.device
        self.heads = heads
        self.out_feature = out_feature

        self.adapt = nn.Sequential(
            nn.Linear(2 * self.N_t, in_feature),
            nn.LeakyReLU(0.1)
        )

        self.R_K = GATEdgeLayer(in_feature, self.out_feature, heads, edge_dim=2, dropout=args.dropout, add_self_loops=False)
        self.R_L = GATEdgeLayer(in_feature, self.out_feature, heads, edge_dim=2, dropout=args.dropout, add_self_loops=False)
        self.K_L = GATLayer(in_feature, self.out_feature, heads, dropout=args.dropout, add_self_loops=False)
        self.N_N = GATLayer(in_feature, self.out_feature, heads, dropout=args.dropout, add_self_loops=False)

        self.edge_R_K, self.edge_R_K_select = self.get_edge_R_K()
        self.edge_R_L, self.edge_R_L_select = self.get_edge_R_L()
        self.edge_K_L = self.get_edge_K_L()
        self.edge_N_N = self.get_edge_N_N()

    def get_edge_N_N(self):
        edge = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(i):
                    res_1 = [get_R(i, self.U, self.R, self.K, b), get_R(j, self.U, self.R, self.K, b)]
                    res_2 = [get_R(j, self.U, self.R, self.K, b), get_R(i, self.U, self.R, self.K, b)]
                    edge += [res_1, res_2]

            for i in range(self.K):
                for j in range(i):
                    res_1 = [get_K(i, self.U, self.R, self.K, b), get_K(j, self.U, self.R, self.K, b)]
                    res_2 = [get_K(j, self.U, self.R, self.K, b), get_K(i, self.U, self.R, self.K, b)]
                    edge += [res_1, res_2]

            for i in range(self.L):
                for j in range(i):
                    res_1 = [get_L(i, self.U, self.R, self.K, b), get_L(j, self.U, self.R, self.K, b)]
                    res_2 = [get_L(j, self.U, self.R, self.K, b), get_L(i, self.U, self.R, self.K, b)]
                    edge += [res_1, res_2]

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        return edge

    def get_edge_R_K(self):
        edge = []
        edge_select = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(self.K):
                    res_1, res_2 = get_edge_R2K(i, j, self.U, self.R, self.K, b)
                    res_3, res_4 = get_edge_K2R(j, i, self.U, self.R, self.K, b)
                    edge += [res_1, res_3]
                    edge_select += [res_2, res_4]

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        edge_select = torch.tensor(edge_select).to(self.device)
        return edge, edge_select


    def get_edge_R_L(self):
        edge = []
        edge_select = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(self.L):
                    res_1, res_2 = get_edge_R2L(i, j, self.U, self.R, self.K, b)
                    res_3, res_4 = get_edge_L2R(j, i, self.U, self.R, self.K, b)
                    edge += [res_1, res_3]
                    edge_select += [res_2, res_4]

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        edge_select = torch.tensor(edge_select).to(self.device)
        return edge, edge_select

    def get_edge_K_L(self):
        edge = []

        for b in range(self.batch_size):
            for i in range(self.K):
                for j in range(self.L):
                    res_1 = get_edge_K2L(i, j, self.U, self.R, self.K, b)
                    res_2 = get_edge_L2K(j, i, self.U, self.R, self.K, b)
                    edge += [res_1, res_2]

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        return edge


    def forward(self, x, edge_feature):
        # x[batch_size, R + U, 2 * N_t]
        x = self.adapt(x)
        x_1 = x.reshape(self.batch_size * (self.U + self.R), -1)
        res1 = self.R_K(x_1, self.edge_R_K, edge_feature[self.edge_R_K_select]).reshape(self.batch_size, self.R + self.U, self.out_feature * self.heads)
        res2 = self.R_L(x_1, self.edge_R_L, edge_feature[self.edge_R_L_select]).reshape(self.batch_size, self.R + self.U, self.out_feature * self.heads)
        x_2 = x[:, self.R:, :].reshape(self.batch_size * self.U, -1)
        res3 = self.K_L(x_2, self.edge_K_L).reshape(self.batch_size, self.U, self.out_feature * self.heads)
        res4 = self.N_N(x_1, self.edge_N_N).reshape(self.batch_size, self.R + self.U, self.out_feature * self.heads)

        R = torch.cat((res1[:, :self.R, :], res2[:, :self.R, :], res4[:, :self.R, :]), dim=2)
        K = torch.cat((res1[:, self.R:self.R+self.K, :], res3[:, :self.K, :], res4[:, self.R:self.R + self.K, :]), dim=2)
        L = torch.cat((res2[:, self.R+self.K:, :], res3[:, self.K:, :], res4[:, self.R + self.K:, :]), dim=2)

        return R, torch.cat((K, L), dim=1)


class ExchangeInfoNet(nn.Module):
    def __init__(self, args, in_channels_R, in_channels_U, out_channels_R, out_channels_U, heads):
        super().__init__()
        self.N_t = args.N_t
        self.R = args.R
        self.K = args.K
        self.L = args.L
        self.U = args.K + args.L
        self.batch_size = args.batch_size
        self.device = args.device
        self.heads = heads
        c = max(in_channels_U, in_channels_R)
        self.R2K = GATEdgeLayer(c, out_channels_U, heads, edge_dim=2, dropout=args.dropout)
        self.R2L = GATEdgeLayer(c, out_channels_U, heads, edge_dim=2, dropout=args.dropout)
        self.K2R = GATEdgeLayer(c, out_channels_R, heads, edge_dim=2, dropout=args.dropout)
        self.L2R = GATEdgeLayer(c, out_channels_R, heads, edge_dim=2, dropout=args.dropout)
        self.target = out_channels_U * heads

        self.edge_R2K, self.edge_R2K_select = self.get_edge_R2K()
        self.edge_R2L, self.edge_R2L_select = self.get_edge_R2L()
        self.edge_K2R, self.edge_K2R_select = self.get_edge_K2R()
        self.edge_L2R, self.edge_L2R_select = self.get_edge_L2R()

    def get_edge_R2K(self):
        edge = []
        edge_select = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(self.K):
                    res1, res2 = get_edge_R2K(i, j, self.U, self.R, self.K, b)
                    edge.append(res1)
                    edge_select.append(res2)

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        edge_select = torch.tensor(edge_select).to(self.device)
        return edge, edge_select

    def get_edge_R2L(self):
        edge = []
        edge_select = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(self.L):
                    res1, res2 = get_edge_R2L(i, j, self.U, self.R, self.K, b)
                    edge.append(res1)
                    edge_select.append(res2)

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        edge_select = torch.tensor(edge_select).to(self.device)
        return edge, edge_select

    def get_edge_K2R(self):
        edge = []
        edge_select = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(self.K):
                    res1, res2 = get_edge_K2R(j, i, self.U, self.R, self.K, b)
                    edge.append(res1)
                    edge_select.append(res2)

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        edge_select = torch.tensor(edge_select).to(self.device)
        return edge, edge_select

    def get_edge_L2R(self):
        edge = []
        edge_select = []

        for b in range(self.batch_size):
            for i in range(self.R):
                for j in range(self.L):
                    res1, res2 = get_edge_L2R(j, i, self.U, self.R, self.K, b)
                    edge.append(res1)
                    edge_select.append(res2)

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        edge_select = torch.tensor(edge_select).to(self.device)
        return edge, edge_select

    def pad(self, x, c):
        return F.pad(
            input=x,
            pad=(0, c - x.shape[2], 0, 0, 0, 0),  # 关键：仅前两个数非0（对应dim3）
            mode='constant',
            value=0
        )

    def forward(self, init_R, init_U, R_feature, U_feature, edge_feature):
        c = max(R_feature.shape[2], U_feature.shape[2])
        if R_feature.shape[2] < c:
            R_feature = self.pad(R_feature, c)
        if U_feature.shape[2] < c:
            U_feature = self.pad(U_feature, c)

        x = torch.cat((R_feature, U_feature), dim=1).reshape(self.batch_size * (self.R + self.U), -1)

        res_R2K = self.R2K(x, self.edge_R2K, edge_feature[self.edge_R2K_select]).reshape(self.batch_size, self.R + self.U,
                                                                                         -1)[:, self.R:self.R + self.K, :]
        res_R2L = self.R2L(x, self.edge_R2L, edge_feature[self.edge_R2L_select]).reshape(self.batch_size, self.R + self.U,
                                                                                         -1)[:, self.R + self.K:, :]
        res_K2R = self.K2R(x, self.edge_K2R, edge_feature[self.edge_K2R_select]).reshape(self.batch_size, self.R + self.U,
                                                                                         -1)
        res_L2R = self.L2R(x, self.edge_L2R, edge_feature[self.edge_L2R_select]).reshape(self.batch_size, self.R + self.U,
                                                                                         -1)
        res_R2u = torch.cat((res_R2K, res_R2L), dim=1)
        return (self.pad(init_R, self.target) + self.pad(R_feature, self.target) + res_K2R[:, :self.R, :] + res_L2R[:, :self.R, :],
                self.pad(init_U, self.target) + self.pad(U_feature, self.target) + res_R2u)

class UserExchangeNet(nn.Module):
    def __init__(self, args, in_channels, out_channels, heads, hidden_channels):
        super().__init__()
        self.N_t = args.N_t
        self.R = args.R
        self.K = args.K
        self.L = args.L
        self.U = args.K + args.L
        self.batch_size = args.batch_size
        self.device = args.device
        self.heads = heads
        self.out_channels = out_channels
        self.u2u = GATLayer(in_channels, out_channels, heads, dropout=args.dropout)
        self.u2e = GATLayer(in_channels, out_channels, heads, dropout=args.dropout)
        self.e2e = GATLayer(in_channels, out_channels, heads, dropout=args.dropout)
        self.e2u = GATLayer(in_channels, out_channels, heads, dropout=args.dropout)

        self.edge_u2u = self.get_edge_u2u()
        self.edge_u2e = self.get_edge_u2e()
        self.edge_e2u = self.get_edge_e2u()
        self.edge_e2e = self.get_edge_e2e()
        self.PI = torch.tensor(3.141592653589793).to(args.device)

        self.semanticAttention = SemanticAttention(out_channels * heads, hidden_channels)

    def get_edge_u2u(self):
        edge = []
        edge_from_interfere = []

        for b in range(self.batch_size):
            for i in range(self.K):
                for j in range(i):
                    edge.append(get_edge_K2K(i, j, self.U, self.R, self.K, b))
                    edge.append(get_edge_K2K(j, i, self.U, self.R, self.K, b))
            for i in range(self.K):
                edge.append(get_edge_K2K(i, i, self.U, self.R, self.K, b))

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        return edge

    def get_edge_u2e(self):
        edge = []
        edge_from_interfere = []

        for b in range(self.batch_size):
            for i in range(self.K):
                for j in range(self.L):
                    edge.append(get_edge_K2L(i, j, self.U, self.R, self.K, b))
            for i in range(self.L):
                edge.append(get_edge_L2L(i, i, self.U, self.R, self.K, b))

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        return edge

    def get_edge_e2u(self):
        edge = []
        edge_from_interfere = []

        for b in range(self.batch_size):
            for i in range(self.K):
                for j in range(self.L):
                    edge.append(get_edge_L2K(j, i, self.U, self.R, self.K, b))
            for i in range(self.K):
                edge.append(get_edge_K2K(i, i, self.U, self.R, self.K, b))

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        return edge

    def get_edge_e2e(self):
        edge = []
        edge_from_interfere = []

        for b in range(self.batch_size):
            for i in range(self.L):
                for j in range(i):
                    edge.append(get_edge_L2L(i, j, self.U, self.R, self.K, b))
                    edge.append(get_edge_L2L(j, i, self.U, self.R, self.K, b))
            for i in range(self.L):
                edge.append(get_edge_L2L(i, i, self.U, self.R, self.K, b))

        edge = torch.tensor(edge)
        edge = torch.transpose(edge, 0, 1).to(self.device)
        return edge

    def pad(self, x, c):
        return F.pad(
            input=x,
            pad=(0, c - x.shape[2], 0, 0, 0, 0),  # 关键：仅前两个数非0（对应dim3）
            mode='constant',
            value=0
        )

    def forward(self, x, init_x):
        # [batch, U, feature]
        # [batch, U, feature]
        xx = x.reshape(self.batch_size * self.U, -1)
        u2u = self.u2u(xx, self.edge_u2u).reshape(self.batch_size, self.U, -1)[:, :self.K, :]
        e2u = self.e2u(xx, self.edge_e2u).reshape(self.batch_size, self.U, -1)[:, :self.K, :]
        u2e = self.u2e(xx, self.edge_u2e).reshape(self.batch_size, self.U, -1)[:, self.K:, :]
        e2e = self.e2e(xx, self.edge_e2e).reshape(self.batch_size, self.U, -1)[:, self.K:, :]
        u2u = torch.cat((u2u, e2e), dim=1)
        u2e = torch.cat((e2u, u2e), dim=1)

        # return (u2u + u2e).reshape(self.batch_size, self.U, -1)

        out = torch.stack((u2u, u2e), dim=1)
        # out = out.reshape(self.batch_size, self.U, 2, self.out_channels * self.heads)
        out = torch.transpose(out, 1, 2)
        out = self.semanticAttention(out)
        return out.reshape(self.batch_size, self.U, -1) + self.pad(init_x, self.out_channels * self.heads) + self.pad(x,
                                                                                                                 self.out_channels * self.heads)

class PhiOut(nn.Module):
    def __init__(self, args, in_channels, hidden_1, hidden_2, out_channels):
        super().__init__()
        self.batch_size = args.batch_size
        self.R = args.R
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_1),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_1, hidden_2),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_2, out_channels),
            nn.Sigmoid()
        )
        self.PI = torch.tensor(3.141592653589793).to(args.device)

    def forward(self, x):
        res = self.net(x)
        res = res * 2 * self.PI
        phi = res.reshape(self.batch_size, self.R)
        phi = torch.complex(torch.cos(phi), torch.sin(phi))
        phi = torch.diag_embed(phi)
        return phi

@network("MyNetHybrid")
class MyNetHybrid(BaseNet):
    def __init__(self, args):
        BaseNet.__init__(self, args)
        self.N_t = args.N_t
        self.R = args.R
        self.K = args.K
        self.L = args.L
        self.U = args.K + args.L
        self.batch_size = args.batch_size
        self.device = args.device
        self.p_max = torch.tensor(db_num(args.p_max)).to(self.device)
        self.p = db_num(args.p_max) / 1000
        self.p_max = self.p_max.repeat(self.batch_size, self.U) / 1000

        self.featureEnhancementNet = FeatureEnhancementNet(args, 640, 32, 5)

        self.exchangeInfoNet_1 = ExchangeInfoNet(args, 480, 480, 64, 64, 10)
        self.exchangeInfoNet_2 = ExchangeInfoNet(args, 640, 640, 64, 64, 10)

        self.userExchangeNet_1 = UserExchangeNet(args, 640, 128, 10, 128)
        self.userExchangeNet_2 = UserExchangeNet(args, 1280, 256, 10, 128)
        self.adapt_K = nn.Sequential(
            nn.Linear(2 * self.N_t, 640),
            nn.LeakyReLU(0.1)
        )

        self.adapt_L = nn.Sequential(
            nn.Linear(2 * self.N_t, 640),
            nn.LeakyReLU(0.1)
        )

        self.getPhiNet = PhiOut(args, 640, 320, 128, 1)

        self.normalize = Normalize(args)

        self.getBeamFormingNet_K = nn.Sequential(
            nn.Linear(2560, 640),
            nn.LeakyReLU(0.1),
            nn.Linear(640, 2),
        )
        self.getBeamFormingNet_L = nn.Sequential(
            nn.Linear(2560, 640),
            nn.LeakyReLU(0.1),
            nn.Linear(640, 2),
        )
        last_linear = self.getBeamFormingNet_K[2]  # 获取最后一个 Linear 层
        nn.init.constant_(last_linear.bias, val=self.p / self.U)
        last_linear = self.getBeamFormingNet_L[2]  # 获取最后一个 Linear 层
        nn.init.constant_(last_linear.bias, val=self.p / self.U)

    def get_hk_fl(self, s_k, r_k, phi, H):
        s_k_conj_trans = torch.conj(s_k).transpose(1, 2)
        r_k_conj_trans = torch.conj(r_k).transpose(1, 2)
        return s_k_conj_trans + torch.bmm(torch.bmm(r_k_conj_trans, phi), H)

    def get_h(self, s_u, r_u, phi, H):
        s_k = s_u[:, :self.K, :].transpose(1, 2)
        s_l = s_u[:, self.K:self.L + self.K, :].transpose(1, 2)
        r_k = r_u[:, :self.K, :].transpose(1, 2)
        r_l = r_u[:, self.K:self.L + self.K, :].transpose(1, 2)
        h_k = self.get_hk_fl(s_k, r_k, phi, H)  # [batch_size, K, N_t]
        f_l = self.get_hk_fl(s_l, r_l, phi, H)  # [batch_size, L, N_t]
        return torch.cat((h_k, f_l), dim=1)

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

    def normalize(self, p):
        p_sum = torch.sum(p, dim=1, keepdim=True).repeat(1, self.U)
        return torch.where(p_sum > self.p_max, p * self.p_max / p_sum, p)

    def forward(self, data):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        with_normal = True
        init_R = torch.cat((H.real, H.imag), dim=2)
        init_U = torch.cat((s_u.real, s_u.imag), dim=2)
        edge_feature = torch.cat((r_u.real.reshape(-1, self.U, self.R, 1), r_u.imag.reshape(-1, self.U, self.R, 1)), dim=3).reshape((-1, 2))
        # init_R[batch_size, R, 2 * N_t]
        # init_U[batch_size, U, 2 * N_t]
        # edge_feature[batch_size * U * R, 2]

        x = torch.cat((init_R, init_U), dim=1)

        R, U = self.featureEnhancementNet(x, edge_feature)
        R, U = self.exchangeInfoNet_1(init_R, init_U, R, U, edge_feature)
        R, U = self.exchangeInfoNet_2(init_R, init_U, R, U, edge_feature)
        phi = self.getPhiNet(R)

        s_k = s_u[:, :self.K, :].transpose(1, 2)
        s_l = s_u[:, self.K:self.L + self.K, :].transpose(1, 2)
        r_k = r_u[:, :self.K, :].transpose(1, 2)
        r_l = r_u[:, self.K:self.L + self.K, :].transpose(1, 2)
        h_k = self.get_hk_fl(s_k, r_k, phi, H)  # [batch_size, K, N_t]
        f_l = self.get_hk_fl(s_l, r_l, phi, H)  # [batch_size, L, N_t]

        U_t = torch.cat((h_k, f_l), dim=1).reshape(self.batch_size, self.U, self.N_t)
        U_t = torch.cat((U_t.real, U_t.imag), dim=2)
        U = U + torch.cat((self.adapt_K(U_t[:, :self.K, :]), self.adapt_L(U_t[:, self.K:, :])), dim=1)
        U = self.userExchangeNet_1(U, U_t)
        U = self.userExchangeNet_2(U, U_t)

        K = self.getBeamFormingNet_K(U[:, :self.K, :])
        L = self.getBeamFormingNet_L(U[:, self.K:, :])
        p = torch.exp(torch.cat((K[:, :, 0], L[:, :, 0]), dim=1).reshape(self.batch_size, self.U))
        if with_normal:
            p = self.normalize(p)
        p_k = p[:, :self.K].reshape(self.batch_size, self.K, 1)
        p_l = p[:, self.K:].reshape(self.batch_size, self.L, 1)

        alpha_k = F.sigmoid(K[:, :, 1]).reshape(self.batch_size, self.K, 1)
        alpha_l = F.sigmoid(L[:, :, 1]).reshape(self.batch_size, self.L, 1)
        return {
            "res_list": [alpha_k, alpha_l, p_k, p_l],
            "phi": phi
        }
