import torch.nn.functional as F
from net.Normalize import *
from util.annotation import network
from abstract.BaseNet import BaseNet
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

@network("MLPHybrid")
class MLPHybrid(BaseNet):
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

        self.getPhiNet = PhiOut(args, 5120, 640, 128, 1 * self.R)

        self.net_1 = nn.Sequential(
            nn.Linear(((self.U + self.R) * self.N_t + self.U * self.R) * 2, 2560),
            nn.LeakyReLU(0.1),
            nn.Linear(2560, 5120),
            nn.LeakyReLU(0.1),
        )

        self.getBeamFormingNet_K = nn.Sequential(
            nn.Linear(5120, 640),
            nn.LeakyReLU(0.1),
            nn.Linear(640, 2 * self.K),
        )
        self.getBeamFormingNet_L = nn.Sequential(
            nn.Linear(5120, 640),
            nn.LeakyReLU(0.1),
            nn.Linear(640, 2 * self.L),
        )
        last_linear = self.getBeamFormingNet_K[2]  # 获取最后一个 Linear 层
        nn.init.constant_(last_linear.bias, val=self.p / self.U)
        last_linear = self.getBeamFormingNet_L[2]  # 获取最后一个 Linear 层
        nn.init.constant_(last_linear.bias, val=self.p / self.U)

    def normalize(self, p):
        p_sum = torch.sum(p, dim=1, keepdim=True).repeat(1, self.U)
        return torch.where(p_sum > self.p_max, p * self.p_max / p_sum, p)


    def forward(self, H, s_u, r_u, with_normal):
        init_R = torch.cat((H.real, H.imag), dim=2)
        init_U = torch.cat((s_u.real, s_u.imag), dim=2)
        edge_feature = torch.cat((r_u.real.reshape(-1, self.U, self.R, 1), r_u.imag.reshape(-1, self.U, self.R, 1)), dim=3).reshape((-1, 2))
        x = torch.cat((init_R.reshape(self.batch_size, -1), init_U.reshape(self.batch_size, -1), edge_feature.reshape(self.batch_size, -1)), dim=1)

        x = self.net_1(x)
        phi = self.getPhiNet(x)

        K = self.getBeamFormingNet_K(x).reshape(self.batch_size, self.K, 2)
        L = self.getBeamFormingNet_L(x).reshape(self.batch_size, self.L, 2)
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





