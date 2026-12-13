import torch

from util.annotation import network
from abstract.BaseNet import BaseNet
import torch.nn as nn
@network("NetExample")
class NetExample(BaseNet):
    def __init__(self, args):
        BaseNet.__init__(self, args)
        self.net = nn.Sequential(
            nn.Linear(((args.U + args.R) * args.N_t + args.U * args.R) * 2, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 1),
            nn.LeakyReLU(0.1),
        )

    def forward(self, data):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        init_R = torch.cat((H.real, H.imag), dim=2)
        init_U = torch.cat((s_u.real, s_u.imag), dim=2)
        edge_feature = torch.cat((r_u.real.reshape(-1, self.args.U, self.args.R, 1), r_u.imag.reshape(-1, self.args.U, self.args.R, 1)),
                                 dim=3).reshape((-1, 2))
        x = torch.cat(
            (init_R.reshape(self.args.batch_size, -1), init_U.reshape(self.args.batch_size, -1), edge_feature.reshape(self.args.batch_size, -1)),
            dim=1)

        res = self.net(x)
        return {
            "res": res,
        }