from torch import optim
import sys
import torch
from abstract.BaseLoss import BaseLoss
from util.lossUtil import *
from util.annotation import loss_function

@loss_function(name="SEE_Beamforming")
class SEEBeamforming(BaseLoss):
    def __init__(self, args):
        BaseLoss.__init__(self, args)
        self.device = args.device
        self.p_c = torch.tensor(args.p_c).to(self.device)
        self.n_t = args.N_t
        self.batch_size = args.batch_size
        self.p_max = torch.tensor(db2num(args.p_max)).to(self.device)
        self.p_max = self.p_max.repeat(self.batch_size, 1) / 1000
        self.K = args.K
        self.L = args.L
        self.base = 1 / args.base
        self.noise = torch.tensor(dbm2num(args.noise)).to(self.device) / self.base
        self.gama = args.gama

        self.zero1 = torch.zeros((self.batch_size, self.K, self.n_t)).to(self.device)
        self.zero2 = torch.zeros((self.batch_size, self.L, self.n_t)).to(self.device)
        self.check1 = torch.ones((self.batch_size, self.K, self.n_t)).to(self.device) * 0.01
        self.check2 = torch.ones((self.batch_size, self.L, self.n_t)).to(self.device) * 0.01

    def getLoss(self, data, output, test):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        beamforming = output["beamforming"]
        phi = output["phi"]
        w = beamforming[:, :self.K, :].transpose(1, 2)
        z = beamforming[:, self.K:self.L + self.K, :].transpose(1, 2)
        return secLoss_see(H, s_u, r_u, w, z, phi, self.K, self.L, self.p_c, self.noise, self.gama, self.device, test)

    def train_loss(self, data, output):
        return self.getLoss(data, output, False)

    def test_loss(self, data, output):
        return self.getLoss(data, output, True)


@loss_function(name="SEE_Hybrid")
class SEEHybrid(BaseLoss):
    def __init__(self, args):
        BaseLoss.__init__(self, args)
        self.device = args.device
        self.p_c = torch.tensor(args.p_c).to(self.device)
        self.n_t = args.N_t
        self.batch_size = args.batch_size
        self.p_max = torch.tensor(db2num(args.p_max)).to(self.device)
        self.p_max = self.p_max.repeat(self.batch_size, 1) / 1000
        self.K = args.K
        self.L = args.L
        self.base = 1 / args.base
        self.noise = torch.tensor(dbm2num(args.noise)).to(self.device) / self.base
        self.gama = args.gama

        self.zero1 = torch.zeros((self.batch_size, self.K, self.n_t)).to(self.device)
        self.zero2 = torch.zeros((self.batch_size, self.L, self.n_t)).to(self.device)
        self.check1 = torch.ones((self.batch_size, self.K, self.n_t)).to(self.device) * 0.01
        self.check2 = torch.ones((self.batch_size, self.L, self.n_t)).to(self.device) * 0.01

    def getLoss(self, data, output, test):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        res_list = output["res_list"]
        phi = output["phi"]
        return secLoss_see2(H, s_u, r_u, res_list, phi, self.n_t, self.K, self.L, self.p_c, self.noise, self.gama, self.device, test)

    def train_loss(self, data, output):
        return self.getLoss(data, output, False)

    def test_loss(self, data, output):
        return self.getLoss(data, output, True)


@loss_function(name="SEE_Beamforming_test")
class SEEBeamformingTest(BaseLoss):
    def __init__(self, args):
        BaseLoss.__init__(self, args)
        self.device = args.device
        self.p_c = torch.tensor(args.p_c).to(self.device)
        self.n_t = args.N_t
        self.batch_size = args.batch_size
        self.p_max = torch.tensor(db2num(args.p_max)).to(self.device)
        self.p_max = self.p_max.repeat(self.batch_size, 1) / 1000
        self.K = args.K
        self.L = args.L
        self.base = 1 / args.base
        self.noise = torch.tensor(dbm2num(args.noise)).to(self.device) / self.base
        self.gama = args.gama

        self.zero1 = torch.zeros((self.batch_size, self.K, self.n_t)).to(self.device)
        self.zero2 = torch.zeros((self.batch_size, self.L, self.n_t)).to(self.device)
        self.check1 = torch.ones((self.batch_size, self.K, self.n_t)).to(self.device) * 0.01
        self.check2 = torch.ones((self.batch_size, self.L, self.n_t)).to(self.device) * 0.01

    def train_loss(self, data, output):
        pass

    def test_loss(self, data, output):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        beamforming = output["beamforming"]
        phi = output["phi"]
        target = data["target"].reshape(self.batch_size)
        w = beamforming[:, :self.K, :].transpose(1, 2)
        z = beamforming[:, self.K:self.L + self.K, :].transpose(1, 2)
        see = - secLoss_see(H, s_u, r_u, w, z, phi, self.K, self.L, self.p_c, self.noise, self.gama, self.device, True,
                             False, zero_K=self.args.zero_K, zero_L=self.args.zero_L).reshape(self.batch_size)
        return torch.mean(see / target) * 100


@loss_function(name="SEE_Hybrid_test")
class SEEHybridTest(BaseLoss):
    def __init__(self, args):
        BaseLoss.__init__(self, args)
        self.device = args.device
        self.p_c = torch.tensor(args.p_c).to(self.device)
        self.n_t = args.N_t
        self.batch_size = args.batch_size
        self.p_max = torch.tensor(db2num(args.p_max)).to(self.device)
        self.p_max = self.p_max.repeat(self.batch_size, 1) / 1000
        self.K = args.K
        self.L = args.L
        self.base = 1 / args.base
        self.noise = torch.tensor(dbm2num(args.noise)).to(self.device) / self.base
        self.gama = args.gama

        self.zero1 = torch.zeros((self.batch_size, self.K, self.n_t)).to(self.device)
        self.zero2 = torch.zeros((self.batch_size, self.L, self.n_t)).to(self.device)
        self.check1 = torch.ones((self.batch_size, self.K, self.n_t)).to(self.device) * 0.01
        self.check2 = torch.ones((self.batch_size, self.L, self.n_t)).to(self.device) * 0.01

    def train_loss(self, data, output):
        pass

    def test_loss(self, data, output):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        res_list = output["res_list"]
        phi = output["phi"]
        target = data["target"].reshape(self.batch_size)
        see = - secLoss_see2(H, s_u, r_u, res_list, phi, self.n_t, self.K, self.L, self.p_c, self.noise, self.gama,
                            self.device, True, False).reshape(self.batch_size)
        return torch.mean(see / target) * 100