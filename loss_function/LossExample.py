from util.annotation import loss_function
from abstract.BaseLoss import BaseLoss
import torch.nn.functional as F
import torch
@loss_function("TrainLossExample")
class TrainLossExample(BaseLoss):
    def __init__(self, args):
        BaseLoss.__init__(self, args)
        self.testTensor = torch.ones((args.batch_size, 1)).to(args.device)

    def train_loss(self, data, output):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        res = output["res"]
        loss = F.mse_loss(res, self.testTensor, reduction="mean")
        return loss

    def test_loss(self, data, output):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        res = output["res"]
        loss = F.mse_loss(res, self.testTensor, reduction="mean")
        return loss

@loss_function("TestLossExample")
class TestLossExample(BaseLoss):
    def __init__(self, args):
        BaseLoss.__init__(self, args)

    def train_loss(self, data, output):
        pass

    def test_loss(self, data, output):
        H = data["H"]
        s_u = data["s_u"]
        r_u = data["r_u"]
        target = data["target"]
        res = output["res"]
        loss = F.mse_loss(res, target, reduction="mean")
        return loss
