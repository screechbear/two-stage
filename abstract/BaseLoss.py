from abc import ABC, abstractmethod
from abstract.BaseClass import BaseClass
import torch.nn as nn

class BaseLoss(BaseClass):
    def __init__(self, args):
        BaseClass.__init__(self, args)

    @abstractmethod
    def train_loss(self, data, output):
        pass

    def test_loss(self, data, output):
        pass

