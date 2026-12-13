from abc import ABC, abstractmethod
from abstract.BaseClass import BaseClass
import torch.nn as nn
class BaseNet(BaseClass, nn.Module):
    def __init__(self, args):
        BaseClass.__init__(self, args)
        nn.Module.__init__(self)

