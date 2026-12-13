from abc import ABC, abstractmethod
from abstract.BaseClass import BaseClass
class BaseDataset(BaseClass):
    def __init__(self, args):
        BaseClass.__init__(self, args)

    @abstractmethod
    def get_data(self):
        pass

