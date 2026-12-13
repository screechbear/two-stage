from abc import ABC, abstractmethod

class BaseClass(ABC):
    def __init__(self, args):
        self.args = args