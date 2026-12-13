from sympy.printing.printer import Printer

from util.scanner import *
from torch import optim
import torch
import sys
from util.printer import DLPrinter
from util.DataUtil import TrainDataUtil, TestDataUtil
from util.trainer import Trainer
import time
from abstract.BaseClass import BaseClass
from util.tester import test
class Starter(BaseClass):
    def __init__(self, args):
        BaseClass.__init__(self, args)
        self.scanner = Scanner(args)
        self.trainer = Trainer(args)
        self.path = self.get_path()
        self.printer = DLPrinter(args)

        return

    def get_path(self):
        t = time.localtime()
        path = f'output/{self.args.network}/{self.args.func}/{t.tm_year}_{t.tm_mon}_{t.tm_mday}_{t.tm_hour}_{t.tm_min}_{t.tm_sec}'
        os.makedirs(path)
        path += '/'
        return path

    def get_optimizer(self, net, optimizer_name, lr, betas=(0.9, 0.999), momentum=0.9, alpha=0.9):
        if optimizer_name == 'SGD':
            return optim.SGD(net, lr=lr)
        elif optimizer_name == 'Adam':
            return optim.Adam(net, lr=lr, betas=betas)
        elif optimizer_name == 'momentum':
            return optim.SGD(net, lr=lr, momentum=momentum)
        elif optimizer_name == 'RMSprop':
            return optim.RMSprop(net, alpha=alpha)
        elif optimizer_name == 'AdamW':
            return optim.AdamW(net, lr=lr)
        else:
            print('there is no matched optimizer')
            sys.exit(0)

    def start(self):
        if self.args.func == 'train':
            self.train()
        elif self.args.func == 'test':
            self.test()
        else:
            print('there is no matched function')
            sys.exit(0)

    def base_environment(self):
        classes = self.scanner.scan()
        target_network_class = self.scanner.scan_from_classes(self.args.network, classes['network'])
        target_dataset_class = self.scanner.scan_from_classes(self.args.dataset, classes['dataset'])
        target_loss_function_class = self.scanner.scan_from_classes(self.args.loss_function, classes['loss_function'])

        target_network = target_network_class(self.args)
        target_network = target_network.to(self.args.device)
        target_dataset = target_dataset_class(self.args)
        target_loss_function = target_loss_function_class(self.args)
        return target_dataset, target_network, target_loss_function, target_network_class, target_dataset_class, target_loss_function_class

    def train(self):
        target_dataset, target_network, target_loss_function, target_network_class, target_dataset_class, target_loss_function_class = self.base_environment()
        best_net = None
        if self.args.early_stop:
            best_net = target_network_class(self.args)
            best_net = best_net.to(self.args.device)

        dataLoader = TrainDataUtil(self.args, target_dataset.get_data()).get_data_loader()

        optimizer = self.get_optimizer(net=target_network.parameters(), optimizer_name=self.args.optimizer, lr=self.args.lr)

        if self.args.use_exist_net:
            target_network.load_state_dict(torch.load(self.args.exist_net_path, map_location=self.args.device))

        result = self.trainer.train(target_network, target_loss_function, optimizer, dataLoader, self.path, best_net)

        self.printer.print(self.path, result, best_net)

    def test(self):
        target_dataset, target_network, target_loss_function, target_network_class, target_dataset_class, target_loss_function_class = self.base_environment()
        best_net = target_network

        dataLoader = TestDataUtil(self.args, target_dataset.get_data()).get_data_loader()

        target_network.load_state_dict(torch.load(self.args.exist_net_path, map_location=self.args.device))

        result = test(self.args, best_net, dataLoader["test"], target_loss_function)

        self.printer.print_test(self.path, result)


