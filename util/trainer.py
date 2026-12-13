import time

import numpy as np
import torch
from tqdm import tqdm

from util.tester import test
from abstract.BaseClass import BaseClass

class Trainer(BaseClass):
    def __init__(self, args):
        BaseClass.__init__(self, args)

    def train(self, net, loss_func, optimizer, dataLoader, path, best_net=None):
        train_loss_list = []
        val_loss_list = []
        epoch_time = []

        best_epoch = 0
        best_val = None
        early_stop_count_down = self.args.early_stop_epoch

        bar = tqdm(range(1, self.args.epoch + 1))

        for i in bar:

            net.train()
            epoch_loss = 0
            batch_count = 0
            batch_time = []
            # optimizer = opt_list[(i - 1) % len(opt_list)]

            lr = optimizer.state_dict()['param_groups'][0]['lr']

            for data in dataLoader['train']:
                batch_start_time = time.time()

                true_data = {}
                for key, value in data.items():
                    true_data[key] = value.to(self.args.device)

                optimizer.zero_grad()

                output = net(true_data)

                loss = loss_func.train_loss(true_data, output)
                loss.backward()
                # print(loss)
                # for params in net.parameters():
                #     a = params.grad
                # print(a)
                # torch.nn.utils.clip_grad_norm_(parameters=net.parameters(), max_norm=10, norm_type=2)
                # elif train_method == 'have':

                with torch.no_grad():
                    loss_test = loss_func.test_loss(true_data, output)
                    epoch_loss += loss_test.detach().cpu().numpy()
                    batch_count += 1
                    batch_time.append(time.time() - batch_start_time)
                    bar.set_description(f'batch_loss:{loss_test.detach().cpu().numpy():.4f}, '
                                        f'epoch_average_loss:{epoch_loss / batch_count:.4f}, '
                                        f'当前学习率: {lr: .6f}')
                optimizer.step()

            with torch.no_grad():
                train_loss = epoch_loss / batch_count
                train_loss_list.append(train_loss)

                epoch_time.append(np.array(batch_time).sum())

                val_loss = test(self.args, net, dataLoader['val'], loss_func)

                torch.save(net.state_dict(), path + f'net.pth')
                torch.save(torch.zeros((1, 1)), path + f'{i}_{val_loss}')

                val_loss_list.append(val_loss)
                print(f'[{i}/{self.args.epoch}]:epoch_val_loss:{val_loss:.4f}')

                if self.args.early_stop:
                    if best_val is None or val_loss_list[-1] < best_val:
                        best_net.load_state_dict(net.state_dict())
                        best_val = val_loss_list[-1]
                        early_stop_count_down = self.args.early_stop_epoch

                    else:
                        early_stop_count_down -= 1
                        if early_stop_count_down == 0:
                            print(f'\n{"*" * 40}\n')
                            print('early stop')
                            print(f'\n{"*" * 40}\n')
                            break

        if self.args.early_stop:
            best_net.load_state_dict(net.state_dict())

        print(f'\n{"*" * 40}\n')
        print('final result:')
        print(f'get validation loss {min(np.array(val_loss_list)) :.4f} ')

        test_loss = test(self.args, net, dataLoader['test'], loss_func)
        print('test result:')
        print(f'test loss: {test_loss:.4f}')

        return {
            "train_loss_list": train_loss_list,
            "val_loss_list": val_loss_list,
            "test_loss": test_loss,
            "epoch_time": epoch_time,
        }
