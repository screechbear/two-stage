import tqdm


def test(args, net, dataLoader, loss_func):
    net.eval()
    batch_count = 0
    test_loss = 0.0
    if args.func == "test":
        for data in tqdm.tqdm(dataLoader):
            true_data = {}
            for key, value in data.items():
                true_data[key] = value.to(args.device)

            output = net(true_data)

            loss = loss_func.test_loss(true_data, output)

            test_loss += loss.detach().cpu().numpy()
            batch_count += 1
    else:
        for data in dataLoader:
            true_data = {}
            for key, value in data.items():
                true_data[key] = value.to(args.device)

            output = net(true_data)

            loss = loss_func.test_loss(true_data, output)

            test_loss += loss.detach().cpu().numpy()
            batch_count += 1

    return test_loss / batch_count