import os
import torch
import torch.nn.functional as F
from torchvision import datasets

def load_mnist_for_sgd(cache_path, std, device):
    if os.path.exists(cache_path):
        print("Loading cached MNIST dataset", flush=True)
        cached_data = torch.load(cache_path, map_location='cpu', weights_only=False)
        X_train, Y_train = cached_data['train']
        X_test, Y_test = cached_data['test']
    else:
        print("Downloading and processing MNIST dataset", flush=True)
        train_ds = datasets.MNIST(root='./data', train=True, download=True)
        test_ds = datasets.MNIST(root='./data', train=False, download=True)

        X_train = (train_ds.data.float() / 255.0).view(-1, 784).T
        X_test = (test_ds.data.float() / 255.0).view(-1, 784).T

        Y_train = F.one_hot(train_ds.targets, num_classes=10).float().T
        Y_test = F.one_hot(test_ds.targets, num_classes=10).float().T

        torch.save({'train': (X_train, Y_train), 'test': (X_test, Y_test)}, cache_path)

    # Generate noise on CPU before moving tensors to GPU
    X_test = X_test + torch.abs(torch.normal(mean=0.0, std=std, size=X_test.shape))

    print(f"Transferring tensors to {device}", flush=True)
    X_train_gpu, Y_train_gpu = X_train.to(device), Y_train.to(device)
    X_test_gpu, Y_test_gpu = X_test.to(device), Y_test.to(device)
    print("Data ready", flush=True)

    return (X_train_gpu, Y_train_gpu), (X_test_gpu, Y_test_gpu)






