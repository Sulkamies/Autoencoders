import network_sparse_autoencoder
import network_sparse_autoencoder_KL
import torch
import torch_directml
from data_fetch import load_mnist_for_sgd

# Hyperparameters
lam = 0.4       # Sparsity penalty magnitude for autoencoder training
beta = 0.3      # Sparsity penalty parameters for autoencoder training with Bernoulli KL divergence penalty
p = 0.1         # Sparsity penalty parameters for autoencoder training with Bernoulli KL divergence penalty
mbs = 1024      # Mini-batch size
eta = 3.0       # Learning rate
epochs = 10

hardware = 'cpu' # On which hardware (cpu or gpu) should the computation in pytorch take place

# Defines the hardware on which pytorch performs computation and where the trained parameters are unloaded
if hardware == 'gpu' :
    device = torch_directml.device()
else : 
    device = torch.device(hardware) 
    

# Initiate data collection
training_data, test_data = load_mnist_for_sgd("mnist_matrix_format.pt", 0, device)


# Initializes the network 

#net_sparse_autoencoder = network_sparse_autoencoder.Network([784, 1000, 784], device)

#net_sparse_autoencoder_KL = network_sparse_autoencoder_KL.Network([784, 784, 784], device)



# Initialize the training

#net_sparse_autoencoder.SGD(training_data, epochs, mbs, eta, lam)

#net_sparse_autoencoder_KL.SGD(training_data, epochs, mbs, eta, beta, p)






