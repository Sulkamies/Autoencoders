#Libraries
import torch

# This script trains a MLP with one hidden layer in a self-supervised manner. The model is trained to predict the input itself. 
# The goal for the model is to learn a sparse representation for the input data
# The idea is that the sparse representation would be a better representation with respect to the classification task: to predict labels from the embeddings rather than the raw data.  
# The loss function used is the MSE, and the regularizing term is the L1 activation sparsity term, which penalizes large activation values of the hidden layer (inducing sparsity of the representation).


# defines the networks structure
class Network:
    def __init__(self, sizes, device):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.device = device

        self.biases = [torch.randn(y, 1, device = device) for y in sizes[1:]]
        self.weights = [torch.randn(y, x, device = device) for x, y in zip(sizes[:-1], sizes[1:])]

    # trains the model with mini-batch SGD
    def SGD(self, training_data, epochs, mini_batch_size, eta, lam):
        X_train, Y_train = training_data
        n = X_train.shape[1]

        # optimization loop
        for j in range(epochs):
            # Generate a random permutation of column indices
            permutation = torch.randperm(n, device=self.device)

            # Slice contiguous mini-batches from the matrix
            for k in range(0, n, mini_batch_size):

                batch_indices = permutation[k : k + mini_batch_size]

                # Extracts a (784, mini_batch_size) matrix 
                mini_batch_X = X_train[:, batch_indices]

                # Pass the matrix to update function
                self.update_mini_batch(mini_batch_X, eta, lam)

            print("Epoch done")

        # Save the parameters into a Python dictionary
        parameters_dict = {
            'weights': self.weights,
            'biases': self.biases
        }

        # Save as a binary PyTorch file
        torch.save(parameters_dict, f'autoencoder_parameters_test.pt')
        print("Parameters saved successfully!")

    # update weights and biases with respect to a given mini-batch
    def update_mini_batch(self, X_batch, eta, lam): 
        nabla_b, nabla_w = self.backprop(X_batch, lam)

        m = X_batch.shape[1]
        self.weights = [w - (eta/m)*nw for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta/m)*nb for b, nb in zip(self.biases, nabla_b)]

    # performs backpropagation
    def backprop(self, X, lam):
        nabla_b = [torch.zeros(b.shape, device = self.device) for b in self.biases]
        nabla_w = [torch.zeros(w.shape, device = self.device) for w in self.weights]

        activation = X
        activations = [X]
        zs = []

        # Forward propagation
        for b, w in zip(self.biases, self.weights):
            z = torch.matmul(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)  

        # Back-propagation

        # Output-layer
        # cost_derivative compares the (784, m) output against the (784, m) input X
        delta = self.cost_derivative(activations[-1], X) * sigmoid_prime(zs[-1])

        # Sum delta across the batch dimension to keep the bias gradient shape (784, 1)
        nabla_b[-1] = torch.sum(delta, dim=1, keepdim=True)

        # Matrix multiplication sums the outer products across all m samples
        nabla_w[-1] = torch.matmul(delta, activations[-2].T)

        # Subsequent layers
        for l in range(2, self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)

            # Apply regularization term to the hidden layer
            if l == 2:  
                nabla_w_omega = lam * torch.matmul(sp, X.T)
                nabla_b_omega = lam * torch.sum(sp, dim=1, keepdim=True)
            else:
                nabla_w_omega = 0
                nabla_b_omega = 0

            delta = torch.matmul(self.weights[-l+1].T, delta) * sp
            nabla_b[-l] = torch.sum(delta, dim=1, keepdim=True) + nabla_b_omega
            nabla_w[-l] = torch.matmul(delta, activations[-l-1].T) + nabla_w_omega

        return (nabla_b, nabla_w)

    def cost_derivative(self, output_activations, X):
        return output_activations - X


# Other functions
 
# computes the output of a single neuron
def sigmoid(z):
    return torch.sigmoid(z)

# computes the derivative of the sigmoid function
def sigmoid_prime(z):
    return torch.sigmoid(z) * (1 - torch.sigmoid(z))