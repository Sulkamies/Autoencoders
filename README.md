This repository contains two self-built implementations of single-hidden-layer sparse autoencoders utilizing different sparsity-inducing penalties. They are designed for learning a better representation for the MNIST handwritten digit dataset (encoded in the hidden-layer activations of the autoencoders).

"network_sparse_autoencoder.py" utilizes a basic L1 activation sparsity penalty, which penalizes activations of hidden-layer neurons, inducing sparsity. The model is trained with mini-batch SGD.

"network_sparse_autoencoder_KL.py" utilizes a Bernoulli KL divergence sparsity penalty, which penalizes the deviation of the mean of the activations of a neuron over the whole dataset from the p parameter, summed over the hidden layer. The model is trained with a hybrid of mini-batch SGD and full-batch GD: the reconstruction gradient is evaluated mini-batch-wise, while the KL sparsity gradient is computed for the entire dataset for each mini-batch.

Everything here except for the data-fetching algorithm is self-implemented. The goal of these experiments was to learn different implementations of sparse autoencoders and to see if the learnt representations would improve the performance of supervised training algorithms for classification of the digits, possibly with random noise added to the data.
