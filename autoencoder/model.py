"""Autoencoder: a neural network that learns to compress its own input.

The encoder squeezes the input through a small "code" layer and the decoder
rebuilds the input from it. To rebuild well, the code must capture what
matters. It is like PCA, but the ReLU layers let it follow curves.
Layers: input -> hidden -> code -> hidden -> output. Trained with Adam.
Scale the features first.
"""

import numpy as np


class Autoencoder:
    def __init__(
        self,
        code_size=8,
        hidden=64,
        learning_rate=0.001,
        epochs=100,
        batch_size=64,
        seed=0,
    ):
        self.code_size = code_size
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def _run_layers(self, A, first, last):
        """Pass A through some layers and return the output of each."""
        outputs = [A]
        for i in range(first, last):
            A = A @ self.weights[i] + self.biases[i]
            if i in (0, 2):  # hidden layers use ReLU; code and output are linear
                A = np.maximum(0, A)
            outputs.append(A)
        return outputs

    def _gradients(self, X):
        outputs = self._run_layers(X, 0, 4)
        weight_grads, bias_grads = [None] * 4, [None] * 4
        delta = 2 * (outputs[-1] - X) / X.size
        for i in reversed(range(4)):
            if i in (0, 2):
                delta = delta * (outputs[i + 1] > 0)
            weight_grads[i] = outputs[i].T @ delta
            bias_grads[i] = delta.sum(axis=0)
            delta = delta @ self.weights[i].T
        return weight_grads + bias_grads

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        n_features = X.shape[1]
        sizes = [n_features, self.hidden, self.code_size, self.hidden, n_features]
        self.weights = [
            rng.normal(0, np.sqrt(2 / (a + b)), (a, b))
            for a, b in zip(sizes, sizes[1:])
        ]
        self.biases = [np.zeros(size) for size in sizes[1:]]

        params = self.weights + self.biases
        means = [np.zeros_like(p) for p in params]
        squares = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                step += 1
                grads = self._gradients(X[order[start : start + self.batch_size]])
                # Adam: running averages give every parameter its own step size.
                for p, g, m, s in zip(params, grads, means, squares):
                    m += 0.1 * (g - m)
                    s += 0.001 * (g**2 - s)
                    m_hat = m / (1 - 0.9**step)
                    s_hat = s / (1 - 0.999**step)
                    p -= self.learning_rate * m_hat / (np.sqrt(s_hat) + 1e-8)
        return self

    def transform(self, X):
        """Encode: compress X to code_size numbers per row."""
        return self._run_layers(X, 0, 2)[-1]

    def inverse_transform(self, code):
        """Decode: rebuild the input from its code."""
        return self._run_layers(code, 2, 4)[-1]
