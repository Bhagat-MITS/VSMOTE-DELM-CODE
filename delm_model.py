import numpy as np
from hybrid_activation import hybrid_adaptive_activation

class DELM:
    """
    Double-layer Extreme Learning Machine with Hybrid Adaptive Activation.
    """
    def __init__(self, input_dim, h1=2048, h2=1024, lam=0.003, class_weight=2.8, random_state=None):
        self.h1 = h1
        self.h2 = h2
        self.lam = lam
        self.class_weight = class_weight
        rng = np.random.RandomState(random_state)
        self.W1 = rng.randn(input_dim, h1) * 0.01
        self.b1 = np.zeros(h1)
        self.W2 = rng.randn(h1, h2) * 0.01
        self.b2 = np.zeros(h2)
        self.beta_out = None

    def fit(self, X, y):
        # Class weighting
        count_0 = np.sum(y == 0)
        count_1 = np.sum(y == 1)
        rho = count_0 / (count_1 + 1e-8)
        class_weight = np.clip(rho, 1.0, 10.0)
        # Forward pass with hybrid activation
        H1 = hybrid_adaptive_activation(X @ self.W1 + self.b1, layer_idx=0)
        H2 = hybrid_adaptive_activation(H1 @ self.W2 + self.b2, layer_idx=1)
        # Weighted output weights
        w = np.ones(len(y))
        w[y == 1] = class_weight
        W_diag = np.diag(w)
        HT_H = H2.T @ W_diag @ H2 + self.lam * np.eye(self.h2)
        HT_y = H2.T @ W_diag @ y
        self.beta_out = np.linalg.solve(HT_H, HT_y)

    def predict(self, X):
        H1 = hybrid_adaptive_activation(X @ self.W1 + self.b1, layer_idx=0)
        H2 = hybrid_adaptive_activation(H1 @ self.W2 + self.b2, layer_idx=1)
        y_pred = H2 @ self.beta_out
        # Output: probabilities between 0 and 1 (sigmoid)
        from scipy.special import expit
        return expit(y_pred)