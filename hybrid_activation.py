import numpy as np
from scipy.special import expit

def swish(x):
    return x * expit(x)

def mish(x):
    return x * np.tanh(np.log1p(np.exp(x)))

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * np.power(x, 3))))

def hybrid_adaptive_activation(x, layer_idx):
    """
    Adaptive hybrid activation: weighted combination of GELU, Swish, Mish.
    Weights vary per layer.
    """
    alpha = 0.5 + 0.1 * layer_idx
    beta = 1.0 - alpha
    gamma = 0.25
    return alpha * gelu(x) + beta * swish(x) + gamma * mish(x)