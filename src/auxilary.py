#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Feedforward Deep Neural Network (DNN, multilayer perceptron) on time series
# File:         auxilary.py
# Date:         08.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.2
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This file contains auxiliary functions for the AI-Learning project.
"""

#######################################################################################################################
# Imports
#######################################################################################################################
import numpy as np


#######################################################################################################################
# Activations
#######################################################################################################################
def sigmoid(z):
    """
    Logistic function σ(z) = 1/(1 + e^{-z}), values in (0, 1): a 'soft switch' for the gates.
    Inputs:     1) z:   pre-activation (any shape)
    Outputs:    1) σ(z) (same shape)
    """
    return 1.0 / (1.0 + np.exp(-z))


#######################################################################################################################
# Loss Functions
#######################################################################################################################
def rmse(y, yt):
    """
    Root mean squared error (K).
    Inputs:     1) y, yt:   prediction and target (same shape, K)
    Outputs:    1) RMSE (K)
    """
    return float(np.sqrt(np.mean((y - yt) ** 2)))


def mseLoss(Y, Yt):
    """
    Mean squared error L = mean((ŷ − y)²) and its derivative ∂L/∂ŷ.
    Inputs:     1) Y:   prediction (T x B x 1)
                2) Yt:  target (T x B x 1)
    Outputs:    1) L:   loss (-)
                2) dY:  ∂L/∂ŷ (T x B x 1)
    """
    e = Y - Yt

    return np.mean(e ** 2), 2.0 * e / e.size


#######################################################################################################################
# Training Auxilary Functions
#######################################################################################################################
def adamStep(par, grad, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """
    One Adam update [5] in place.
    Inputs:     1) par, grad:   weights and gradients (dicts)
                2) state:       moments m, v and step counter n (dict)
                3) lr:          learning rate (-)
    Outputs:    none (par and state are updated)
    """
    state['n'] += 1
    for k in par:
        state['m'][k] = beta1 * state['m'][k] + (1 - beta1) * grad[k]
        state['v'][k] = beta2 * state['v'][k] + (1 - beta2) * grad[k] ** 2
        mHat = state['m'][k] / (1 - beta1 ** state['n'])
        vHat = state['v'][k] / (1 - beta2 ** state['n'])
        par[k] -= lr * mHat / (np.sqrt(vHat) + eps)


#######################################################################################################################
# Sliding window
#######################################################################################################################
def makeWindows(P, W):
    """
    This function turns sequences into sliding windows x_t = [P_t, P_{t-1}, ..., P_{t-W+1}]. Before the start the
    power is zero (P_t = 0 for t < 0), consistent with θ_0 = 0.
    Inputs:     1) P:   power (T x B x 1, W)
                2) W:   window length (samples)
    Outputs:    1) X:   windows ((T·B) x W), row index t·B + b
    """
    T, B, _ = P.shape
    Pp = np.concatenate([np.zeros((W - 1, B)), P[:, :, 0]], axis=0)        # zero padding in the past
    X = np.stack([Pp[W - 1 - k:W - 1 - k + T] for k in range(W)], axis=-1)  # (T x B x W), column k = lag k

    return X.reshape(T * B, W)


