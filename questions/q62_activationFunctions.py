#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.2 (activation functions)
# File:         q62_activationFunctions
# Date:         10.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Answers to the questions at the end of subchapter 6.2 of the learning log (activation functions, script
activationFunctions.py). Short-answer and multiple-choice questions are answered in text; calculation questions are
computed step by step, so that every intermediate number can be checked.

Inputs:     none; run from the repository root: python -m questions.q62_activationFunctions
Outputs:    console report

References:
[1] X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," Proc.
    AISTATS, 2010.
[2] K. He, X. Zhang, S. Ren and J. Sun, "Delving deep into rectifiers: surpassing human-level performance on ImageNet
    classification," Proc. ICCV, 2015.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np


#######################################################################################################################
# Helpers
#######################################################################################################################
def head(txt):
    """
    This function prints a question header.
    Inputs:     1) txt:     question title
    Outputs:    none
    """
    print('\n' + '=' * 100)
    print(txt)
    print('=' * 100)


def silu(z):
    """
    SiLU activation z σ(z).
    Inputs:     1) z:   pre-activation
    Outputs:    1) f(z)
    """
    return z / (1.0 + np.exp(-z))


#######################################################################################################################
# Answers
#######################################################################################################################
def main():
    rng = np.random.default_rng(0)

    head('Q1 (short answer): the linear network predicts a constant')
    print('A linear network is a linear filter, θ̂_t = Σ_k w_k i_{t−k} + c. The current is symmetric (+i and −i')
    print('are equally likely) and θ depends on i², so θ is uncorrelated with every i_{t−k}: the least-squares')
    print('weights are w_k = 0 and only the constant c = E[θ] is left. The RMSE of a constant prediction c = E[θ] is the standard')
    print('deviation of θ. Check with the data generator of the script (τ = 20, i uniform in ±1 A, 64 x 200 steps):')
    a, tau, B, T = np.exp(-1.0 / 20.0), 20.0, 64, 200
    I = np.zeros((T, B))
    for b in range(B):
        t = 0
        while t < T:
            n = rng.integers(5, 30)
            I[t:t + n, b] = rng.uniform(-1.0, 1.0)
            t += n
    th = np.zeros((T, B))
    for t in range(1, T):
        th[t] = a * th[t - 1] + (1 - a) * I[t - 1] ** 2
    X = np.stack([np.concatenate([np.zeros(40), I[:, b]])[40 - k:40 - k + T] for b in range(B) for k in range(40)])
    X = X.reshape(B, 40, T).transpose(0, 2, 1).reshape(-1, 40)
    w = np.linalg.lstsq(np.hstack([X, np.ones((X.shape[0], 1))]), th.T.reshape(-1), rcond=None)[0]
    print('E[i²] = 1/3 = %.3f (uniform on ±1); mean of θ = %.3f K (smaller, because every sequence starts at θ = 0)'
          % (1 / 3, th.mean()))
    print('least-squares filter: max |w_k| = %.4f, c = %.3f K; std of θ = %.4f K' % (np.abs(w[:-1]).max(), w[-1],
                                                                                  th.std()))
    c = 0.264
    print('The trained network predicts c = %.3f K, the mean of its training sequences, which have 100 instead of'
          % c)
    print('200 steps and are therefore cooler on average. On the test data the RMSE is the spread plus this offset:')
    print('sqrt(std² + (E[θ] − c)²) = %.4f K (script: test RMSE 0.188 K).'
          % np.sqrt(th.std() ** 2 + (th.mean() - c) ** 2))

    head('Q2 (multiple choice): initialisation of a deep ReLU network')
    n, L = 64, 20
    print('Var(z_l) = n_in Var(W) E[a_{l−1}²], and for ReLU E[a²] = ½ Var(z) (half of the inputs are set to zero).')
    print('Constant variance needs n_in Var(W) ½ = 1, i.e. Var(W) = 2/n_in: answer (b) [2].')
    print('With (c), Var(W) = 2/(n_in + n_out) = 1/n = %.4f, the variance halves per layer and the standard'
          % (1 / n))
    print('deviation shrinks by 1/sqrt(2): after %d layers by (1/sqrt(2))^%d = %.1e (script: 5.6e-4; the first'
          % (L, L, 0.5 ** (L / 2)))
    print('layer receives a', end=' ')
    print('Gaussian input with zero mean, the later layers a rectified one, hence the small difference).')

    head('Q3 (calculation): vanishing gradient of the sigmoid stack')
    z = rng.normal(size=(1000, n))
    sd = []
    for _ in range(L):
        Wl = rng.uniform(-np.sqrt(3 / n), np.sqrt(3 / n), (n, n))
        zz = z @ Wl.T
        s = 1 / (1 + np.exp(-zz))
        sd.append(np.sqrt(np.mean((s * (1 - s)) ** 2)))
        z = s
    g = np.mean(sd[1:])
    print('The backpropagated signal is multiplied per layer by W^T (gain sqrt(n Var(W)) = 1 for Glorot with n_in =')
    print('n_out) and by f\'(z) ≤ 1/4. In the stack the pre-activations have a standard deviation of about 0.5 (the')
    print('activations have the mean 0.5), so the rms of f\' is g = %.3f, slightly below 1/4.' % g)
    print('Ratio of the gradient norms of layer 1 and layer 20: g^19 = %.1e; bound with f\' = 1/4: 0.25^19 = %.1e.'
          % (g ** 19, 0.25 ** 19))
    print('The weight gradient δ_l a_{l−1}^T also contains the activations: |a_0| (unit Gaussian input) is about')
    print('twice |a_19| (rms about 0.5), so the expected ratio is about %.1e. Script: 5.5e-13 / 0.24 = %.1e.'
          % (2 * g ** 19, 5.5e-13 / 0.24))

    head('Q4 (calculation): a parabola from two SiLU neurons, and from ReLU kinks')
    print('SiLU(z) + SiLU(−z) = z (σ(z) − σ(−z)) = z tanh(z/2) = z²/2 − z⁴/24 + ...')
    print('so [SiLU(s i) + SiLU(−s i)] 2/s² = i² (1 − (s i)²/12 + ...) → i² for small s.')
    s, i = 0.5, 1.0
    v = (silu(s * i) + silu(-s * i)) * 2 / s ** 2
    print('s = %.1f, i = %.0f A: %.4f instead of 1, relative error %.2f %% (series: (s i)²/12 = %.2f %%)'
          % (s, i, v, 100 * (1 - v), 100 * (s * i) ** 2 / 12))
    e = 1 - v
    h = np.sqrt(4 * e)
    print('Piecewise-linear interpolation of i² with spacing h has the max. error h²/4 (in the middle of a segment).')
    print('Same error %.4f: h = sqrt(4 e) = %.3f, i.e. 2/h = %.1f segments on [−1, 1], about %d ReLU kinks.'
          % (e, h, 2 / h, int(np.ceil(2 / h)) - 1))
    print('Two smooth neurons do the work of about %d rectifiers: this is why SiLU and GELU win on the Joule task.'
          % (int(np.ceil(2 / h)) - 1))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
