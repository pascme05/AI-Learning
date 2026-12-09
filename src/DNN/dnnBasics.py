#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Feedforward Deep Neural Network (DNN, multilayer perceptron) on time series
# File:         dnnBasics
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
Learning script for the feedforward deep neural network (multilayer perceptron, MLP) [1, 2] on the same time series
task as lstmBasics.py: the temperature rise θ (K) of one thermal RC element under a power profile P (W). A DNN has
no state, so it only sees a sliding window of the last W inputs. The script writes the network from scratch in NumPy
(forward pass, backpropagation, Adam). The comparison with the LSTM is made in lstmBasics.py. It has four parts:

    1) Forward pass of a small MLP with printed shapes and values
    2) Gradient check: analytic backpropagation vs. central finite differences
    3) Training: MLP with window W on the RC task, tested on sequences of twice the training length
    4) Window sweep: test error vs. window length W for the MLP and for linear least squares (FIR filter), compared
       with the truncation bound of the window
    M) Mission profile (mission.py): the trained models on the common loss profile, 0D output over time

Network (L hidden layers, tanh), input window x_t = [P_t, P_{t-1}, ..., P_{t-W+1}] ∈ R^W:

    a_0 = x_t
    a_l = tanh(W_l a_{l-1} + b_l),     l = 1..L         (hidden layers)
    ŷ_t = w_o a_L + b_o                                 (linear output, regression)

Backpropagation (δ_l = ∂L/∂(W_l a_{l-1} + b_l)):

    δ_L+1 = ∂L/∂ŷ,   δ_l = (W_{l+1}^T δ_{l+1}) ⊙ (1 − a_l²),   ∂L/∂W_l = δ_l a_{l-1}^T,   ∂L/∂b_l = δ_l

The exact answer of the RC task is a linear filter with exponentially decaying weights, θ_t = Σ_k (1−a) a^(k−1)
R_th P_{t−k}, a = exp(−1/τ). A window of W samples cuts this sum: the weights beyond the window, a^(W−1) of the total,
are lost whatever the network. A recurrent state removes this limit (lstmBasics.py).

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py must be in the same folder (data, Adam)
Outputs:    console report, figure dnnBasics.png next to this file

References:
[1] D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors," Nature,
    vol. 323, pp. 533-536, 1986.
[2] K. Hornik, M. Stinchcombe and H. White, "Multilayer feedforward networks are universal approximators," Neural
    Networks, vol. 2, no. 5, pp. 359-366, 1989.
[3] X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," Proc.
    AISTATS, PMLR vol. 9, pp. 249-256, 2010.
[4] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," Proc. ICLR, 2015.
[5] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.

V1.0: 08.12.2026, Pascal Schirmer
- Initial version
V1.1: 08.12.2026, Pascal Schirmer
- LSTM comparison and trainLstm moved to lstmBasics.py

V1.2: 09.12.2026, Pascal Schirmer
- Mission profile test (mission.py): the same loss profile for all models, unified result figure
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# External
# ==============================================================================
import os
import time
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# Internal
# ==============================================================================
from src.Profile import mission as ms
from src.physics import genThermal
from src.auxilary import makeWindows, rmse, mseLoss, adamStep


#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 42                      # random seed (-)
setup['W'] = 40                         # input window of the MLP (samples), 2τ
setup['hidden'] = [32, 32]              # neurons per hidden layer (-)
setup['T'] = 100                        # training sequence length (samples), test: 2T
setup['B'] = 32                         # batch size (sequences)
setup['iter'] = 1500                    # training iterations (-)
setup['lr'] = 1e-2                      # learning rate of Adam (-)
setup['tau'] = 20.0                     # thermal time constant of the toy task (samples)
setup['Rth'] = 1.0                      # thermal resistance of the toy task (K/W)
setup['Wsweep'] = [5, 10, 20, 40, 80]   # window lengths of the sweep (samples)


#######################################################################################################################
# MLP (NumPy)
#######################################################################################################################
def initMlp(sizes, rng):
    """
    This function initialises the weights of an MLP with Glorot-uniform weights [3] and zero biases.
    Inputs:     1) sizes:   layer sizes [D, H_1, ..., H_L, 1] (-)
                2) rng:     numpy random generator
    Outputs:    1) par:     dict with W1, b1, ..., W(L+1), b(L+1)
    """
    par = {}
    for l in range(1, len(sizes)):
        s = np.sqrt(6.0 / (sizes[l - 1] + sizes[l]))                # keeps the variance of a_l about constant [3]
        par['W%d' % l] = rng.uniform(-s, s, (sizes[l], sizes[l - 1]))
        par['b%d' % l] = np.zeros(sizes[l])

    return par


def mlpForward(X, par):
    """
    This function computes the forward pass of the MLP (tanh hidden layers, linear output).
    Inputs:     1) X:       input (N x D)
                2) par:     weights (initMlp)
    Outputs:    1) y:       prediction (N x 1)
                2) acts:    activations a_0 ... a_L for the backward pass
    """
    nL = len(par) // 2
    acts = [X]
    a = X
    for l in range(1, nL):
        a = np.tanh(a @ par['W%d' % l].T + par['b%d' % l])
        acts.append(a)
    y = a @ par['W%d' % nL].T + par['b%d' % nL]

    return y, acts


def mlpBackward(dY, acts, par):
    """
    This function computes the gradients by backpropagation [1].
    Inputs:     1) dY:      ∂L/∂ŷ (N x 1)
                2) acts:    activations of mlpForward
                3) par:     weights (initMlp)
    Outputs:    1) grad:    dict of ∂L/∂(weights), same keys and shapes as par
    """
    nL = len(par) // 2
    grad = {}
    delta = dY                                                      # δ of the linear output layer
    for l in range(nL, 0, -1):
        grad['W%d' % l] = delta.T @ acts[l - 1]                     # ∂L/∂W_l = δ_l a_{l-1}^T (summed over samples)
        grad['b%d' % l] = delta.sum(axis=0)
        if l > 1:
            delta = (delta @ par['W%d' % l]) * (1.0 - acts[l - 1] ** 2)   # δ_{l-1} = (W_l^T δ_l) ⊙ tanh'

    return grad


def nParam(par):
    """
    Number of trainable parameters of a weight dict.
    Inputs:     1) par: weights (dict)
    Outputs:    1) n:   number of parameters (-)
    """
    return int(sum(v.size for v in par.values()))


#######################################################################################################################
# Training loops
#######################################################################################################################
def trainMlp(W, setup, rng, Pte, Tte, verbose=False):
    """
    This function trains an MLP with window W on random RC sequences (Adam, clipping, cosine decay as lstmBasics.py).
    Inputs:     1) W:           window length (samples)
                2) setup:       settings
                3) rng:         numpy random generator
                4) Pte, Tte:    test power and temperature (T x B x 1)
                5) verbose:     print the progress
    Outputs:    1) par:         trained weights
                2) hist:        training RMSE per iteration (K)
                3) yTe:         test prediction (T x B x 1, K)
    """
    par = initMlp([W] + setup['hidden'] + [1], rng)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    Xte = makeWindows(Pte, W)
    hist = []
    for n in range(setup['iter']):
        P, theta = genThermal(setup['B'], setup['T'], setup['tau'], setup['Rth'], rng)
        X, Y = makeWindows(P, W), theta.reshape(-1, 1)
        Yp, acts = mlpForward(X, par)
        L, dY = mseLoss(Yp, Y)
        grad = mlpBackward(dY, acts, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:                                                # gradient clipping (norm 1)
            grad = {k: v / gn for k, v in grad.items()}
        lr = setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter']))   # cosine decay of the step size
        adamStep(par, grad, state, lr)
        hist.append(np.sqrt(L))
        if verbose and (n % 250 == 0 or n == setup['iter'] - 1):
            Lte, _ = mseLoss(mlpForward(Xte, par)[0], Tte.reshape(-1, 1))
            print('iter %5d   train RMSE %.4f K   test RMSE %.4f K' % (n, np.sqrt(L), np.sqrt(Lte)))
    yTe = mlpForward(Xte, par)[0].reshape(Tte.shape)

    return par, np.array(hist), yTe


def fitLinear(W, setup, rng, Pte):
    """
    This function fits a linear FIR filter θ_t = Σ_k w_k P_{t-k} + c with window W by least squares: the best any
    model can do with this window if the map is linear (as for the RC element).
    Inputs:     1) W:       window length (samples)
                2) setup:   settings
                3) rng:     numpy random generator
                4) Pte:     test power (T x B x 1, W)
    Outputs:    1) w:       filter weights and offset (W + 1)
                2) yTe:     test prediction (T x B x 1, K)
    """
    P, theta = genThermal(10 * setup['B'], setup['T'], setup['tau'], setup['Rth'], rng)
    X = np.hstack([makeWindows(P, W), np.ones((P.size, 1))])
    w = np.linalg.lstsq(X, theta.reshape(-1), rcond=None)[0]
    Xte = np.hstack([makeWindows(Pte, W), np.ones((Pte.size, 1))])

    return w, (Xte @ w).reshape(Pte.shape)


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    a = np.exp(-1.0 / setup['tau'])
    Pte, Tte = genThermal(8, 2 * setup['T'], setup['tau'], setup['Rth'], rng)   # test: twice as long, fixed

    # ==============================================================================
    # 1) Forward pass of a small MLP
    # ==============================================================================
    print('=' * 100)
    print('1) Forward pass of a small MLP (window W = 4, hidden [3], one sample)')
    print('=' * 100)
    par = initMlp([4, 3, 1], rng)
    x = np.array([[1.0, 1.0, 0.0, 0.0]])                            # power switched on one sample ago
    y, acts = mlpForward(x, par)
    print('Shapes: W1 %s, b1 %s, W2 %s, b2 %s' % (par['W1'].shape, par['b1'].shape, par['W2'].shape,
                                                  par['b2'].shape))
    print('%-28s %s' % ('a_0 = x (window, newest first)', np.array2string(x[0], precision=3)))
    print('%-28s %s' % ('z_1 = W1 a_0 + b1', np.array2string((x @ par['W1'].T + par['b1'])[0], precision=3)))
    print('%-28s %s' % ('a_1 = tanh(z_1)', np.array2string(acts[1][0], precision=3)))
    print('%-28s %s' % ('ŷ = W2 a_1 + b2', np.array2string(y[0], precision=3)))

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check: backpropagation vs. central finite differences (W = 5, hidden [4, 4], N = 6)')
    print('=' * 100)
    parC = initMlp([5, 4, 4, 1], rng)
    Xc, Yc = rng.normal(size=(6, 5)), rng.normal(size=(6, 1))
    Yp, acts = mlpForward(Xc, parC)
    _, dY = mseLoss(Yp, Yc)
    grad = mlpBackward(dY, acts, parC)
    eps = 1e-6
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)      # one random entry per weight
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp, _ = mseLoss(mlpForward(Xc, parC)[0], Yc)
        parC[k][idx] = old - eps
        Lm, _ = mseLoss(mlpForward(Xc, parC)[0], Yc)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        print('%-3s entry %-8s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                    num, rel))
    print('A relative error below about 1e-6 confirms the backward pass.')

    # ==============================================================================
    # 3) Training of the MLP with window W
    # ==============================================================================
    W = setup['W']
    print('\n' + '=' * 100)
    print('3) Training: window of P (W) -> θ (K), W = %d samples, hidden %s, τ = %.0f samples'
          % (W, setup['hidden'], setup['tau']))
    print('=' * 100)
    t0 = time.time()
    parM, histM, yM = trainMlp(W, setup, rng, Pte, Tte, verbose=True)
    print('Training time: %.1f s, parameters: %d' % (time.time() - t0, nParam(parM)))
    print('Test (T = %d): RMSE %.4f K, max error %.4f K' % (2 * setup['T'], rmse(yM, Tte), np.max(np.abs(yM - Tte))))

    # ==============================================================================
    # 4) Window sweep
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Window sweep: test RMSE vs. window W (truncation bound a^(W-1) R_th P_max, a = exp(-1/τ) = %.3f)' % a)
    print('=' * 100)
    sweep = {'W': [], 'mlp': [], 'lin': [], 'bound': []}
    for Ws in setup['Wsweep']:
        _, _, yS = trainMlp(Ws, setup, rng, Pte, Tte)
        _, yL = fitLinear(Ws, setup, rng, Pte)
        bound = a ** (Ws - 1) * setup['Rth'] * 1.0
        for k, v in zip(['W', 'mlp', 'lin', 'bound'], [Ws, rmse(yS, Tte), rmse(yL, Tte), bound]):
            sweep[k].append(v)
        print('W = %3d (%.2f τ):  MLP RMSE %.4f K   linear LS RMSE %.4f K   lost weight a^(W-1) = %.3f'
              % (Ws, Ws / setup['tau'], sweep['mlp'][-1], sweep['lin'][-1], bound))
    print('Short windows fail for every model (the lost weight is not in the input); with longer windows the MLP')
    print('approaches the best linear filter, at the price of W inputs per prediction.')

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, R_th = 1 K/W, normalised rise = θ / (R_th P_max)' % ms.T)
    print('=' * 100)
    Pm = np.append(ms.profile(), 0.0)[:, None, None]                # (T+1) x 1 x 1, θ_k responds to P_0..P_(k-1)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    preds = {'MLP, W = %d' % W: mlpForward(makeWindows(Pm, W), parM)[0].ravel() / setup['Rth']}
    ms.report(y0, preds)
    ms.save('dnnBasics', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('dnnBasics', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(histM, color='#7a9cc6', label='MLP, W = %d' % W)
    ax[0].set_xlabel('iteration (-)')
    ax[0].set_ylabel('train RMSE (K)')
    ax[0].set_title('Training')
    ax[0].legend()
    ax[1].loglog(sweep['W'], sweep['mlp'], 'o-', color='#7a9cc6', label='MLP')
    ax[1].loglog(sweep['W'], sweep['lin'], 's--', color='#1f3b73', label='linear LS (FIR)')
    ax[1].loglog(sweep['W'], sweep['bound'], ':', color='grey', label='lost weight $a^{W-1}$ (K at 1 W)')
    ax[1].axvline(setup['tau'], color='k', lw=0.5, ls=':')
    ax[1].set_xticks(sweep['W'])
    ax[1].set_xticklabels([str(w) for w in sweep['W']])
    ax[1].minorticks_off()
    ax[1].set_xlabel('window W (samples), dotted: τ')
    ax[1].set_ylabel('test RMSE (K)')
    ax[1].set_title('Window sweep')
    ax[1].legend(fontsize=8)
    _, yShort = fitLinear(setup['Wsweep'][1], setup, rng, Pte)
    ax2 = ax[2].twinx()
    ax2.step(range(2 * setup['T']), Pte[:, 0, 0], where='post', color='grey', alpha=0.5)
    ax2.set_ylabel('P (W)')
    ax[2].plot(Tte[:, 0, 0], color='#7a9cc6', lw=2, label='RC reference θ')
    ax[2].plot(yShort[:, 0, 0], ':', color='#b3261e', label='linear, W = %d' % setup['Wsweep'][1])
    ax[2].plot(yM[:, 0, 0], '--', color='#1f3b73', label='MLP, W = %d' % W)
    ax[2].set_xlabel('time (samples)')
    ax[2].set_ylabel('θ (K)')
    ax[2].set_title('Test sequence')
    ax[2].legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/dnnBasics.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
