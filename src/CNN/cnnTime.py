#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Convolutional Neural Network (CNN) in time: causal, dilated convolutions on a thermal time series
# File:         cnnTime
# Date:         08.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.1
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Learning script for the temporal convolutional network [1, 2, 3] on the same time series task as dnnBasics.py and
lstmBasics.py (level A of the learning log): the temperature rise θ (K) of one thermal RC element under a power
profile P (W). The convolution runs along time, is causal (only past and present samples) and dilated (the gaps
between the kernel taps double from layer to layer), so the receptive field grows exponentially with the depth.
Written from scratch in NumPy (forward, backward, Adam). The script has five parts:

    1) Causal dilated convolution: receptive field and parameters per depth, compared with a dense window (MLP)
    2) Gradient check (analytic vs. central finite differences)
    3) Training of a CNN with L = 5 dilated layers (receptive field 63 samples) and its learned impulse response
    4) Depth sweep: test error vs. receptive field, compared with the truncation bound a^(R-1)
    5) Comparison with the MLP (window) and the LSTM (state) on the same test data
    M) Mission profile (mission.py): the trained models on the common loss profile, 0D output over time

Causal dilated convolution of layer l (dilation d_l = 2^(l-1), kernel K, zero input before t = 0):

    z_l[o, t] = Σ_c Σ_{k=0}^{K-1} w_l[o, c, k] · a_{l-1}[c, t − d_l (K − 1 − k)] + b_l[o]
    a_l = tanh(z_l) (hidden layers),   ŷ_t = w_o · a_L[:, t] + b_o (1x1 output convolution)

Receptive field of L layers: R = 1 + (K − 1)(2^L − 1) samples.

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py and dnnBasics.py in the same folder
Outputs:    console report, figure cnnTime.png next to this file

References:
[1] A. Waibel, T. Hanazawa, G. Hinton, K. Shikano and K. J. Lang, "Phoneme recognition using time-delay neural
    networks," IEEE Trans. Acoustics, Speech, and Signal Processing, vol. 37, no. 3, pp. 328-339, 1989.
[2] F. Yu and V. Koltun, "Multi-scale context aggregation by dilated convolutions," Proc. ICLR, 2016.
[3] Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition,"
    Proc. IEEE, vol. 86, no. 11, pp. 2278-2324, 1998.
[4] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," Proc. ICLR, 2015.

V1.0: 08.12.2026, Pascal Schirmer
- Initial version

V1.1: 09.12.2026, Pascal Schirmer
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
import src.Profile.mission as ms
from src.auxilary import rmse, adamStep, mseLoss, makeWindows
from src.physics import genThermal
from src.LSTM.lstmBasics import trainLstm, lstmForward
from src.DNN.dnnBasics import trainMlp, nParam, mlpForward


#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['L'] = 5                      # dilated layers, dilations 1, 2, 4, ..., 2^(L-1) (-)
setup['K'] = 3                      # kernel size (taps)
setup['C'] = 8                      # channels of the hidden layers (-)
setup['T'] = 100                    # training sequence length (samples), test: 2T
setup['B'] = 32                     # batch size (sequences)
setup['iter'] = 1500                # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-)
setup['tau'] = 20.0                 # thermal time constant of the toy task (samples)
setup['Rth'] = 1.0                  # thermal resistance of the toy task (K/W)
setup['Lsweep'] = [1, 2, 3, 4, 5, 6]    # depths of the sweep (-)
setup['W'] = 40                     # window of the MLP reference (samples), as dnnBasics.py
setup['hidden'] = [32, 32]          # hidden layers of the MLP reference (-)
setup['Hlstm'] = 16                 # hidden units of the LSTM reference (-)
setup['Wsweep'] = []                # not used here (keeps the dnnBasics settings complete)


#######################################################################################################################
# Causal dilated convolution (NumPy)
#######################################################################################################################
def causalIndex(T, K, d):
    """
    Index map of a causal dilated convolution: tap k of output step t reads input step G[t, k] = t − d(K − 1 − k).
    Negative indices point to the zero padding before t = 0 (index −1 after padding, see convForward).
    Inputs:     1) T:   sequence length (samples)
                2) K:   kernel size (taps)
                3) d:   dilation (samples)
    Outputs:    1) G:   index map into the left-padded sequence (T x K)
    """
    t = np.arange(T)[:, None]
    k = np.arange(K)[None, :]

    return t - d * (K - 1 - k) + d * (K - 1)                        # shift by the padding length d(K-1)


def convForward(X, W, b, d):
    """
    This function computes a causal dilated 1D convolution along time.
    Inputs:     1) X:       input (B x C_in x T)
                2) W:       kernels (C_out x C_in x K)
                3) b:       bias (C_out)
                4) d:       dilation (samples)
    Outputs:    1) Z:       output (B x C_out x T)
                2) cache:   patches and index map for the backward pass
    """
    Bn, Ci, T = X.shape
    Co, _, K = W.shape
    Xp = np.concatenate([np.zeros((Bn, Ci, d * (K - 1))), X], axis=2)   # zero input before the start (causal)
    G = causalIndex(T, K, d)
    cols = Xp[:, :, G].transpose(0, 2, 1, 3).reshape(Bn, T, Ci * K)
    Z = cols @ W.reshape(Co, Ci * K).T + b

    return Z.transpose(0, 2, 1), (cols, G, Xp.shape, d * (K - 1))


def convBackward(dZ, W, cache):
    """
    This function computes the gradients of the causal dilated convolution.
    Inputs:     1) dZ:      ∂L/∂Z (B x C_out x T)
                2) W:       kernels (C_out x C_in x K)
                3) cache:   from convForward
    Outputs:    1) dX:      ∂L/∂X (B x C_in x T)
                2) dW:      ∂L/∂W (C_out x C_in x K), summed over batch and time (weight sharing)
                3) db:      ∂L/∂b (C_out)
    """
    cols, G, shp, pad = cache
    Bn, Ci, Tp = shp
    Co, _, K = W.shape
    dZt = dZ.transpose(0, 2, 1)
    dW = np.einsum('bto,btk->ok', dZt, cols).reshape(Co, Ci, K)
    db = dZt.sum(axis=(0, 1))
    dcols = (dZt @ W.reshape(Co, Ci * K)).reshape(Bn, -1, Ci, K).transpose(0, 2, 1, 3)
    dXp = np.zeros(shp)
    for k in range(K):
        np.add.at(dXp, (slice(None), slice(None), G[:, k]), dcols[:, :, :, k])

    return dXp[:, :, pad:], dW, db


#######################################################################################################################
# Temporal CNN: L dilated tanh layers and a linear 1x1 output
#######################################################################################################################
def initTcn(L, C, K, rng):
    """
    This function initialises the temporal CNN (Glorot-uniform kernels, zero biases).
    Inputs:     1) L:       dilated layers (-)
                2) C:       channels (-)
                3) K:       kernel size (-)
                4) rng:     numpy random generator
    Outputs:    1) par:     dict with W1..WL (C x C_in x K), b1..bL, Wo (1 x C x 1), bo
    """
    par = {}
    for l in range(1, L + 1):
        ci = 1 if l == 1 else C
        s = np.sqrt(6.0 / ((ci + C) * K))
        par['W%d' % l] = rng.uniform(-s, s, (C, ci, K))
        par['b%d' % l] = np.zeros(C)
    s = np.sqrt(6.0 / (C + 1))
    par['Wo'] = rng.uniform(-s, s, (1, C, 1))
    par['bo'] = np.zeros(1)

    return par


def tcnForward(X, par):
    """
    Forward pass of the temporal CNN.
    Inputs:     1) X:       input (B x 1 x T)
                2) par:     weights (initTcn)
    Outputs:    1) Y:       output (B x 1 x T)
                2) store:   caches and activations for the backward pass
    """
    L = (len(par) - 2) // 2
    a, store = X, []
    for l in range(1, L + 1):
        z, c = convForward(a, par['W%d' % l], par['b%d' % l], 2 ** (l - 1))
        a = np.tanh(z)
        store.append((c, a))
    Y, co = convForward(a, par['Wo'], par['bo'], 1)

    return Y, (store, co)


def tcnBackward(dY, store, par):
    """
    Backward pass of the temporal CNN.
    Inputs:     1) dY:      ∂L/∂Y (B x 1 x T)
                2) store:   from tcnForward
                3) par:     weights (initTcn)
    Outputs:    1) grad:    dict of ∂L/∂(weights), same keys as par
    """
    layers, co = store
    L = len(layers)
    grad = {}
    da, grad['Wo'], grad['bo'] = convBackward(dY, par['Wo'], co)
    for l in range(L, 0, -1):
        c, a = layers[l - 1]
        da, grad['W%d' % l], grad['b%d' % l] = convBackward(da * (1.0 - a ** 2), par['W%d' % l], c)

    return grad


def receptive(L, K):
    """
    Receptive field of L causal layers with dilations 1, 2, ..., 2^(L-1).
    Inputs:     1) L, K:    layers, kernel size (-)
    Outputs:    1) R:       receptive field (samples)
    """
    return 1 + (K - 1) * (2 ** L - 1)


#######################################################################################################################
# Training
#######################################################################################################################
def trainTcn(L, setup, rng, Pte, Tte, verbose=False):
    """
    This function trains the temporal CNN on random RC sequences (Adam, clipping, cosine decay as lstmBasics.py).
    Inputs:     1) L:           dilated layers (-)
                2) setup:       settings
                3) rng:         numpy random generator
                4) Pte, Tte:    test power and temperature (T x B x 1)
                5) verbose:     print the progress
    Outputs:    1) par:         trained weights
                2) hist:        training RMSE per iteration (K)
                3) yTe:         test prediction (T x B x 1, K)
    """
    par = initTcn(L, setup['C'], setup['K'], rng)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    toNet = lambda A: A.transpose(1, 2, 0)                          # (T x B x 1) -> (B x 1 x T)
    hist = []
    for n in range(setup['iter']):
        P, theta = genThermal(setup['B'], setup['T'], setup['tau'], setup['Rth'], rng)
        Y, store = tcnForward(toNet(P), par)
        L2, dY = mseLoss(Y, toNet(theta))
        grad = tcnBackward(dY, store, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        hist.append(np.sqrt(L2))
        if verbose and (n % 250 == 0 or n == setup['iter'] - 1):
            yT = tcnForward(toNet(Pte), par)[0].transpose(2, 0, 1)
            print('iter %5d   train RMSE %.4f K   test RMSE %.4f K' % (n, np.sqrt(L2), rmse(yT, Tte)))
    yTe = tcnForward(toNet(Pte), par)[0].transpose(2, 0, 1)

    return par, np.array(hist), yTe


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    K, C = setup['K'], setup['C']
    a = np.exp(-1.0 / setup['tau'])
    Pte, Tte = genThermal(8, 2 * setup['T'], setup['tau'], setup['Rth'], rng)

    # ==============================================================================
    # 1) Receptive field and parameters
    # ==============================================================================
    print('=' * 100)
    print('1) Causal dilated convolution: receptive field R = 1 + (K-1)(2^L - 1), K = %d, C = %d channels' % (K, C))
    print('=' * 100)
    for L in setup['Lsweep']:
        nP = nParam(initTcn(L, C, K, rng))
        nM = receptive(L, K) * 32 + 32 + 32 * 32 + 32 + 33
        print('L = %d layers (dilations %-22s): R = %3d samples, CNN %4d parameters, MLP with W = R: %6d'
              % (L, str([2 ** i for i in range(L)]), receptive(L, K), nP, nM))
    print('The receptive field doubles with every layer, the number of weights grows only linearly.')

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check: backpropagation vs. central finite differences (L = 3, C = 3, B = 2, T = 12)')
    print('=' * 100)
    parC = initTcn(3, 3, K, rng)
    Xc, Yc = rng.normal(size=(2, 1, 12)), rng.normal(size=(2, 1, 12))
    Yp, store = tcnForward(Xc, parC)
    grad = tcnBackward(2.0 * (Yp - Yc) / Yc.size, store, parC)
    eps = 1e-6
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp = np.mean((tcnForward(Xc, parC)[0] - Yc) ** 2)
        parC[k][idx] = old - eps
        Lm = np.mean((tcnForward(Xc, parC)[0] - Yc) ** 2)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        print('%-3s entry %-10s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                      num, rel))

    # ==============================================================================
    # 3) Training with L layers
    # ==============================================================================
    L = setup['L']
    print('\n' + '=' * 100)
    print('3) Training: P (W) -> θ (K), L = %d layers, R = %d samples (%.1f τ), τ = %.0f samples'
          % (L, receptive(L, K), receptive(L, K) / setup['tau'], setup['tau']))
    print('=' * 100)
    t0 = time.time()
    parT, histT, yT = trainTcn(L, setup, rng, Pte, Tte, verbose=True)
    print('Training time: %.1f s, parameters: %d' % (time.time() - t0, nParam(parT)))
    print('Test (T = %d): RMSE %.4f K, max error %.4f K' % (2 * setup['T'], rmse(yT, Tte), np.max(np.abs(yT - Tte))))
    nI = 120
    imp = np.zeros((2, 1, nI))
    imp[0, 0, 0] = 0.5                                              # impulse of 0.5 W at t = 0 on a zero background
    Yi = tcnForward(imp, parT)[0]
    hNet = (Yi[0, 0] - Yi[1, 0]) / 0.5                              # response per watt, minus the zero-input offset
    hEx = np.r_[0.0, (1 - a) * a ** np.arange(nI - 1) * setup['Rth']]
    print('Impulse response (K/W) at t = 1, 10, 20, 40, 62, 64: network %s, exact %s'
          % (np.array2string(hNet[[1, 10, 20, 40, 62, 64]], precision=4),
             np.array2string(hEx[[1, 10, 20, 40, 62, 64]], precision=4)))
    print('Beyond the receptive field (t >= %d) the network response is exactly zero: it is a learned FIR filter.'
          % receptive(L, K))

    # ==============================================================================
    # 4) Depth sweep
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Depth sweep: test RMSE vs. receptive field R (lost share of the impulse response a^(R-1))')
    print('=' * 100)
    sweep = {'R': [], 'rmse': [], 'bound': [], 'nP': []}
    for Ls in setup['Lsweep']:
        par, _, yS = trainTcn(Ls, setup, rng, Pte, Tte)
        R = receptive(Ls, K)
        for k, v in zip(['R', 'rmse', 'bound', 'nP'], [R, rmse(yS, Tte), a ** (R - 1), nParam(par)]):
            sweep[k].append(v)
        print('L = %d: R = %3d (%.2f τ), %4d parameters, test RMSE %.4f K, lost share a^(R-1) = %.3f'
              % (Ls, R, R / setup['tau'], nParam(par), sweep['rmse'][-1], sweep['bound'][-1]))

    # ==============================================================================
    # 5) Comparison with MLP and LSTM
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Comparison on the same test data: MLP (window W = %d), CNN (L = %d), LSTM (H = %d)'
          % (setup['W'], L, setup['Hlstm']))
    print('=' * 100)
    parM, histM, yM = trainMlp(setup['W'], setup, rng, Pte, Tte)
    parL, histL, yL = trainLstm(setup, rng, Pte)
    print('%-26s %10s %14s %14s %18s' % ('model', 'parameters', 'test RMSE (K)', 'max error (K)', 'memory'))
    for name, par, y, mem in [('MLP, W = %d' % setup['W'], parM, yM, '%d samples' % setup['W']),
                              ('CNN, L = %d, K = %d' % (L, K), parT, yT, '%d samples' % receptive(L, K)),
                              ('LSTM, H = %d' % setup['Hlstm'], parL, yL, 'unbounded (state)')]:
        print('%-26s %10d %14.4f %14.4f %18s' % (name, nParam(par), rmse(y, Tte), np.max(np.abs(y - Tte)), mem))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, R_th = 1 K/W, normalised rise = θ / (R_th P_max)' % ms.T)
    print('=' * 100)
    Pm = np.append(ms.profile(), 0.0)[:, None, None]                # (T+1) x 1 x 1, θ_k responds to P_0..P_(k-1)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    preds = {'CNN (TCN), L = %d' % L: tcnForward(Pm.transpose(1, 2, 0), parT)[0].ravel() / setup['Rth'],
             'LSTM, H = %d' % setup['Hlstm']: lstmForward(Pm, parL)[0].ravel() / setup['Rth'],
             'MLP, W = %d' % setup['W']: mlpForward(makeWindows(Pm, setup['W']), parM)[0].ravel() / setup['Rth']}
    ms.report(y0, preds)
    ms.save('cnnTime', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('cnnTime', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    ax[0].semilogy(histM, color='#c9d3dd', label='MLP, W = %d' % setup['W'])
    ax[0].semilogy(histT, color='#7a9cc6', label='CNN, L = %d' % L)
    ax[0].semilogy(histL, color='#1f3b73', label='LSTM, H = %d' % setup['Hlstm'])
    ax[0].set_xlabel('iteration (-)')
    ax[0].set_ylabel('train RMSE (K)')
    ax[0].set_title('Training')
    ax[0].legend(fontsize=8)
    ax[1].loglog(sweep['R'], sweep['rmse'], 'o-', color='#7a9cc6', label='CNN (dilated)')
    ax[1].loglog(sweep['R'], sweep['bound'], ':', color='grey', label='lost share $a^{R-1}$ (K at 1 W)')
    ax[1].axhline(rmse(yL, Tte), color='#b3261e', lw=1, label='LSTM')
    ax[1].axvline(setup['tau'], color='k', lw=0.5, ls=':')
    ax[1].set_xticks(sweep['R'])
    ax[1].set_xticklabels([str(r) for r in sweep['R']])
    ax[1].minorticks_off()
    ax[1].set_xlabel('receptive field R (samples), dotted: τ')
    ax[1].set_ylabel('test RMSE (K)')
    ax[1].set_title('Depth sweep')
    ax[1].legend(fontsize=8)
    ax[2].plot(hEx[:100], color='#7a9cc6', lw=2, label='exact $h_k$')
    ax[2].plot(hNet[:100], '--', color='#1f3b73', label='CNN, L = %d' % L)
    ax[2].axvline(receptive(L, K), color='k', lw=0.5, ls=':')
    ax[2].set_xlabel('lag k (samples), dotted: R')
    ax[2].set_ylabel('impulse response (K/W)')
    ax[2].set_title('Learned impulse response')
    ax[2].legend(fontsize=8)
    ax2 = ax[3].twinx()
    ax2.step(range(2 * setup['T']), Pte[:, 0, 0], where='post', color='grey', alpha=0.5)
    ax2.set_ylabel('P (W)')
    ax[3].plot(Tte[:, 0, 0], color='#7a9cc6', lw=2, label='RC reference θ')
    ax[3].plot(yT[:, 0, 0], '--', color='#1f3b73', label='CNN, L = %d' % L)
    ax[3].set_xlabel('time (samples)')
    ax[3].set_ylabel('θ (K)')
    ax[3].set_title('Test sequence')
    ax[3].legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/cnnTime.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
