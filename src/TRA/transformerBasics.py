#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Transformer: self-attention on a thermal time series
# File:         transformerBasics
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
Learning script for the Transformer [1] (level B of the learning log): one causal Transformer block written from
scratch in NumPy (embedding, layer normalisation, multi-head self-attention, feed-forward network, residual
connections; forward pass, backpropagation, Adam). Every time step is one token. The task is the temperature of one
chip of the reference plate (copper spreader on a cold plate, 32 x 32 cells) under its loss P(t): a Foster network with
many time constants, computed exactly from the thermal modes of the plate. Five parts:

    1) Scaled dot-product attention by hand: 5 tokens, causal mask, attention weights
    2) Gradient check of the whole block (backpropagation vs. central finite differences)
    3) Task: impulse response and Foster time constants of the chip temperature (exact, from the plate modes)
    4) Training: Transformer with sinusoidal positions [1], Transformer with a relative position bias [2, 3] and a
       local attention window, and the LSTM of lstmBasics.py; test on sequences of the training length and of twice
       the training length. Before t = 0 the Transformer sees 'pad' tokens with P = 0 (the plate at rest), because the
       softmax returns a weighted mean and needs a full window to represent a weighted sum
    5) What attention learns: mean attention weight over the lag vs. the impulse response of the plate
    M) Mission profile (mission.py): the trained models on the common loss profile of the chip, 0D output over time

Transformer block (pre-layer normalisation [4], H heads of size d_k = d/H, causal mask M):

    E   = x w_e + b_e (+ PE)                             (token embedding, d channels)
    Q, K, V = LN_1(E) W_q, LN_1(E) W_k, LN_1(E) W_v
    A_h = softmax(Q_h K_h^T / sqrt(d_k) + M + B_h)       (B_h: bias per lag, M: causal (window) mask)
    X_1 = E + concat_h(A_h V_h) W_o + b_o                (attention + residual)
    X_2 = X_1 + relu(LN_2(X_1) W_1 + b_1) W_2 + b_2      (feed-forward network + residual)
    θ̂   = θ_ref (X_2 w_y + b_y)                          (linear read-out per token)

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py, dnnBasics.py and cnnSpace2D.py in the
            same folder
Outputs:    console report, figure transformerBasics.png next to this file

References:
[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser and I. Polosukhin, "Attention is
    all you need," Advances in Neural Information Processing Systems, vol. 30, pp. 5998-6008, 2017.
[2] P. Shaw, J. Uszkoreit and A. Vaswani, "Self-attention with relative position representations," Proc. NAACL-HLT,
    pp. 464-468, 2018.
[3] C. Raffel et al., "Exploring the limits of transfer learning with a unified text-to-text transformer," Journal of
    Machine Learning Research, vol. 21, no. 140, pp. 1-67, 2020.
[4] R. Xiong et al., "On layer normalization in the transformer architecture," Proc. ICML, pp. 10524-10533, 2020.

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
from src.auxilary import rmse, adamStep
from src.physics import lap1D
from src.LSTM.lstmBasics import initLstm, lstmForward, lstmBackward
from src.DNN.dnnBasics import nParam


#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['N'] = 32                     # cells per side of the reference plate (-)
setup['Fo'] = 0.25                  # Fourier number per step κΔt/Δx² (-), reference plate
setup['beta'] = 0.05                # cooling per step Δt h/(ρ c d), τ_c = 20 steps (-), reference plate
setup['sMax'] = 0.05                # heating per step of the chip cells at P = 1 (K)
setup['chip'] = (14, 18, 8, 12)     # chip cells (y0, y1, x0, x1): 4 x 4 cells = 16 x 16 mm, off centre
setup['T'] = 100                    # training sequence length (tokens = steps)
setup['Tte'] = 200                  # long test sequences (twice the training length)
setup['d'] = 16                     # model width (embedding channels) (-)
setup['heads'] = 2                  # attention heads (-)
setup['dff'] = 32                   # hidden width of the feed-forward network (-)
setup['pad'] = 50                   # zero-loss tokens before t = 0 (plate at rest), seen by the Transformer only (-)
setup['Lmax'] = 50                  # attention window of the relative-bias Transformer = number of learned lag biases (-)
setup['Hlstm'] = 16                 # hidden units of the LSTM reference (-)
setup['B'] = 16                     # batch size (sequences)
setup['iter'] = 2000                # training iterations (-)
setup['lr'] = 3e-3                  # learning rate of Adam (-)


#######################################################################################################################
# Data: chip temperature of the reference plate (Foster network from the plate modes)
#######################################################################################################################
def chipResponse(setup, K):
    """
    This function computes the exact impulse response of the mean chip temperature of the reference plate for a
    loss P = 1 during one step, and its Foster representation (one term per plate mode).
    Inputs:     1) setup:   settings
                2) K:       number of steps of the impulse response (-)
    Outputs:    1) h:       impulse response h_k, k = 1..K (K per unit loss and step)
                2) Rm:      Foster weights per mode, h_k = Σ_m Rm e^(λ_m (k-1)) (K)
                3) tau:     time constants of the modes -1/λ_m (steps)
    """
    N = setup['N']
    mu, V = np.linalg.eigh(lap1D(N))
    lam = (setup['Fo'] * (mu[:, None] + mu[None, :]) - setup['beta']).ravel()
    y0, y1, x0, x1 = setup['chip']
    mask = np.zeros((N, N))
    mask[y0:y1, x0:x1] = 1.0
    sh = (V.T @ (setup['sMax'] * mask) @ V).ravel()                 # source in modal coordinates
    ch = (V.T @ (mask / mask.sum()) @ V).ravel()                    # chip mean in modal coordinates
    Rm = ch * sh * (np.exp(lam) - 1.0) / lam                        # exact one-step input (zero-order hold)
    k = np.arange(K)
    h = (Rm[None, :] * np.exp(lam[None, :] * k[:, None])).sum(axis=1)

    return h, Rm, -1.0 / lam


def genChip(Bn, T, h, rng):
    """
    This function generates random piecewise-constant losses P in [0, 1] (switched every 5-30 steps) and the chip
    temperature θ_t, the response to P_0 ... P_t (convolution with the exact impulse response).
    Inputs:     1) Bn, T:   sequences and steps (-)
                2) h:       impulse response (chipResponse), at least T values
                3) rng:     numpy random generator
    Outputs:    1) P:       losses (Bn x T x 1, per unit)
                2) TH:      chip temperature (Bn x T x 1, K)
    """
    P = np.zeros((Bn, T, 1))
    for b in range(Bn):
        t = 0
        while t < T:
            n = rng.integers(5, 30)
            P[b, t:t + n, 0] = rng.uniform(0.0, 1.0)
            t += n
    TH = np.zeros_like(P)
    for b in range(Bn):
        TH[b, :, 0] = np.convolve(P[b, :, 0], h[:T])[:T]

    return P, TH


#######################################################################################################################
# Transformer block (NumPy)
#######################################################################################################################
def posEnc(T, d):
    """
    Sinusoidal positional encoding of [1]: PE[t, 2i] = sin(t/10000^(2i/d)), PE[t, 2i+1] = cos(...).
    Inputs:     1) T, d:    tokens and channels (-)
    Outputs:    1) PE:      (T x d)
    """
    t = np.arange(T)[:, None]
    w = 1.0 / 10000 ** (np.arange(0, d, 2) / d)
    PE = np.zeros((T, d))
    PE[:, 0::2], PE[:, 1::2] = np.sin(t * w), np.cos(t * w)

    return PE


def initTf(d, nh, dff, Lmax, rng, rel=True):
    """
    This function initialises one Transformer block with embedding and read-out (Glorot-uniform weights).
    Inputs:     1) d, nh, dff:  width, heads, feed-forward width (-)
                2) Lmax:        number of lags of the relative position bias (-)
                3) rng:         numpy random generator
                4) rel:         True: relative position bias; False: sinusoidal positional encoding
    Outputs:    1) par:         dict of weights
    """
    g = lambda a, b: rng.uniform(-np.sqrt(6.0 / (a + b)), np.sqrt(6.0 / (a + b)), (a, b))
    par = {'We': g(1, d), 'be': np.zeros(d), 'g1': np.ones(d), 'c1': np.zeros(d),
           'Wq': g(d, d), 'Wk': g(d, d), 'Wv': g(d, d), 'Wo': g(d, d), 'bo': np.zeros(d),
           'g2': np.ones(d), 'c2': np.zeros(d), 'W1': g(d, dff), 'b1': np.zeros(dff), 'W2': g(dff, d),
           'b2': np.zeros(d), 'wy': g(d, 1), 'by': np.zeros(1)}
    if rel:
        par['rel'] = np.zeros((nh, Lmax))

    return par


def lnForward(X, g, c, eps=1e-5):
    """
    Layer normalisation [5] over the channels.
    Inputs:     1) X:       (... x d)
                2) g, c:    gain and offset (d)
    Outputs:    1) Y:       normalised output
                2) cache:   (Xh, inverse standard deviation)
    """
    mu = X.mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(X.var(axis=-1, keepdims=True) + eps)
    Xh = (X - mu) * inv

    return g * Xh + c, (Xh, inv)


def lnBackward(dY, g, cache):
    """
    Backward pass of the layer normalisation.
    Inputs:     1) dY:      ∂L/∂Y
                2) g:       gain (d)
                3) cache:   from lnForward
    Outputs:    1) dX, dg, dc
    """
    Xh, inv = cache
    dXh = dY * g
    d = Xh.shape[-1]
    dX = inv / d * (d * dXh - dXh.sum(axis=-1, keepdims=True) - Xh * (dXh * Xh).sum(axis=-1, keepdims=True))

    return dX, (dY * Xh).reshape(-1, d).sum(axis=0), dY.reshape(-1, d).sum(axis=0)


def lagIndex(T, Lmax, window=False):
    """
    Lag i - j of every query/key pair, clipped to Lmax - 1, and the causal mask.
    Inputs:     1) T, Lmax: tokens and number of lags (-)
                2) window:  True: a token sees only the last Lmax tokens (local attention)
    Outputs:    1) lag:     (T x T) integer lags
                2) mask:    (T x T) 0 where the key is visible, -inf otherwise
    """
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]
    lag = np.clip(i - j, 0, Lmax - 1)
    see = (j <= i) & (i - j < Lmax) if window else (j <= i)
    mask = np.where(see, 0.0, -np.inf)

    return lag, mask


def tfForward(X, par, nh):
    """
    Forward pass of the causal Transformer block.
    Inputs:     1) X:       input tokens (B x T x 1)
                2) par:     weights (initTf)
                3) nh:      number of heads
    Outputs:    1) Y:       output per token (B x T x 1)
                2) cache:   intermediate values for the backward pass
    """
    Bn, T, _ = X.shape
    d = par['Wq'].shape[0]
    dk = d // nh
    E = X @ par['We'] + par['be']
    if 'rel' not in par:
        E = E + posEnc(T, d)
    U, cl1 = lnForward(E, par['g1'], par['c1'])
    split = lambda Z: Z.reshape(Bn, T, nh, dk).transpose(0, 2, 1, 3)       # (B x nh x T x dk)
    Q, K, V = split(U @ par['Wq']), split(U @ par['Wk']), split(U @ par['Wv'])
    lag, mask = lagIndex(T, par['rel'].shape[1], True) if 'rel' in par else lagIndex(T, 1)
    S = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(dk) + mask
    if 'rel' in par:
        S = S + par['rel'][:, lag][None]
    S = S - S.max(axis=-1, keepdims=True)
    A = np.exp(S)
    A /= A.sum(axis=-1, keepdims=True)
    O = (A @ V).transpose(0, 2, 1, 3).reshape(Bn, T, d)
    X1 = E + O @ par['Wo'] + par['bo']
    U2, cl2 = lnForward(X1, par['g2'], par['c2'])
    H1 = U2 @ par['W1'] + par['b1']
    R = np.maximum(H1, 0.0)
    X2 = X1 + R @ par['W2'] + par['b2']
    Y = X2 @ par['wy'] + par['by']

    return Y, (X, U, cl1, Q, K, V, A, O, U2, cl2, H1, R, X2, lag)


def tfBackward(dY, par, cache, nh):
    """
    Backward pass of the causal Transformer block.
    Inputs:     1) dY:      ∂L/∂Y (B x T x 1)
                2) par:     weights
                3) cache:   from tfForward
                4) nh:      number of heads
    Outputs:    1) grad:    dict of ∂L/∂(weights)
    """
    X, U, cl1, Q, K, V, A, O, U2, cl2, H1, R, X2, lag = cache
    Bn, T, _ = X.shape
    d = par['Wq'].shape[0]
    dk = d // nh
    fl = lambda Z: Z.reshape(-1, Z.shape[-1])
    g = {'wy': fl(X2).T @ fl(dY), 'by': dY.sum(axis=(0, 1))}
    dX2 = dY @ par['wy'].T
    g['W2'], g['b2'] = fl(R).T @ fl(dX2), dX2.sum(axis=(0, 1))
    dH1 = (dX2 @ par['W2'].T) * (H1 > 0)
    g['W1'], g['b1'] = fl(U2).T @ fl(dH1), dH1.sum(axis=(0, 1))
    dX1, g['g2'], g['c2'] = lnBackward(dH1 @ par['W1'].T, par['g2'], cl2)
    dX1 = dX1 + dX2
    g['Wo'], g['bo'] = fl(O).T @ fl(dX1), dX1.sum(axis=(0, 1))
    dO = (dX1 @ par['Wo'].T).reshape(Bn, T, nh, dk).transpose(0, 2, 1, 3)
    dA = dO @ V.transpose(0, 1, 3, 2)
    dV = A.transpose(0, 1, 3, 2) @ dO
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))            # softmax backward (masked entries: A = 0)
    if 'rel' in par:
        dSh = dS.sum(axis=0)
        tri = np.tril(np.ones((T, T), dtype=bool))
        g['rel'] = np.stack([np.bincount(lag[tri], weights=dSh[h][tri], minlength=par['rel'].shape[1])
                             for h in range(nh)])
    dQ = dS @ K / np.sqrt(dk)
    dK = dS.transpose(0, 1, 3, 2) @ Q / np.sqrt(dk)
    merge = lambda Z: Z.transpose(0, 2, 1, 3).reshape(Bn, T, d)
    dQ, dK, dV = merge(dQ), merge(dK), merge(dV)
    g['Wq'], g['Wk'], g['Wv'] = fl(U).T @ fl(dQ), fl(U).T @ fl(dK), fl(U).T @ fl(dV)
    dU = dQ @ par['Wq'].T + dK @ par['Wk'].T + dV @ par['Wv'].T
    dE, g['g1'], g['c1'] = lnBackward(dU, par['g1'], cl1)
    dE = dE + dX1
    g['We'], g['be'] = fl(X).T @ fl(dE), dE.sum(axis=(0, 1))

    return g


#######################################################################################################################
# Training
#######################################################################################################################
def train(model, setup, h, thRef, rng):
    """
    This function trains a Transformer ('abs', 'rel') or the LSTM ('lstm') on random chip sequences (Adam,
    clipping, cosine decay).
    Inputs:     1) model:   'abs', 'rel' or 'lstm'
                2) setup:   settings
                3) h:       impulse response of the chip
                4) thRef:   output scale (K)
                5) rng:     numpy random generator
    Outputs:    1) par:     trained weights
                2) hist:    training RMSE per iteration (K)
    """
    if model == 'lstm':
        par = initLstm(1, setup['Hlstm'], rng, 1.0)
    else:
        par = initTf(setup['d'], setup['heads'], setup['dff'], setup['Lmax'], rng, rel=(model == 'rel'))
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = []
    for n in range(setup['iter']):
        P, TH = genChip(setup['B'], setup['T'], h, rng)
        Yp, cache = predict(model, par, P, setup, keep=True)
        e = Yp - TH / thRef
        dY = 2.0 * e / e.size
        if model == 'lstm':
            grad = lstmBackward(dY.transpose(1, 0, 2), cache, par)
        else:
            dY = np.concatenate([np.zeros((dY.shape[0], setup['pad'], 1)), dY], axis=1)
            grad = tfBackward(dY, par, cache, setup['heads'])
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        hist.append(thRef * np.sqrt(np.mean(e ** 2)))

    return par, np.array(hist)


def predict(model, par, P, setup, keep=False):
    """
    Prediction of a model on loss sequences (B x T x 1), scaled output.
    Inputs:     1) model:   'abs', 'rel' or 'lstm'
                2) par:     weights
                3) P:       losses (B x T x 1)
                4) setup:   settings
                5) keep:    True: also return the cache
    Outputs:    1) Y:       scaled prediction (B x T x 1)
                2) cache:   (only if keep)
    """
    if model == 'lstm':
        Y, store = lstmForward(P.transpose(1, 0, 2), par)
        Y, cache = Y.transpose(1, 0, 2), store
    else:
        pad = np.zeros((P.shape[0], setup['pad'], 1))
        Y, cache = tfForward(np.concatenate([pad, P], axis=1), par, setup['heads'])
        Y = Y[:, setup['pad']:]

    return (Y, cache) if keep else Y


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    nh = setup['heads']

    # ==============================================================================
    # 1) Scaled dot-product attention by hand
    # ==============================================================================
    print('=' * 100)
    print('1) Scaled dot-product attention: 5 tokens, d_k = 2, causal mask')
    print('=' * 100)
    Qs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    Ks, Vs = Qs.copy(), np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    S = Qs @ Ks.T / np.sqrt(2) + lagIndex(5, 1)[1]
    A = np.exp(S - S.max(axis=1, keepdims=True))
    A /= A.sum(axis=1, keepdims=True)
    print('Attention weights A = softmax(Q K^T / sqrt(d_k) + M) (row: query token, column: key token):')
    print(np.array2string(A, precision=3, suppress_small=True))
    print('Output A V (weighted mean of the values 1..5): %s' % np.array2string((A @ Vs).ravel(), precision=3))
    print('Every row sums to one and has zeros right of the diagonal: a token only sees itself and the past.')
    for name, rel in [('sinusoidal PE', False), ('relative bias', True)]:
        print('Parameters of the block (%s): %d' % (name, nParam(initTf(setup['d'], nh, setup['dff'], setup['Lmax'],
                                                                          rng, rel))))

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check: backpropagation vs. central finite differences (B = 2, T = 6, d = 4, 2 heads)')
    print('=' * 100)
    parC = initTf(4, 2, 6, 4, rng, rel=True)
    for k in ['be', 'c1', 'bo', 'c2', 'b1', 'b2', 'rel']:
        parC[k] = rng.normal(0, 0.5, parC[k].shape)                 # non-zero, so that every path is tested
    Xc, Yc = rng.normal(size=(2, 6, 1)), rng.normal(size=(2, 6, 1))
    Yp, cache = tfForward(Xc, parC, 2)
    grad = tfBackward(2.0 * (Yp - Yc) / Yc.size, parC, cache, 2)
    eps, worst = 1e-6, 0.0
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp = np.mean((tfForward(Xc, parC, 2)[0] - Yc) ** 2)
        parC[k][idx] = old - eps
        Lm = np.mean((tfForward(Xc, parC, 2)[0] - Yc) ** 2)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        worst = max(worst, rel)
        print('%-3s entry %-8s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                    num, rel))
    print('Largest relative error: %.1e' % worst)

    # ==============================================================================
    # 3) Task: chip temperature of the reference plate
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Task: mean temperature of one chip (4 x 4 cells) of the %d x %d reference plate under its loss P(t)'
          % (setup['N'], setup['N']))
    print('=' * 100)
    h, Rm, tau = chipResponse(setup, 2 * setup['Tte'])
    gain = h.sum()
    order = np.argsort(-np.abs(Rm))
    share = np.abs(Rm[order]) / np.abs(Rm).sum()
    nSig = int(np.sum(np.cumsum(share) < 0.99)) + 1
    print('Impulse response h_k: h_1 = %.4f K, h_10 = %.4f K, h_50 = %.5f K (per unit loss and step)'
          % (h[0], h[9], h[49]))
    print('Steady-state chip rise at P = 1: Σ h_k = %.3f K;  plate mean (RC element): %.3f K'
          % (gain, setup['sMax'] * 16 / setup['N'] ** 2 / setup['beta']))
    print('Foster terms (plate modes) for 99 %% of Σ|R_m|: %d;  their time constants: %.2f ... %.1f steps'
          % (nSig, tau[order[:nSig]].min(), tau[order[:nSig]].max()))
    print('Share of the slowest mode (τ = %.1f steps, the plate mean): %.1f %% of the steady state'
          % (tau.max(), 100 * Rm[np.argmax(tau)] / (1 - np.exp(-1 / tau.max())) / gain))
    thRef = gain

    # ==============================================================================
    # 4) Training: Transformer (absolute / relative positions) vs. LSTM
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Training on P -> θ_chip, T = %d tokens, d = %d, %d heads, %d iterations; test T = %d and %d'
          % (setup['T'], setup['d'], nh, setup['iter'], setup['T'], setup['Tte']))
    print('=' * 100)
    Pte, THte = genChip(8, setup['Tte'], h, rng)
    res = {}
    names = {'abs': 'Transformer, sinusoidal PE', 'rel': 'Transformer, relative bias', 'lstm': 'LSTM, H = %d'
             % setup['Hlstm']}
    for model in ['abs', 'rel', 'lstm']:
        t0 = time.time()
        par, hist = train(model, setup, h, thRef, rng)
        tTr = time.time() - t0
        Ys = thRef * predict(model, par, Pte[:, :setup['T']], setup)
        Yl = thRef * predict(model, par, Pte, setup)
        res[model] = {'par': par, 'hist': hist, 'Yl': Yl, 'short': rmse(Ys, THte[:, :setup['T']]),
                      'long': rmse(Yl, THte), 'time': tTr}
        print('%-28s parameters %5d   train %5.1f s   test RMSE T = %d: %.4f K   T = %d: %.4f K'
              % (names[model], nParam(par), tTr, setup['T'], res[model]['short'], setup['Tte'], res[model]['long']))
    print('Max. chip temperature of the test sequences: %.3f K' % THte.max())

    # ==============================================================================
    # 5) What attention learns
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Mean attention weight over the lag (relative-bias Transformer, window %d) vs. normalised h_k' % setup['Lmax'])
    print('=' * 100)
    _, cache = predict('rel', res['rel']['par'], Pte[:, :setup['T']], setup, keep=True)
    A = cache[6]                                                    # (B x nh x Tp x Tp), Tp = pad + T
    Tp = A.shape[-1]
    lag = np.arange(Tp)[:, None] - np.arange(Tp)[None, :]
    att = np.zeros((nh, setup['Lmax']))
    for L in range(setup['Lmax']):
        sel = (lag == L) & (np.arange(Tp)[:, None] >= setup['pad'])
        att[:, L] = A[:, :, sel].mean(axis=(0, 2))
    hN = h[:setup['Lmax']] / h[:setup['Lmax']].sum()
    for L in [0, 1, 2, 5, 10, 20, 40]:
        print('lag %2d: attention head 1 %.4f, head 2 %.4f   normalised h_(k+1) %.4f' % (L, att[0, L], att[1, L],
                                                                                    hN[L]))
    print('The heads spread their weight over the past like a learned, input-dependent convolution kernel; the')
    print('fixed physical kernel h_k is the reference.')

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps as the loss of the chip; normalised rise = θ_chip / Σ h_k' % ms.T)
    print('=' * 100)
    Pm = ms.profile()[None, :, None]
    y0 = np.concatenate([[0.0], np.convolve(ms.profile(), h[:ms.T])[:ms.T]]) / h.sum()   # θ after step k at k+1
    preds = {names[m]: np.concatenate([[0.0], predict(m, res[m]['par'], Pm, setup).ravel()]) * thRef / h.sum()
             for m in ['abs', 'rel', 'lstm']}
    ms.report(y0, preds)
    ms.save('transformerBasics', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('transformerBasics', ms.profile(), y0, preds, ylabel='normalised chip rise (-)')

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    cols = {'abs': '#c9d3dd', 'rel': '#1f3b73', 'lstm': '#7a9cc6'}
    k = np.arange(1, 101)
    ax[0].semilogy(k, h[:100], color='#1f3b73', lw=2, label='impulse response $h_k$ (chip)')
    ax[0].semilogy(k, setup['sMax'] * 16 / setup['N'] ** 2 * np.exp(-(k - 1) * setup['beta']), '--',
                   color='#7a9cc6', label='plate mean (one RC element)')
    ax[0].set_xlabel('lag k (steps)')
    ax[0].set_ylabel('h (K per step)')
    ax[0].set_title('Task: chip of the reference plate')
    ax[0].legend(fontsize=8)
    for m, r in res.items():
        ax[1].semilogy(np.convolve(r['hist'], np.ones(20) / 20, mode='valid'), color=cols[m], label=names[m])
    ax[1].set_xlabel('iteration (-)')
    ax[1].set_ylabel('train RMSE (K), mean of 20')
    ax[1].set_title('Training')
    ax[1].legend(fontsize=8)
    ax2 = ax[2].twinx()
    ax2.step(range(setup['Tte']), Pte[0, :, 0], where='post', color='grey', alpha=0.4)
    ax2.set_ylabel('P (-)')
    ax[2].plot(THte[0, :, 0], color='#7a9cc6', lw=2.5, label='reference')
    for m in ['abs', 'rel', 'lstm']:
        ax[2].plot(res[m]['Yl'][0, :, 0], '--' if m != 'abs' else ':', color=cols[m] if m != 'abs' else '#b3261e',
                   label=names[m])
    ax[2].axvline(setup['T'], color='k', lw=0.5, ls=':')
    ax[2].set_xlabel('step t (-), dotted: training length')
    ax[2].set_ylabel('θ chip (K)')
    ax[2].set_title('Test sequence')
    ax[2].legend(fontsize=7, loc='lower left')
    for hd in range(nh):
        ax[3].plot(att[hd], 'o-', ms=3, color=['#1f3b73', '#7a9cc6'][hd], label='attention, head %d' % (hd + 1))
    ax[3].plot(hN, color='#b3261e', lw=1.5, label='normalised $h_{k+1}$')
    ax[3].set_xlabel('lag (steps)')
    ax[3].set_ylabel('mean weight (-)')
    ax[3].set_title('What attention learns')
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/transformerBasics.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
