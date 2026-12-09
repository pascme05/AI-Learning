#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Convolutional Neural Network (CNN) in space: 2D temperature field of a plate with chips
# File:         cnnSpace2D
# Date:         08.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Learning script for the 2D convolutional neural network (CNN) [1, 2] on the temperature field of a plate (level D of
the learning log): a square substrate of N x N cells, adiabatic edges, cooled over its area (heat sink), heated by
1-4 rectangular chips at random places whose losses switch every 10-40 steps. As in cnnSpace1D.py, the CNN learns the
one-step map (θ_n, s_n) → θ_{n+1} of the field and is then rolled out. A 2D convolution is written from scratch in
NumPy (forward, backward, Adam). The script has five parts:

    1) 2D convolution basics: the 5-point FV Laplacian as a 3x3 kernel; parameters conv vs. dense
    2) Gradient check of the 2D convolution (analytic vs. central finite differences)
    3) Exact reference: the one-step operator is separable, Φ = e^{-β} (E ⊗ E), E = exp(Fo·L_1D); its kernel is
       compared with a linear 2D convolution fitted by least squares
    4) Training: two-layer CNN vs. dense MLP on the one-step map, rollout over 200 steps
    5) Transfer: the same CNN on a rectangular plate of 32 x 64 cells (the MLP cannot be applied)

FV model per time step (Fo = κΔt/Δx², β = cooling per step, s = heating per step in K):

    dθ/dn = Fo·(L_x + L_y)θ − βθ + s,     θ_{n+1} = Φ θ_n + Ψ s_n     (exact for zero-order hold)

Simulated in the eigenbasis of the 1D Laplacian (V, μ): θ̂ = Vᵀ θ V,  λ_ij = Fo(μ_i + μ_j) − β,
θ̂_{n+1} = e^{λ} ∘ θ̂_n + (e^{λ} − 1)/λ ∘ ŝ_n.

2D convolution (C_in → C_out channels, K x K kernel, symmetric padding = zero-flux edges):

    z[o, i, j] = Σ_c Σ_{k,l} w[o, c, k, l] · x[c, i + k − p, j + l − p] + b[o],   p = K//2

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py, dnnBasics.py, cnnSpace1D.py in the folder
Outputs:    console report, figure cnnSpace2D.png next to this file

References:
[1] Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard and L. D. Jackel, "Backpropagation
    applied to handwritten zip code recognition," Neural Computation, vol. 1, no. 4, pp. 541-551, 1989.
[2] Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition,"
    Proc. IEEE, vol. 86, no. 11, pp. 2278-2324, 1998.
[3] S. V. Patankar, Numerical Heat Transfer and Fluid Flow, Hemisphere, 1980.
[4] Z. Long, Y. Lu, X. Ma and B. Dong, "PDE-Net: Learning PDEs from data," Proc. ICML, PMLR vol. 80,
    pp. 3208-3216, 2018.

V1.0: 08.12.2026, Pascal Schirmer
- Initial version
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
from lstmBasics import adamStep
from dnnBasics import initMlp, mlpForward, mlpBackward, nParam
from cnnSpace1D import gatherIndex, rmse

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['N'] = 32                     # cells per side of the training plate (-)
setup['Fo'] = 0.25                  # Fourier number per step κΔt/Δx² (-)
setup['beta'] = 0.05                # cooling per step Δt h/(ρ c d), τ_c = 1/β = 20 steps (-)
setup['sMax'] = 0.05                # max. heating per step of one chip (K)
setup['nTraj'] = 32                 # training trajectories (-)
setup['T'] = 150                    # steps per training trajectory (-)
setup['Tte'] = 200                  # steps of the test rollout (-)
setup['K'] = 5                      # kernel size K x K (cells)
setup['C'] = 8                      # channels of the hidden convolution (-)
setup['Hmlp'] = 128                 # hidden neurons of the dense MLP (-)
setup['B'] = 16                     # batch size (snapshots)
setup['iter'] = 3000                # training iterations (-)
setup['lr'] = 3e-3                  # learning rate of Adam (-)
setup['thRef'] = 1.0                # input scale of θ (K)
setup['dRef'] = 0.1                 # output scale of Δθ per step (K)


#######################################################################################################################
# Physics: plate (2D FV network), exact simulation in the eigenbasis
#######################################################################################################################
def lap1D(N):
    """
    FV Laplacian of a 1D row of N cells with zero flux at both ends.
    Inputs:     1) N:   cells (-)
    Outputs:    1) L:   Laplacian (N x N)
    """
    L = -2.0 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)
    L[0, 0] = L[-1, -1] = -1.0

    return L


def genPlate(nTraj, T, Ny, Nx, setup, rng):
    """
    This function generates random chip losses (1-4 rectangles of 2-6 cells per side, switched every 10-40 steps)
    and the exact temperature fields of the plate (θ_0 = 0), simulated in the eigenbasis of the 1D Laplacians.
    Inputs:     1) nTraj, T:    trajectories, steps (-)
                2) Ny, Nx:      cells in y and x (-)
                3) setup:       settings
                4) rng:         numpy random generator
    Outputs:    1) S:           heating per step (nTraj x T x Ny x Nx, K)
                2) TH:          temperature rise (nTraj x (T+1) x Ny x Nx, K)
    """
    my, Vy = np.linalg.eigh(lap1D(Ny))
    mx, Vx = np.linalg.eigh(lap1D(Nx))
    lam = setup['Fo'] * (my[:, None] + mx[None, :]) - setup['beta']
    E, F = np.exp(lam), (np.exp(lam) - 1.0) / lam
    S = np.zeros((nTraj, T, Ny, Nx))
    TH = np.zeros((nTraj, T + 1, Ny, Nx))
    for b in range(nTraj):
        t, th = 0, np.zeros((Ny, Nx))
        while t < T:
            n = rng.integers(10, 40)
            s = np.zeros((Ny, Nx))
            for _ in range(rng.integers(1, 5)):                     # 1-4 chips
                h, w = rng.integers(2, 7, 2)
                y0, x0 = rng.integers(0, Ny - h + 1), rng.integers(0, Nx - w + 1)
                s[y0:y0 + h, x0:x0 + w] += rng.uniform(0, setup['sMax'])
            sh = Vy.T @ s @ Vx
            for k in range(t, min(t + n, T)):
                S[b, k] = s
                th = E * th + F * sh                                # exact step of every mode
                TH[b, k + 1] = Vy @ th @ Vx.T
            t += n

    return S, TH


#######################################################################################################################
# 2D convolution layer (NumPy)
#######################################################################################################################
def conv2Forward(X, W, b):
    """
    This function computes a 2D convolution (cross-correlation, as torch.nn.Conv2d) with symmetric padding.
    Inputs:     1) X:       input (B x C_in x Ny x Nx)
                2) W:       kernels (C_out x C_in x K x K)
                3) b:       bias (C_out)
    Outputs:    1) Z:       output (B x C_out x Ny x Nx)
                2) cache:   patches and index maps for the backward pass
    """
    Bn, Ci, Ny, Nx = X.shape
    Co, _, K, _ = W.shape
    Gy, Gx = gatherIndex(Ny, K), gatherIndex(Nx, K)                 # (Ny x K), (Nx x K)
    P = X[:, :, Gy[:, None, :, None], Gx[None, :, None, :]]         # (B x C_in x Ny x Nx x K x K)
    cols = P.transpose(0, 2, 3, 1, 4, 5).reshape(Bn, Ny * Nx, Ci * K * K)
    Z = cols @ W.reshape(Co, -1).T + b                              # (B x Ny·Nx x C_out)

    return Z.transpose(0, 2, 1).reshape(Bn, Co, Ny, Nx), (cols, Gy, Gx, X.shape)


def conv2Backward(dZ, W, cache):
    """
    This function computes the gradients of the 2D convolution layer.
    Inputs:     1) dZ:      ∂L/∂Z (B x C_out x Ny x Nx)
                2) W:       kernels (C_out x C_in x K x K)
                3) cache:   from conv2Forward
    Outputs:    1) dX:      ∂L/∂X (B x C_in x Ny x Nx)
                2) dW:      ∂L/∂W (C_out x C_in x K x K), summed over batch and cells
                3) db:      ∂L/∂b (C_out)
    """
    cols, Gy, Gx, shp = cache
    Bn, Ci, Ny, Nx = shp
    Co, _, K, _ = W.shape
    dZt = dZ.reshape(Bn, Co, -1).transpose(0, 2, 1)                # (B x Ny·Nx x C_out)
    dW = (dZt.reshape(-1, Co).T @ cols.reshape(-1, cols.shape[-1])).reshape(W.shape)
    db = dZt.sum(axis=(0, 1))
    dP = (dZt @ W.reshape(Co, -1)).reshape(Bn, Ny, Nx, Ci, K, K).transpose(0, 3, 1, 2, 4, 5)
    p = K // 2
    dXp = np.zeros((Bn, Ci, Ny + 2 * p, Nx + 2 * p))               # gradient of the padded input
    for k in range(K):
        for l in range(K):
            dXp[:, :, k:k + Ny, l:l + Nx] += dP[..., k, l]
    Fy = np.zeros((Ny, Ny + 2 * p))                                 # fold the ghost cells back onto the cells they
    Fy[Gy[:, p], np.arange(Ny) + p] = 1.0                           # mirror: padded position j reads cell G[j]
    Fy[Gy[0, :p], np.arange(p)] = 1.0
    Fy[Gy[-1, p + 1:], np.arange(Ny + p, Ny + 2 * p)] = 1.0
    Fx = np.zeros((Nx, Nx + 2 * p))
    Fx[Gx[:, p], np.arange(Nx) + p] = 1.0
    Fx[Gx[0, :p], np.arange(p)] = 1.0
    Fx[Gx[-1, p + 1:], np.arange(Nx + p, Nx + 2 * p)] = 1.0
    dX = Fy @ dXp @ Fx.T                                           # (B x C_in x Ny x Nx)

    return dX, dW, db


def initCnn(Ci, C, K, rng):
    """
    This function initialises the two-layer 2D CNN (Glorot-uniform kernels, zero biases).
    Inputs:     1) Ci, C, K:    input channels, hidden channels, kernel size (-)
                2) rng:         numpy random generator
    Outputs:    1) par:         dict with W1 (C x Ci x K x K), b1, W2 (1 x C x K x K), b2
    """
    s1, s2 = np.sqrt(6.0 / ((Ci + C) * K * K)), np.sqrt(6.0 / ((C + 1) * K * K))

    return {'W1': rng.uniform(-s1, s1, (C, Ci, K, K)), 'b1': np.zeros(C),
            'W2': rng.uniform(-s2, s2, (1, C, K, K)), 'b2': np.zeros(1)}


def cnnForward(X, par):
    """
    Forward pass y = conv2(tanh(conv1(X))).
    Inputs:     1) X:       input (B x C_in x Ny x Nx)
                2) par:     weights (initCnn)
    Outputs:    1) Y:       output (B x 1 x Ny x Nx)
                2) store:   caches for the backward pass
    """
    Z1, c1 = conv2Forward(X, par['W1'], par['b1'])
    A1 = np.tanh(Z1)
    Y, c2 = conv2Forward(A1, par['W2'], par['b2'])

    return Y, (c1, A1, c2)


def cnnBackward(dY, store, par):
    """
    Backward pass of the two-layer 2D CNN.
    Inputs:     1) dY:      ∂L/∂Y (B x 1 x Ny x Nx)
                2) store:   caches of cnnForward
                3) par:     weights (initCnn)
    Outputs:    1) grad:    dict of ∂L/∂(weights)
    """
    c1, A1, c2 = store
    dA1, dW2, db2 = conv2Backward(dY, par['W2'], c2)
    _, dW1, db1 = conv2Backward(dA1 * (1.0 - A1 ** 2), par['W1'], c1)

    return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}


#######################################################################################################################
# Training and rollout
#######################################################################################################################
def makePairs(S, TH, setup):
    """
    Scaled one-step training pairs: X = [θ_n/θ_ref, s_n/s_ref] (M x 2 x Ny x Nx), Y = Δθ/Δ_ref (M x 1 x Ny x Nx).
    Inputs:     1) S, TH:   heating and temperature (genPlate)
                2) setup:   settings
    Outputs:    1) X, Y:    inputs and targets
    """
    Ny, Nx = S.shape[-2:]
    X = np.stack([TH[:, :-1] / setup['thRef'], S / setup['sMax']], axis=2).reshape(-1, 2, Ny, Nx)
    Y = (np.diff(TH, axis=1) / setup['dRef']).reshape(-1, 1, Ny, Nx)

    return X, Y


def predict(model, par, X):
    """
    One-step prediction of the CNN or the MLP (scaled units).
    Inputs:     1) model:   'cnn' or 'mlp'
                2) par:     weights
                3) X:       inputs (M x 2 x Ny x Nx)
    Outputs:    1) Y:       Δθ/Δ_ref (M x 1 x Ny x Nx)
    """
    if model == 'cnn':
        return cnnForward(X, par)[0]
    M, _, Ny, Nx = X.shape

    return mlpForward(X.reshape(M, -1), par)[0].reshape(M, 1, Ny, Nx)


def train(model, par, X, Y, setup, rng):
    """
    This function trains the CNN or the MLP on the one-step pairs (Adam, clipping, cosine decay).
    Inputs:     1) model:   'cnn' or 'mlp'
                2) par:     initial weights
                3) X, Y:    training pairs (makePairs)
                4) setup:   settings
                5) rng:     numpy random generator
    Outputs:    1) par:     trained weights
                2) hist:    training RMSE per iteration (scaled units)
    """
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = []
    for n in range(setup['iter']):
        idx = rng.integers(0, X.shape[0], setup['B'])
        Xb, Yb = X[idx], Y[idx]
        if model == 'cnn':
            Yp, store = cnnForward(Xb, par)
            grad = cnnBackward(2.0 * (Yp - Yb) / Yb.size, store, par)
        else:
            Yp, acts = mlpForward(Xb.reshape(len(idx), -1), par)
            grad = mlpBackward(2.0 * (Yp - Yb.reshape(len(idx), -1)) / Yb.size, acts, par)
            Yp = Yp.reshape(Yb.shape)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        hist.append(np.sqrt(np.mean((Yp - Yb) ** 2)))

    return par, np.array(hist)


def rollout(model, par, S, setup):
    """
    This function predicts the field autoregressively from θ_0 = 0 with the known chip losses.
    Inputs:     1) model:   'cnn' or 'mlp'
                2) par:     trained weights
                3) S:       heating per step (nTraj x T x Ny x Nx, K)
                4) setup:   settings
    Outputs:    1) TH:      predicted temperature rise (nTraj x (T+1) x Ny x Nx, K)
    """
    nT, T, Ny, Nx = S.shape
    TH = np.zeros((nT, T + 1, Ny, Nx))
    for t in range(T):
        X = np.stack([TH[:, t] / setup['thRef'], S[:, t] / setup['sMax']], axis=1)
        TH[:, t + 1] = TH[:, t] + setup['dRef'] * predict(model, par, X)[:, 0]

    return TH


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    N, K = setup['N'], setup['K']

    # ==============================================================================
    # 1) 2D convolution basics
    # ==============================================================================
    print('=' * 100)
    print('1) 2D convolution basics: the 5-point FV Laplacian is a 3x3 kernel')
    print('=' * 100)
    yy, xx = np.meshgrid(np.arange(6.0), np.arange(6.0), indexing='ij')
    th = xx ** 2 + 2 * yy ** 2                                      # Laplacian = 2 + 4 = 6 in the interior
    kL = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    lap = conv2Forward(th[None, None], kL[None, None], np.zeros(1))[0][0, 0]
    print('θ = x² + 2y² on 6 x 6 cells, conv(θ, 5-point kernel):')
    print(np.array2string(lap, precision=0))
    print('Interior: 6 = ∂²θ/∂x² + ∂²θ/∂y². Edges: mirrored ghost cells (zero flux) change the value.')
    nC = setup['C'] * (2 * K * K + 1) + (setup['C'] * K * K + 1)
    nD = 2 * N * N * setup['Hmlp'] + setup['Hmlp'] + setup['Hmlp'] * N * N + N * N
    print('Parameters for %d x %d cells: CNN (2 -> %d -> 1, %d x %d kernels) %d, dense MLP (2N² -> %d -> N²) %d'
          % (N, N, setup['C'], K, K, nC, setup['Hmlp'], nD))

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check of the 2D CNN: backpropagation vs. central finite differences (B = 2, 5 x 6 cells)')
    print('=' * 100)
    parC = initCnn(2, 3, 3, rng)
    Xc, Yc = rng.normal(size=(2, 2, 5, 6)), rng.normal(size=(2, 1, 5, 6))
    Yp, store = cnnForward(Xc, parC)
    grad = cnnBackward(2.0 * (Yp - Yc) / Yc.size, store, parC)
    eps = 1e-6
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp = np.mean((cnnForward(Xc, parC)[0] - Yc) ** 2)
        parC[k][idx] = old - eps
        Lm = np.mean((cnnForward(Xc, parC)[0] - Yc) ** 2)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        print('%-3s entry %-14s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                      num, rel))

    # ==============================================================================
    # 3) Exact reference and learned kernel
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Exact one-step operator: Φ = e^-β (E ⊗ E), E = exp(Fo L_1D), Fo = %.2f, β = %.2f' % (setup['Fo'],
                                                                                                    setup['beta']))
    print('=' * 100)
    m, V = np.linalg.eigh(lap1D(4 * K))
    E1 = V @ np.diag(np.exp(setup['Fo'] * m)) @ V.T
    c = 2 * K
    e1 = E1[c, c - K // 2:c + K // 2 + 1]
    kEx = np.exp(-setup['beta']) * np.outer(e1, e1)                 # central 5x5 block of the exact kernel
    print('Exact θ-kernel (central %d x %d block of a row of Φ):' % (K, K))
    print(np.array2string(kEx, precision=4))
    print('Share of the row of Φ inside the %d x %d kernel: %.4f' % (K, K, np.sum(kEx) / np.exp(-setup['beta'])
                                                                     / np.sum(E1[c]) ** 2))
    t0 = time.time()
    S, TH = genPlate(setup['nTraj'], setup['T'], N, N, setup, rng)
    print('Training data: %d trajectories x %d steps on %d x %d cells (%.1f s), max. rise %.2f K'
          % (setup['nTraj'], setup['T'], N, N, time.time() - t0, TH.max()))
    G = gatherIndex(N, K)
    sel = rng.integers(0, setup['nTraj'] * setup['T'], 400)        # 400 snapshots for the least-squares fit
    THs, Ss = TH[:, :-1].reshape(-1, N, N)[sel], S.reshape(-1, N, N)[sel]
    pat = lambda F: F[:, G[:, None, :, None], G[None, :, None, :]].reshape(-1, K * K)
    A = np.hstack([pat(THs), pat(Ss)])
    wLin = np.linalg.lstsq(A, TH[:, 1:].reshape(-1, N, N)[sel].reshape(-1), rcond=None)[0]
    kLin = wLin[:K * K].reshape(K, K)
    print('θ-kernel of a linear 2D convolution fitted by least squares:')
    print(np.array2string(kLin, precision=4))
    off = np.arange(K) - K // 2
    r2 = off[:, None] ** 2 + off[None, :] ** 2
    print('Moments: sum %.5f (exact e^-β = %.5f), Σ (k²+l²) w %.4f (exact 4 Fo e^-β = %.4f)'
          % (kLin.sum(), np.exp(-setup['beta']), np.sum(r2 * kLin), 4 * setup['Fo'] * np.exp(-setup['beta'])))

    # ==============================================================================
    # 4) Training: CNN vs. dense MLP
    # ==============================================================================
    X, Y = makePairs(S, TH, setup)
    print('\n' + '=' * 100)
    print('4) Training on %d one-step pairs (%d x %d cells), %d iterations; rollout over %d steps from θ_0 = 0'
          % (X.shape[0], N, N, setup['iter'], setup['Tte']))
    print('=' * 100)
    Ste, THte = genPlate(4, setup['Tte'], N, N, setup, rng)
    Xte, Yte = makePairs(Ste, THte, setup)
    res = {}
    for model in ['cnn', 'mlp']:
        par = initCnn(2, setup['C'], K, rng) if model == 'cnn' else initMlp([2 * N * N, setup['Hmlp'], N * N], rng)
        t0 = time.time()
        par, hist = train(model, par, X, Y, setup, rng)
        tTr = time.time() - t0
        one = setup['dRef'] * rmse(predict(model, par, Xte), Yte)
        THp = rollout(model, par, Ste, setup)
        res[model] = {'par': par, 'hist': hist, 'TH': THp, 'err': np.sqrt(np.mean((THp - THte) ** 2, axis=(0, 2, 3)))}
        print('%-4s parameters %7d   train %5.1f s   one-step RMSE %.2e K   rollout RMSE %.4f K   max. error %.3f K'
              % (model.upper(), nParam(par), tTr, one, rmse(THp, THte), np.abs(THp - THte).max()))
    print('Max. temperature rise of the test fields: %.2f K' % THte.max())

    # ==============================================================================
    # 5) Transfer: rectangular plate
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Transfer: the trained CNN on a plate of %d x %d cells (not seen in training)' % (N, 2 * N))
    print('=' * 100)
    S2, TH2 = genPlate(4, setup['Tte'], N, 2 * N, setup, rng)
    TH2p = rollout('cnn', res['cnn']['par'], S2, setup)
    print('CNN rollout RMSE on %d x %d: %.4f K, max. error %.3f K, max. rise %.2f K'
          % (N, 2 * N, rmse(TH2p, TH2), np.abs(TH2p - TH2).max(), TH2.max()))
    print('MLP: not applicable, its input layer has exactly 2N² = %d inputs.' % (2 * N * N))

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig = plt.figure(figsize=(18, 7.5))
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, 0])
    v = max(kEx.max(), kLin.max())
    ax.imshow(np.hstack([kEx, np.full((K, 1), np.nan), kLin]), cmap='Blues', vmin=0, vmax=v)
    ax.set_title('θ-kernel: exact (left), least squares (right)')
    ax.set_xticks([])
    ax.set_yticks([])
    ax = fig.add_subplot(gs[1, 0])
    ax.semilogy(res['cnn']['err'], color='#1f3b73', label='CNN, %d x %d (%d par.)' % (N, N, nParam(res['cnn']['par'])))
    ax.semilogy(res['mlp']['err'], color='#7a9cc6', label='MLP, %d x %d (%d par.)' % (N, N, nParam(res['mlp']['par'])))
    ax.semilogy(np.sqrt(np.mean((TH2p - TH2) ** 2, axis=(0, 2, 3))), '--', color='#b3261e',
                label='CNN, %d x %d (transfer)' % (N, 2 * N))
    ax.set_xlabel('rollout step n (-)')
    ax.set_ylabel('RMSE over the field (K)')
    ax.set_title('Rollout error')
    ax.legend(fontsize=8)
    t = setup['Tte']
    vm = TH2[0, t].max()
    for col, (F, title) in enumerate([(TH2[0, t], 'Reference θ, %d x %d, n = %d' % (N, 2 * N, t)),
                                       (TH2p[0, t], 'CNN rollout, n = %d' % t)]):
        ax = fig.add_subplot(gs[col, 1:3])
        im = ax.imshow(F, cmap='Blues', vmin=0, vmax=vm)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label='θ (K)')
    ax = fig.add_subplot(gs[0, 3])
    im = ax.imshow(TH2p[0, t] - TH2[0, t], cmap='RdBu_r', vmin=-0.05 * vm, vmax=0.05 * vm)
    ax.set_title('Error CNN − reference (±5 % of max.)')
    fig.colorbar(im, ax=ax, label='K')
    ax = fig.add_subplot(gs[1, 3])
    ax.semilogy(res['cnn']['hist'], color='#1f3b73', label='CNN')
    ax.semilogy(res['mlp']['hist'], color='#7a9cc6', label='MLP')
    ax.set_xlabel('iteration (-)')
    ax.set_ylabel('one-step RMSE (scaled, -)')
    ax.set_title('Training')
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cnnSpace2D.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
