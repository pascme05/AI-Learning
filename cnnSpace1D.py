#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Convolutional Neural Network (CNN) in space: 1D temperature field
# File:         cnnSpace1D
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
Learning script for the convolutional neural network (CNN) [1, 2] on a 1D temperature field (level D of the learning
log). The system is a 1D conductor (FV network of N cells, adiabatic ends, cooled along its length) heated by a
moving, piecewise-constant Joule source s(x, t). The CNN learns the one-step map (θ_n, s_n) → θ_{n+1} of the field
and is then rolled out over many steps. A 1D convolution is written from scratch in NumPy (forward, backward,
Adam). The script has five parts:

    1) Convolution basics: the FV Laplacian is a convolution with the kernel [1, −2, 1]; parameters conv vs. dense
    2) Gradient check of the convolution layer (analytic vs. central finite differences)
    3) Exact reference: one-step operator Φ = exp(M) of the FV network; its rows are local (a 'physical kernel')
       and a linear convolution fitted by least squares recovers them
    4) Training: two-layer CNN vs. dense MLP on the one-step map, then rollout over 300 steps
    4b) Data efficiency: both trained on only 2 trajectories
    5) Transfer: the same CNN on a conductor of twice the length (the MLP cannot even be applied)

FV model (per time step, dimensionless; Fo = κΔt/Δx², β = cooling rate per step, s = heating per step in K):

    dθ/dn = Fo·Lθ − βθ + s          L: FV Laplacian, zero flux at both ends (mirror ghost cells)
    θ_{n+1} = Φ θ_n + Ψ s_n,         Φ = exp(M), Ψ = M⁻¹(Φ − I), M = Fo·L − βI   (exact for zero-order hold)

Convolution layer (C_in → C_out channels, kernel K, symmetric padding = zero-flux boundary condition):

    z[c_o, i] = Σ_{c_i} Σ_{k=0}^{K-1} w[c_o, c_i, k] · x[c_i, i + k − K//2] + b[c_o]

CNN (residual): θ_{n+1} = θ_n + Δ_ref · conv2(tanh(conv1([θ_n/θ_ref, s_n/s_ref])))

Inputs:     none (all settings in the section 'Settings')
Outputs:    console report, figure cnnSpace1D.png next to this file

References:
[1] Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard and L. D. Jackel, "Backpropagation
    applied to handwritten zip code recognition," Neural Computation, vol. 1, no. 4, pp. 541-551, 1989.
[2] Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition,"
    Proc. IEEE, vol. 86, no. 11, pp. 2278-2324, 1998.
[3] S. V. Patankar, Numerical Heat Transfer and Fluid Flow, Hemisphere, 1980.
[4] Z. Long, Y. Lu, X. Ma and B. Dong, "PDE-Net: Learning PDEs from data," Proc. ICML, PMLR vol. 80,
    pp. 3208-3216, 2018.
[5] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," Proc. ICLR, 2015.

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

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['N'] = 64                     # cells of the training conductor (-)
setup['Fo'] = 0.25                  # Fourier number per step κΔt/Δx² (-)
setup['beta'] = 0.05                # cooling per step Δt h/(ρ c d), τ_c = 1/β = 20 steps (-)
setup['sMax'] = 0.05                # max. heating per step of one source (K)
setup['nTraj'] = 64                 # training trajectories (-)
setup['nSmall'] = 2                 # training trajectories of the small data set (-)
setup['T'] = 200                    # steps per training trajectory (-)
setup['Tte'] = 300                  # steps of the test rollout (-)
setup['K'] = 5                      # kernel size of the convolutions (cells)
setup['C'] = 8                      # channels of the hidden convolution (-)
setup['Hmlp'] = 128                 # hidden neurons of the dense MLP (-)
setup['B'] = 32                     # batch size (snapshots)
setup['iter'] = 3000                # training iterations (-)
setup['lr'] = 3e-3                  # learning rate of Adam (-)
setup['thRef'] = 5.0                # input scale of θ (K); 1.0 gave an unstable rollout
setup['dRef'] = 0.1                 # output scale of Δθ per step (K)


#######################################################################################################################
# Physics: 1D conductor (FV network) and exact one-step operator
#######################################################################################################################
def fvOperator(N, Fo, beta):
    """
    This function builds the FV operator of the 1D conductor and its exact zero-order-hold step.
    Inputs:     1) N:       number of cells (-)
                2) Fo:      Fourier number per step (-)
                3) beta:    cooling per step (-)
    Outputs:    1) Phi:     one-step transition matrix exp(M) (N x N)
                2) Psi:     one-step source matrix M⁻¹(Φ − I) (N x N)
    """
    L = -2.0 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)
    L[0, 0] = L[-1, -1] = -1.0                                      # zero flux: ghost cell = mirror of the end cell
    M = Fo * L - beta * np.eye(N)                                   # symmetric, negative definite
    lam, V = np.linalg.eigh(M)
    Phi = V @ np.diag(np.exp(lam)) @ V.T
    Psi = V @ np.diag((np.exp(lam) - 1.0) / lam) @ V.T

    return Phi, Psi


def genField(nTraj, T, N, setup, rng):
    """
    This function generates random heating fields s (sum of 1-3 Gaussian hot spots, switched every 10-40 steps) and
    the exact temperature fields θ of the conductor (θ_0 = 0).
    Inputs:     1) nTraj, T, N: trajectories, steps, cells (-)
                2) setup:       settings
                3) rng:         numpy random generator
    Outputs:    1) S:           heating per step (nTraj x T x N, K)
                2) TH:          temperature rise (nTraj x (T+1) x N, K)
    """
    Phi, Psi = fvOperator(N, setup['Fo'], setup['beta'])
    x = np.arange(N)
    S = np.zeros((nTraj, T, N))
    TH = np.zeros((nTraj, T + 1, N))
    for b in range(nTraj):
        t = 0
        while t < T:
            n = rng.integers(10, 40)
            s = np.zeros(N)
            for _ in range(rng.integers(1, 4)):                     # 1-3 hot spots
                c, w = rng.uniform(0, N), rng.uniform(1.5, 5.0)
                s += rng.uniform(0, setup['sMax']) * np.exp(-0.5 * ((x - c) / w) ** 2)
            S[b, t:t + n] = s
            t += n
        for t in range(T):
            TH[b, t + 1] = Phi @ TH[b, t] + Psi @ S[b, t]

    return S, TH


#######################################################################################################################
# Convolution layer (NumPy)
#######################################################################################################################
def gatherIndex(N, K):
    """
    Index map of the convolution with symmetric padding: column k of output cell i reads input cell G[i, k].
    Symmetric padding (ghost cell = mirror of the end cell) is the zero-flux boundary condition of the FV model.
    Inputs:     1) N, K:    cells, kernel size (-)
    Outputs:    1) G:       index map (N x K)
    """
    p = K // 2
    j = np.arange(-p, N + p)
    j = np.where(j < 0, -j - 1, j)                                  # mirror at the left end
    j = np.where(j > N - 1, 2 * N - 1 - j, j)                       # mirror at the right end

    return np.stack([j[i:i + K] for i in range(N)])


def convForward(X, W, b):
    """
    This function computes a 1D convolution (cross-correlation, as in torch.nn.Conv1d) with symmetric padding.
    Inputs:     1) X:       input (B x C_in x N)
                2) W:       kernels (C_out x C_in x K)
                3) b:       bias (C_out)
    Outputs:    1) Z:       output (B x C_out x N)
                2) cache:   gathered input patches for the backward pass
    """
    Bn, Ci, N = X.shape
    Co, _, K = W.shape
    G = gatherIndex(N, K)
    cols = X[:, :, G].transpose(0, 2, 1, 3).reshape(Bn, N, Ci * K)  # (B x N x C_in·K), 'im2col'
    Z = cols @ W.reshape(Co, Ci * K).T + b                          # (B x N x C_out)

    return Z.transpose(0, 2, 1), (cols, G, X.shape)


def convBackward(dZ, W, cache):
    """
    This function computes the gradients of the convolution layer.
    Inputs:     1) dZ:      ∂L/∂Z (B x C_out x N)
                2) W:       kernels (C_out x C_in x K)
                3) cache:   from convForward
    Outputs:    1) dX:      ∂L/∂X (B x C_in x N)
                2) dW:      ∂L/∂W (C_out x C_in x K), summed over batch and cells (weight sharing)
                3) db:      ∂L/∂b (C_out)
    """
    cols, G, shp = cache
    Bn, Ci, N = shp
    Co, _, K = W.shape
    dZt = dZ.transpose(0, 2, 1)                                     # (B x N x C_out)
    dW = np.einsum('bno,bnk->ok', dZt, cols).reshape(Co, Ci, K)
    db = dZt.sum(axis=(0, 1))
    dcols = (dZt @ W.reshape(Co, Ci * K)).reshape(Bn, N, Ci, K).transpose(0, 2, 1, 3)
    dX = np.zeros(shp)
    for k in range(K):                                              # scatter back, incl. the mirrored ghost cells
        np.add.at(dX, (slice(None), slice(None), G[:, k]), dcols[:, :, :, k])

    return dX, dW, db


#######################################################################################################################
# CNN: two convolution layers, residual output
#######################################################################################################################
def initCnn(Ci, C, K, rng):
    """
    This function initialises the two-layer CNN (Glorot-uniform kernels, zero biases).
    Inputs:     1) Ci:      input channels (-)
                2) C:       hidden channels (-)
                3) K:       kernel size (-)
                4) rng:     numpy random generator
    Outputs:    1) par:     dict with W1 (C x Ci x K), b1, W2 (1 x C x K), b2
    """
    s1 = np.sqrt(6.0 / ((Ci + C) * K))
    s2 = np.sqrt(6.0 / ((C + 1) * K))

    return {'W1': rng.uniform(-s1, s1, (C, Ci, K)), 'b1': np.zeros(C),
            'W2': rng.uniform(-s2, s2, (1, C, K)), 'b2': np.zeros(1)}


def cnnForward(X, par):
    """
    Forward pass y = conv2(tanh(conv1(X))).
    Inputs:     1) X:       input (B x C_in x N)
                2) par:     weights (initCnn)
    Outputs:    1) Y:       output (B x 1 x N)
                2) store:   caches for the backward pass
    """
    Z1, c1 = convForward(X, par['W1'], par['b1'])
    A1 = np.tanh(Z1)
    Y, c2 = convForward(A1, par['W2'], par['b2'])

    return Y, (c1, A1, c2)


def cnnBackward(dY, store, par):
    """
    Backward pass of the two-layer CNN.
    Inputs:     1) dY:      ∂L/∂Y (B x 1 x N)
                2) store:   caches of cnnForward
                3) par:     weights (initCnn)
    Outputs:    1) grad:    dict of ∂L/∂(weights), same keys as par
    """
    c1, A1, c2 = store
    dA1, dW2, db2 = convBackward(dY, par['W2'], c2)
    _, dW1, db1 = convBackward(dA1 * (1.0 - A1 ** 2), par['W1'], c1)

    return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}


#######################################################################################################################
# Training and rollout
#######################################################################################################################
def makePairs(S, TH, setup):
    """
    This function builds the scaled one-step training pairs from the trajectories.
    Inputs:     1) S, TH:   heating and temperature (genField)
                2) setup:   settings
    Outputs:    1) X:       inputs [θ_n/θ_ref, s_n/s_ref] (M x 2 x N)
                2) Y:       targets (θ_{n+1} − θ_n)/Δ_ref (M x 1 x N)
    """
    X = np.stack([TH[:, :-1] / setup['thRef'], S / setup['sMax']], axis=2).reshape(-1, 2, S.shape[-1])
    Y = (np.diff(TH, axis=1) / setup['dRef']).reshape(-1, 1, S.shape[-1])

    return X, Y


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
            dY = 2.0 * (Yp - Yb) / Yb.size
            grad = cnnBackward(dY, store, par)
        else:
            Yp, acts = mlpForward(Xb.reshape(len(idx), -1), par)
            dY = 2.0 * (Yp - Yb[:, 0]) / Yb.size
            grad = mlpBackward(dY, acts, par)
            Yp = Yp[:, None]
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        hist.append(np.sqrt(np.mean((Yp - Yb) ** 2)))

    return par, np.array(hist)


def rollout(model, par, S, setup):
    """
    This function predicts the field autoregressively from θ_0 = 0 with the known heating S.
    Inputs:     1) model:   'cnn' or 'mlp'
                2) par:     trained weights
                3) S:       heating per step (nTraj x T x N, K)
                4) setup:   settings
    Outputs:    1) TH:      predicted temperature rise (nTraj x (T+1) x N, K)
    """
    nT, T, N = S.shape
    TH = np.zeros((nT, T + 1, N))
    for t in range(T):
        X = np.stack([TH[:, t] / setup['thRef'], S[:, t] / setup['sMax']], axis=1)
        if model == 'cnn':
            d = cnnForward(X, par)[0][:, 0]
        else:
            d = mlpForward(X.reshape(nT, -1), par)[0]
        TH[:, t + 1] = TH[:, t] + setup['dRef'] * d

    return TH


def rmse(y, yt):
    """
    Root mean squared error (K).
    Inputs:     1) y, yt:   prediction and target (same shape, K)
    Outputs:    1) RMSE (K)
    """
    return float(np.sqrt(np.mean((y - yt) ** 2)))


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    N, K = setup['N'], setup['K']

    # ==============================================================================
    # 1) Convolution basics
    # ==============================================================================
    print('=' * 100)
    print('1) Convolution basics: the FV Laplacian is a convolution with the kernel [1, -2, 1]')
    print('=' * 100)
    x = np.arange(8.0) ** 2                                         # θ_i = i², second derivative 2
    lap, _ = convForward(x[None, None], np.array([[[1.0, -2.0, 1.0]]]), np.zeros(1))
    print('%-26s %s' % ('θ', np.array2string(x, precision=1)))
    print('%-26s %s' % ('conv(θ, [1, -2, 1])', np.array2string(lap[0, 0], precision=1)))
    print('Interior cells: 2 = second derivative of i². End cells: the mirrored ghost cell (zero flux) changes the value.')
    nConv = setup['C'] * 2 * K + setup['C'] + setup['C'] * K + 1
    nDense = (2 * N) * setup['Hmlp'] + setup['Hmlp'] + setup['Hmlp'] * N + N
    print('Parameters for N = %d cells: CNN (2 -> %d -> 1 channels, K = %d) %d, dense MLP (2N -> %d -> N) %d'
          % (N, setup['C'], K, nConv, setup['Hmlp'], nDense))
    print('The CNN shares one small kernel over all cells; its size does not depend on N.')

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check of the CNN: backpropagation vs. central finite differences (B = 2, N = 7)')
    print('=' * 100)
    parC = initCnn(2, 3, 3, rng)
    Xc, Yc = rng.normal(size=(2, 2, 7)), rng.normal(size=(2, 1, 7))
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
        print('%-3s entry %-10s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                      num, rel))
    print('The input gradient dX includes the mirrored ghost cells (np.add.at), which is tested through W1.')

    # ==============================================================================
    # 3) Exact reference: the one-step operator is local
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Exact one-step operator Φ = exp(M), Fo = %.2f, β = %.3f (central row = physical kernel)'
          % (setup['Fo'], setup['beta']))
    print('=' * 100)
    Phi, Psi = fvOperator(N, setup['Fo'], setup['beta'])
    c = N // 2
    print('Φ[c, c-3 ... c+3] = %s' % np.array2string(Phi[c, c - 3:c + 4], precision=5))
    print('Ψ[c, c-3 ... c+3] = %s' % np.array2string(Psi[c, c - 3:c + 4], precision=5))
    share = np.sum(np.abs(Phi[c, c - K // 2:c + K // 2 + 1])) / np.sum(np.abs(Phi[c]))
    print('Share of the row of Φ inside a kernel of K = %d cells: %.6f' % (K, share))
    S, TH = genField(setup['nTraj'], setup['T'], N, setup, rng)
    X, Y = makePairs(S, TH, setup)
    G = gatherIndex(N, K)
    A = np.concatenate([TH[:, :-1][..., G], S[..., G]], axis=-1).reshape(-1, 2 * K)   # patches of θ and s
    wLin = np.linalg.lstsq(A, TH[:, 1:].reshape(-1), rcond=None)[0]
    print('Linear convolution fitted by least squares (no hidden layer, K = %d):' % K)
    print('  θ-kernel %s   exact Φ row %s' % (np.array2string(wLin[:K], precision=5),
                                               np.array2string(Phi[c, c - 2:c + 3], precision=5)))
    print('  s-kernel %s   exact Ψ row %s' % (np.array2string(wLin[K:], precision=5),
                                               np.array2string(Psi[c, c - 2:c + 3], precision=5)))
    mom = lambda w, o: (np.sum(w), np.sum(o ** 2 * w))
    m0, m2 = mom(wLin[:K], np.arange(K) - K // 2)
    e0, e2 = mom(Phi[c], np.arange(N) - c)
    print('Moments of the θ-kernel: sum %.5f (exact %.5f = e^-β), Σ k² w %.4f (exact %.4f ≈ 2 Fo e^-β)'
          % (m0, e0, m2, e2))
    print('The single weights differ (smooth fields hardly excite short wavelengths), but the moments, i.e. the')
    print('cooling β and the diffusion Fo, are recovered: the data contain the stencil of the physics.')

    # ==============================================================================
    # 4) Training: CNN vs. dense MLP, one-step and rollout
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Training on %d one-step pairs (N = %d), %d iterations; rollout over %d steps from θ_0 = 0'
          % (X.shape[0], N, setup['iter'], setup['Tte']))
    print('=' * 100)
    Ste, THte = genField(8, setup['Tte'], N, setup, rng)
    res = {}
    nS = setup['nSmall']
    for model in ['cnn', 'mlp', 'cnnSmall', 'mlpSmall']:
        base = model.replace('Small', '')
        par = initCnn(2, setup['C'], K, rng) if base == 'cnn' else initMlp([2 * N, setup['Hmlp'], N], rng)
        Xtr, Ytr = (X, Y) if 'Small' not in model else (X[:nS * setup['T']], Y[:nS * setup['T']])
        t0 = time.time()
        par, hist = train(base, par, Xtr, Ytr, setup, rng)
        tTr = time.time() - t0
        Xte, Yte = makePairs(Ste, THte, setup)
        if base == 'cnn':
            Yp = cnnForward(Xte, par)[0]
        else:
            Yp = mlpForward(Xte.reshape(Xte.shape[0], -1), par)[0][:, None]
        one = setup['dRef'] * rmse(Yp, Yte)
        THp = rollout(base, par, Ste, setup)
        res[model] = {'par': par, 'hist': hist, 'TH': THp, 'one': one, 'roll': rmse(THp, THte),
                      'err': np.sqrt(np.mean((THp - THte) ** 2, axis=(0, 2)))}
        print('%-4s %2d traj. (%5d pairs)  parameters %6d  train %4.1f s  one-step RMSE %.2e K  rollout RMSE %.4f K'
              % (base.upper(), Xtr.shape[0] // setup['T'], Xtr.shape[0], nParam(par), tTr, one, res[model]['roll']))
    print('Max. temperature rise: test fields %.2f K, all training data %.2f K, small training set %.2f K'
          % (np.abs(THte).max(), np.abs(TH).max(), np.abs(TH[:nS]).max()))
    print('With all data both learn the one-step map; the CNN needs %.0f times fewer parameters. The rollout error'
          % (nParam(res['mlp']['par']) / nParam(res['cnn']['par'])))
    print('is up to 1/(1 - e^-β) = %.0f times the one-step error: errors accumulate with the cooling time constant.'
          % (1.0 / (1.0 - np.exp(-setup['beta']))))
    print('With %d trajectories the CNN keeps its one-step accuracy (weight sharing: every cell is a sample),' % nS)
    print('the MLP does not; but both rollouts drift, probably into temperatures outside the small training set.')

    # ==============================================================================
    # 5) Transfer: conductor of twice the length
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Transfer: the trained CNN on a conductor of N = %d cells (not seen in training)' % (2 * N))
    print('=' * 100)
    S2, TH2 = genField(8, setup['Tte'], 2 * N, setup, rng)
    TH2p = rollout('cnn', res['cnn']['par'], S2, setup)
    print('CNN rollout RMSE on N = %d: %.4f K (N = %d: %.4f K); max. temperature rise %.2f K'
          % (2 * N, rmse(TH2p, TH2), N, res['cnn']['roll'], np.abs(TH2).max()))
    print('MLP: not applicable, its input layer has exactly 2N = %d inputs.' % (2 * N))
    print('Weight sharing makes the CNN translation-equivariant: it learned the local law, not the conductor.')

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    k = np.arange(-(K // 2), K // 2 + 1)
    kk = np.arange(-4, 5)
    ax[0].plot(kk, Phi[c, c - 4:c + 5], 'o-', color='#7a9cc6', label='exact Φ row')
    ax[0].plot(k, wLin[:K], 'x', color='#1f3b73', ms=9, mew=2, label='learned θ-kernel (linear conv)')
    ax[0].set_xlabel('neighbour offset (cells)')
    ax[0].set_ylabel('weight (-)')
    ax[0].set_title('Physical kernel of one step')
    ax[0].legend(fontsize=8)
    ax[1].semilogy(res['cnn']['hist'], color='#1f3b73', label='CNN (%d par.)' % nParam(res['cnn']['par']))
    ax[1].semilogy(res['mlp']['hist'], color='#7a9cc6', label='MLP (%d par.)' % nParam(res['mlp']['par']))
    ax[1].set_xlabel('iteration (-)')
    ax[1].set_ylabel('one-step RMSE (scaled, -)')
    ax[1].set_title('Training')
    ax[1].legend(fontsize=8)
    ax[2].plot(res['cnn']['err'], color='#1f3b73', label='CNN, N = %d' % N)
    ax[2].plot(res['mlp']['err'], color='#7a9cc6', label='MLP, N = %d' % N)
    ax[2].plot(np.sqrt(np.mean((TH2p - TH2) ** 2, axis=(0, 2))), '--', color='#b3261e', label='CNN, N = %d' % (2 * N))
    ax[2].plot(res['cnnSmall']['err'], ':', color='#1f3b73', label='CNN, %d traj.' % nS)
    ax[2].plot(res['mlpSmall']['err'], ':', color='#7a9cc6', label='MLP, %d traj.' % nS)
    ax[2].set_yscale('log')
    ax[2].set_xlabel('rollout step n (-)')
    ax[2].set_ylabel('RMSE over the field (K)')
    ax[2].set_title('Rollout error')
    ax[2].legend(fontsize=8)
    xs = np.arange(2 * N)
    for t, a in zip([50, 150, 300], [0.4, 0.7, 1.0]):
        ax[3].plot(xs, TH2[0, t], color='#7a9cc6', lw=2, alpha=a, label='reference' if t == 300 else None)
        ax[3].plot(xs, TH2p[0, t], '--', color='#1f3b73', alpha=a, label='CNN' if t == 300 else None)
        ax[3].text(xs[np.argmax(TH2[0, t])], TH2[0, t].max(), ' n = %d' % t, fontsize=8)
    ax[3].set_xlabel('cell i (-)')
    ax[3].set_ylabel('θ (K)')
    ax[3].set_title('Transfer to N = %d: snapshots' % (2 * N))
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cnnSpace1D.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
