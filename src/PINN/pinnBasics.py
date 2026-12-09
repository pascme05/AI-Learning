#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Physics-informed neural network (PINN) for the heat equation of the line cut
# File:         pinnBasics
# Date:         09.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.1
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Learning script for physics-informed neural networks [1, 2] (level C/D of the learning log): an MLP θ̂(x, t) of
space and time is trained so that it satisfies the heat equation of the line cut of the reference plate (copper
spreader on a cold plate, 1D view), written from scratch in NumPy. The derivatives θ_t, θ_x, θ_xx that the residual
needs are propagated through the network in forward mode, and the gradient of the loss with respect to the weights
is computed by backpropagation through this extended forward pass. Five parts:

    1) Derivatives of the network w.r.t. its inputs (forward mode) vs. finite differences
    2) Gradient check of the PINN loss w.r.t. the weights and the unknown cooling (backpropagation vs. finite
       differences)
    3) Forward problem: the field θ(x, t) from the equation alone (no data), compared with the exact cosine series
    4) Inverse problem: the heat transfer coefficient h estimated from 4 noisy sensors plus the equation
    5) The same 4 sensors without the equation (data-only MLP): field error between the sensors
    M) Mission profile (mission.py): a PINN trained on the common loss profile with the two hot spots of the line
       cut (source g(ξ) P(t)); 0D mean over time and error map x × t

Heat equation of the line cut (insulated ends, θ = 0 at t = 0), in the scaled variables ξ = x/L, η = t/t_end:

    u_η = a u_ξξ − b u + c g(ξ),     a = κ t_end / L²,   b = t_end / τ_c = h t_end / (ρ c d),   u = θ / θ_ref
    hard initial condition [3]:      u(ξ, η) = η N(ξ, η)
    loss:                            L = mean(r²) + w_b mean(u_ξ(0)² + u_ξ(1)²) (+ w_d mean((u − u_s)²))

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py and dnnBasics.py in the same folder
Outputs:    console report, figure pinnBasics.png next to this file

References:
[1] M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for
    solving forward and inverse problems involving nonlinear partial differential equations," Journal of
    Computational Physics, vol. 378, pp. 686-707, 2019.
[2] G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang and L. Yang, "Physics-informed machine
    learning," Nature Reviews Physics, vol. 3, no. 6, pp. 422-440, 2021.
[3] I. E. Lagaris, A. Likas and D. I. Fotiadis, "Artificial neural networks for solving ordinary and partial
    differential equations," IEEE Transactions on Neural Networks, vol. 9, no. 5, pp. 987-1000, 1998.
[4] S. Wang, Y. Teng and P. Perdikaris, "Understanding and mitigating gradient flow pathologies in
    physics-informed neural networks," SIAM Journal on Scientific Computing, vol. 43, no. 5, pp. A3055-A3081, 2021.

V1.0: 09.12.2026, Pascal Schirmer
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
from src.auxilary import adamStep
from src.DNN.dnnBasics import initMlp, mlpForward, mlpBackward, nParam


#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['N'] = 32                     # cells of the line cut, L = N Δx = 128 mm (-)
setup['Fo'] = 0.25                  # Fourier number per step and cell of the reference plate (-)
setup['beta'] = 0.05                # cooling per step of the reference plate, Δt / τ_c (-)
setup['dt'] = 34.4e-3               # time step of the reference plate (s)
setup['dx'] = 4e-3                  # cell size of the reference plate (m)
setup['rhoCd'] = 8933 * 385 * 1e-3  # heat capacity per area of the copper spreader ρ c d (J/(m²K))
setup['steps'] = 60                 # simulated time t_end in steps (3 τ_c = 2.06 s) (-)
setup['sMax'] = 0.05                # peak heating per step of the hot spot, q'' = 5 kW/m² (K)
setup['xc'] = 0.4                   # centre of the hot spot, ξ = x / L (-)
setup['w'] = 3.0                    # width (standard deviation) of the Gaussian hot spot (cells) (-)
setup['hidden'] = [32, 32, 32]      # hidden layers of the MLP N(ξ, η) (tanh) (-)
setup['nCol'] = 1000                # collocation points per iteration, resampled (-)
setup['nBc'] = 100                  # boundary points per iteration (-)
setup['wBc'] = 1.0                  # weight of the boundary loss (-)
setup['wData'] = 10.0               # weight of the sensor loss in the inverse problem (-)
setup['sensors'] = [0.15, 0.4, 0.6, 0.85]   # sensor positions ξ of the inverse problem (-)
setup['nTime'] = 20                 # samples per sensor (-)
setup['noise'] = 0.01               # sensor noise, standard deviation (K)
setup['iter'] = 6000                # training iterations (-)
setup['lr'] = 2e-3                  # learning rate of Adam (-)


#######################################################################################################################
# Exact reference: cosine series of the line cut
#######################################################################################################################
def coeffs(setup):
    """
    This function returns the scaled coefficients a, b, c of the heat equation u_η = a u_ξξ − b u + c g(ξ).
    Inputs:     1) setup:   settings
    Outputs:    1) a, b, c: diffusion, cooling and source coefficient (-)
    """
    T, N = setup['steps'], setup['N']
    a = setup['Fo'] * T / N ** 2                                    # κ t_end / L²  (Fo = κ Δt / Δx²)
    b = setup['beta'] * T                                           # t_end / τ_c
    c = setup['sMax'] * T                                           # q'' t_end / (ρ c d θ_ref), θ_ref = 1 K

    return a, b, c


def source(xi, setup):
    """
    Shape of the hot spot g(ξ) (peak 1).
    Inputs:     1) xi:      positions ξ (-)
                2) setup:   settings
    Outputs:    1) g:       source shape (-)
    """
    return np.exp(-0.5 * ((xi - setup['xc']) * setup['N'] / setup['w']) ** 2)


def exact(xi, eta, setup, b=None, nModes=200):
    """
    This function evaluates the exact solution of the line cut as a cosine series (insulated ends, θ = 0 at t = 0):
    u = Σ_n c g_n / λ_n (1 − exp(−λ_n η)) cos(nπξ),  λ_n = a (nπ)² + b.
    Inputs:     1) xi, eta: positions and times (same shape) (-)
                2) setup:   settings
                3) b:       cooling coefficient (default: from setup)
                4) nModes:  number of cosine modes (-)
    Outputs:    1) u:       scaled temperature θ / 1 K (-)
    """
    a, b0, c = coeffs(setup)
    b = b0 if b is None else b
    xf = (np.arange(4096) + 0.5) / 4096
    n = np.arange(nModes)
    gn = (np.cos(np.pi * n[:, None] * xf[None, :]) * source(xf, setup)[None, :]).mean(axis=1) * np.where(n == 0, 1, 2)
    lam = a * (np.pi * n) ** 2 + b
    amp = c * gn / lam
    return sum(amp[k] * (1.0 - np.exp(-lam[k] * eta)) * np.cos(np.pi * n[k] * xi) for k in range(nModes))


#######################################################################################################################
# MLP with forward-mode input derivatives
#######################################################################################################################
def pinnForward(X, par):
    """
    This function computes the MLP N(ξ, η) (tanh) and, in forward mode, its derivatives N_η, N_ξ, N_ξξ. The inputs are
    scaled to [-1, 1]: ξ' = 2ξ − 1, η' = 2η − 1.
    Inputs:     1) X:       points (n x 2), columns ξ, η
                2) par:     weights (initMlp, sizes [2, ..., 1])
    Outputs:    1) out:     dict N, Nt, Nx, Nxx (n x 1 each)
                2) store:   values and derivatives per layer for the backward pass
    """
    nL = len(par) // 2
    n = X.shape[0]
    a = 2.0 * X - 1.0
    aT = np.tile([0.0, 2.0], (n, 1))
    aX = np.tile([2.0, 0.0], (n, 1))
    aXX = np.zeros((n, 2))
    store = [(a, aT, aX, aXX, None)]
    for l in range(1, nL):
        W, bb = par['W%d' % l], par['b%d' % l]
        z, zT, zX, zXX = a @ W.T + bb, aT @ W.T, aX @ W.T, aXX @ W.T
        s = np.tanh(z)
        s1 = 1.0 - s ** 2
        s2 = -2.0 * s * s1
        a, aT, aX, aXX = s, s1 * zT, s1 * zX, s2 * zX ** 2 + s1 * zXX
        store.append((a, aT, aX, aXX, (s, s1, s2, zT, zX, zXX)))
    W, bb = par['W%d' % nL], par['b%d' % nL]
    out = {'N': a @ W.T + bb, 'Nt': aT @ W.T, 'Nx': aX @ W.T, 'Nxx': aXX @ W.T}

    return out, store


def pinnBackward(dOut, store, par):
    """
    This function backpropagates the gradients w.r.t. N, N_η, N_ξ, N_ξξ through the extended forward pass.
    Inputs:     1) dOut:    dict of ∂L/∂N, ∂L/∂N_η, ∂L/∂N_ξ, ∂L/∂N_ξξ (n x 1 each)
                2) store:   from pinnForward
                3) par:     weights
    Outputs:    1) grad:    dict of ∂L/∂(weights)
    """
    nL = len(par) // 2
    grad = {}
    d = [dOut['N'], dOut['Nt'], dOut['Nx'], dOut['Nxx']]
    for l in range(nL, 0, -1):
        W = par['W%d' % l]
        a, aT, aX, aXX, _ = store[l - 1]
        grad['W%d' % l] = d[0].T @ a + d[1].T @ aT + d[2].T @ aX + d[3].T @ aXX
        grad['b%d' % l] = d[0].sum(axis=0)
        if l == 1:
            break
        da, daT, daX, daXX = d[0] @ W, d[1] @ W, d[2] @ W, d[3] @ W
        s, s1, s2, zT, zX, zXX = store[l - 1][4]
        ds1 = daT * zT + daX * zX + daXX * zXX
        ds2 = daXX * zX ** 2
        ds = da - 2.0 * s * ds1 + (-2.0 + 6.0 * s ** 2) * ds2       # s1 = 1 − s², s2 = −2s + 2s³
        d = [ds * s1, daT * s1, daX * s1 + 2.0 * daXX * s2 * zX, daXX * s1]

    return grad


#######################################################################################################################
# PINN loss
#######################################################################################################################
def pinnLoss(par, logB, pts, setup, wData=0.0, data=None, src=None):
    """
    This function computes the PINN loss and its gradients w.r.t. the weights and log b.
    Inputs:     1) par:     weights of N(ξ, η)
                2) logB:    logarithm of the cooling coefficient b (trainable in the inverse problem)
                3) pts:     dict of collocation points 'col' (n x 2) and boundary points 'bc' (m x 2)
                4) setup:   settings
                5) wData:   weight of the sensor loss (0: no data)
                6) data:    (points (k x 2), measured u (k x 1)) or None
                7) src:     function of the points (n x 2) returning the source g(ξ) P(η) (n x 1); default: the
                            constant hot spot g(ξ)
    Outputs:    1) L:       total loss and its parts (dict)
                2) grad:    gradients (dict, incl. 'logB')
    """
    a, _, c = coeffs(setup)
    b = np.exp(logB)
    X = [pts['col'], pts['bc']] + ([data[0]] if data is not None else [])
    sizes = [x.shape[0] for x in X]
    out, store = pinnForward(np.vstack(X), par)
    eta = np.vstack(X)[:, 1:2]
    i0, i1 = sizes[0], sizes[0] + sizes[1]
    dOut = {k: np.zeros_like(v) for k, v in out.items()}
    # residual r = u_η − a u_ξξ + b u − c g,  u = η N
    N, Nt, Nxx, e = out['N'][:i0], out['Nt'][:i0], out['Nxx'][:i0], eta[:i0]
    q = source(pts['col'][:, :1], setup) if src is None else src(pts['col'])
    r = N + e * Nt - a * e * Nxx + b * e * N - c * q
    Lr = np.mean(r ** 2)
    g = 2.0 * r / i0
    dOut['N'][:i0] = g * (1.0 + b * e)
    dOut['Nt'][:i0] = g * e
    dOut['Nxx'][:i0] = -a * g * e
    dLogB = np.sum(g * e * N) * b
    # boundary u_ξ = η N_ξ = 0 at ξ = 0 and 1
    ux = eta[i0:i1] * out['Nx'][i0:i1]
    Lb = np.mean(ux ** 2)
    dOut['Nx'][i0:i1] = setup['wBc'] * 2.0 * ux / sizes[1] * eta[i0:i1]
    # sensors
    Ld = 0.0
    if data is not None:
        ud = eta[i1:] * out['N'][i1:]
        Ld = np.mean((ud - data[1]) ** 2)
        dOut['N'][i1:] = wData * 2.0 * (ud - data[1]) / sizes[2] * eta[i1:]
    grad = pinnBackward(dOut, store, par)
    grad['logB'] = np.array(dLogB)

    return {'L': Lr + setup['wBc'] * Lb + wData * Ld, 'r': Lr, 'bc': Lb, 'data': Ld}, grad


def samplePoints(setup, rng):
    """
    Random collocation points in (0, 1)² and boundary points at ξ = 0 and 1.
    Inputs:     1) setup:   settings
                2) rng:     numpy random generator
    Outputs:    1) pts:     dict 'col' (nCol x 2), 'bc' (nBc x 2)
    """
    col = rng.uniform(0.0, 1.0, (setup['nCol'], 2))
    bc = np.column_stack([np.repeat([0.0, 1.0], setup['nBc'] // 2), rng.uniform(0.0, 1.0, setup['nBc'])])

    return {'col': col, 'bc': bc}


def predict(par, xi, eta):
    """
    Scaled temperature u = η N(ξ, η) on a grid.
    Inputs:     1) par:     weights
                2) xi, eta: positions and times (same shape)
    Outputs:    1) u:       prediction (same shape)
    """
    X = np.column_stack([xi.ravel(), eta.ravel()])
    out, _ = pinnForward(X, par)

    return (X[:, 1:2] * out['N']).reshape(xi.shape)


def trainPinn(setup, rng, inverse=False, data=None, bInit=None, src=None):
    """
    This function trains the PINN (forward or inverse problem) with Adam and cosine decay.
    Inputs:     1) setup:   settings
                2) rng:     numpy random generator
                3) inverse: True: b is trained together with the weights
                4) data:    sensor data (points, u) or None
                5) bInit:   initial guess of b (inverse problem)
                6) src:     source function of the points (pinnLoss), default: constant hot spot
    Outputs:    1) par:     trained weights
                2) logB:    final log b
                3) hist:    dict of loss parts and b per iteration
    """
    par = initMlp([2] + setup['hidden'] + [1], rng)
    logB = np.log(coeffs(setup)[1] if bInit is None else bInit)
    par['logB'] = np.array(logB)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = {'r': [], 'bc': [], 'data': [], 'b': []}
    for n in range(setup['iter']):
        net = {k: v for k, v in par.items() if k != 'logB'}
        L, grad = pinnLoss(net, float(par['logB']), samplePoints(setup, rng), setup,
                           setup['wData'] if data is not None else 0.0, data, src)
        if not inverse:
            grad['logB'] = np.array(0.0)
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        for k in ['r', 'bc', 'data']:
            hist[k].append(L[k])
        hist['b'].append(float(np.exp(par['logB'])))
    logB = float(par.pop('logB'))

    return par, logB, {k: np.array(v) for k, v in hist.items()}


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    a, b, c = coeffs(setup)
    hTrue = b * setup['rhoCd'] / (setup['steps'] * setup['dt'])
    tEnd = setup['steps'] * setup['dt']
    xg, eg = np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 61))
    uEx = exact(xg, eg, setup)

    # ==============================================================================
    # 1) Input derivatives in forward mode
    # ==============================================================================
    print('=' * 100)
    print('1) Derivatives of N(ξ, η) w.r.t. its inputs: forward mode vs. central finite differences')
    print('=' * 100)
    par = initMlp([2] + setup['hidden'] + [1], rng)
    X = rng.uniform(0, 1, (5, 2))
    out, _ = pinnForward(X, par)
    eps = 1e-4
    f = lambda Z: pinnForward(Z, par)[0]['N']
    dx, dt = np.array([[eps, 0.0]]), np.array([[0.0, eps]])
    fdT = (f(X + dt) - f(X - dt)) / (2 * eps)
    fdX = (f(X + dx) - f(X - dx)) / (2 * eps)
    fdXX = (f(X + dx) - 2 * f(X) + f(X - dx)) / eps ** 2
    for name, an, fd in [('N_η', out['Nt'], fdT), ('N_ξ', out['Nx'], fdX), ('N_ξξ', out['Nxx'], fdXX)]:
        print('%-5s forward mode %s' % (name, np.array2string(an.ravel(), precision=5)))
        print('      finite diff. %s   max. abs. difference %.1e' % (np.array2string(fd.ravel(), precision=5),
                                                                      np.abs(an - fd).max()))
    print('Network %s: %d weights' % ([2] + setup['hidden'] + [1], nParam(par)))

    # ==============================================================================
    # 2) Gradient check of the loss
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check of the PINN loss (residual + boundary + sensors) w.r.t. weights and log b')
    print('=' * 100)
    sm = dict(setup, nCol=40, nBc=10, hidden=[6, 6])
    parC = initMlp([2, 6, 6, 1], rng)
    for k in parC:
        parC[k] = parC[k] + 0.1 * rng.standard_normal(parC[k].shape)
    pts = samplePoints(sm, rng)
    dat = (rng.uniform(0, 1, (8, 2)), rng.uniform(0, 1, (8, 1)))
    _, grad = pinnLoss(parC, np.log(b), pts, sm, 2.0, dat)
    worst = 0.0
    for k in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'logB']:
        idx = tuple(int(rng.integers(0, s)) for s in np.shape(grad[k]))
        if k == 'logB':
            lp = pinnLoss(parC, np.log(b) + 1e-6, pts, sm, 2.0, dat)[0]['L']
            lm = pinnLoss(parC, np.log(b) - 1e-6, pts, sm, 2.0, dat)[0]['L']
            an = float(grad[k])
        else:
            old = parC[k][idx]
            parC[k][idx] = old + 1e-6
            lp = pinnLoss(parC, np.log(b), pts, sm, 2.0, dat)[0]['L']
            parC[k][idx] = old - 1e-6
            lm = pinnLoss(parC, np.log(b), pts, sm, 2.0, dat)[0]['L']
            parC[k][idx] = old
            an = grad[k][idx]
        num = (lp - lm) / 2e-6
        rel = abs(num - an) / max(abs(num) + abs(an), 1e-12)
        worst = max(worst, rel)
        print('%-4s entry %-8s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), an, num, rel))
    print('Largest relative error: %.1e' % worst)

    # ==============================================================================
    # 3) Forward problem
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Forward problem: θ(x, t) from the heat equation alone (no data), %d iterations' % setup['iter'])
    print('=' * 100)
    print('Line cut L = %.0f mm, t_end = %.2f s = %d steps; a = κ t_end/L² = %.4f, b = t_end/τ_c = %.2f, c = %.2f'
          % (setup['N'] * setup['dx'] * 1e3, tEnd, setup['steps'], a, b, c))
    print('Hot spot at ξ = %.2f, width %.0f mm (σ); exact peak at t_end: %.3f K' % (setup['xc'], setup['w'] * 4,
                                                                                    uEx[-1].max()))
    t0 = time.time()
    parF, _, histF = trainPinn(setup, rng)
    tF = time.time() - t0
    uF = predict(parF, xg, eg)
    errF = np.sqrt(np.mean((uF - uEx) ** 2))
    print('PINN: train %.1f s, residual loss %.2e -> %.2e, boundary loss %.1e' % (tF, histF['r'][:50].mean(),
                                                                              histF['r'][-50:].mean(),
                                                                              histF['bc'][-50:].mean()))
    print('Field RMSE vs. exact: %.4f K;  max. error %.4f K;  error of the peak at t_end %.4f K'
          % (errF, np.abs(uF - uEx).max(), uF[-1].max() - uEx[-1].max()))

    # ==============================================================================
    # 4) Inverse problem: estimate h
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Inverse problem: h from %d sensors x %d samples (noise %.0f mK) + the equation'
          % (len(setup['sensors']), setup['nTime'], setup['noise'] * 1e3))
    print('=' * 100)
    sx, st = np.meshgrid(setup['sensors'], np.linspace(1.0 / setup['nTime'], 1.0, setup['nTime']))
    dPts = np.column_stack([sx.ravel(), st.ravel()])
    dU = exact(dPts[:, 0], dPts[:, 1], setup)[:, None] + setup['noise'] * rng.standard_normal((dPts.shape[0], 1))
    bInit = 0.5 * b
    t0 = time.time()
    parI, logB, histI = trainPinn(setup, rng, inverse=True, data=(dPts, dU), bInit=bInit)
    tI = time.time() - t0
    hEst = np.exp(logB) * setup['rhoCd'] / tEnd
    uI = predict(parI, xg, eg)
    errI = np.sqrt(np.mean((uI - uEx) ** 2))
    print('True h = %.0f W/(m²K) (b = %.2f); initial guess %.0f W/(m²K)' % (hTrue, b, 0.5 * hTrue))
    print('Estimated h = %.0f W/(m²K) (b = %.3f), error %.1f %%;  train %.1f s'
          % (hEst, np.exp(logB), 100 * (hEst / hTrue - 1), tI))
    print('Field RMSE vs. exact: %.4f K;  sensor RMSE %.4f K (noise %.4f K)'
          % (errI, np.sqrt(histI['data'][-50:].mean()), setup['noise']))

    # ==============================================================================
    # 5) Data-only MLP on the same sensors
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) The same %d sensor values without the equation (MLP, same size, MSE on the data only)'
          % dPts.shape[0])
    print('=' * 100)
    parD = initMlp([2] + setup['hidden'] + [1], rng)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in parD.items()},
             'v': {k: np.zeros_like(v) for k, v in parD.items()}}
    Xd = 2.0 * dPts - 1.0
    for n in range(setup['iter']):
        y, acts = mlpForward(Xd, parD)
        u = dPts[:, 1:2] * y
        grad = mlpBackward(2.0 * (u - dU) / len(dU) * dPts[:, 1:2], acts, parD)
        adamStep(parD, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
    yD, _ = mlpForward(2.0 * np.column_stack([xg.ravel(), eg.ravel()]) - 1.0, parD)
    uD = (eg.ravel()[:, None] * yD).reshape(xg.shape)
    errD = np.sqrt(np.mean((uD - uEx) ** 2))
    print('Data-only MLP: sensor RMSE %.4f K, field RMSE vs. exact %.4f K, max. error %.4f K'
          % (np.sqrt(np.mean((dPts[:, 1:2] * mlpForward(Xd, parD)[0] - dU) ** 2)), errD, np.abs(uD - uEx).max()))
    print('PINN (inverse):  field RMSE %.4f K  ->  the equation fills the space between the sensors' % errI)

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    sM = dict(setup, steps=ms.T)
    aM, bM, cM = coeffs(sM)
    Lmm = setup['N'] * setup['dx'] * 1e3
    Pm = ms.profile()
    gM = lambda xi: sum(w * np.exp(-0.5 * ((xi - c0) * Lmm / sig) ** 2) for c0, sig, w in ms.SPOTS)
    src = lambda X: gM(X[:, :1]) * Pm[np.minimum((X[:, 1:2] * ms.T).astype(int), ms.T - 1)]
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): PINN trained on the heat equation with the source g(ξ) P(t), %d steps '
          '(%.1f s); a = %.4f, b = %.1f, c = %.1f' % (ms.T, ms.T * setup['dt'], aM, bM, cM))
    print('=' * 100)
    t0 = time.time()
    parM, _, histM = trainPinn(sM, rng, src=src)
    xf = (np.arange(4096) + 0.5) / 4096
    n = np.arange(200)
    gn = (np.cos(np.pi * n[:, None] * xf[None]) * gM(xf)[None]).mean(axis=1) * np.where(n == 0, 1, 2)
    lam = aM * (np.pi * n) ** 2 + bM
    Em, Fm = np.exp(-lam / ms.T), (1.0 - np.exp(-lam / ms.T)) / lam
    xi = (np.arange(setup['N']) + 0.5) / setup['N']
    cs = np.cos(np.pi * np.outer(n, xi))
    un, Um = np.zeros(len(n)), np.zeros((ms.T + 1, setup['N']))
    for k in range(ms.T):                                           # exact modes, zero-order hold per step
        un = Em * un + Fm * cM * gn * Pm[k]
        Um[k + 1] = un @ cs
    xgM, egM = np.meshgrid(xi, np.arange(ms.T + 1) / ms.T)
    Up = predict(parM, xgM, egM)
    uSS = cM * gM(xf).mean() / bM                                   # steady mean at P = 1
    y0 = ms.ref0D(Pm)
    preds = {'PINN (equation only)': Up.mean(axis=1) / uSS}
    print('Train %.1f s, residual loss %.2e; field RMSE %.4f K, max. error %.4f K (max. θ %.3f K)'
          % (time.time() - t0, histM['r'][-50:].mean(), np.sqrt(np.mean((Up - Um) ** 2)), np.abs(Up - Um).max(),
             Um.max()))
    ms.report(y0, preds)
    ms.save('pinnBasics', y0=y0, P=Pm, y0D=preds, err1D={'PINN (equation only)': Up - Um}, th1D=Um)
    ms.figure('pinnBasics', Pm, y0, preds, fields={'PINN (equation only)': Up - Um}, kind='1D', extent=Lmm)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    xmm = xg[0] * setup['N'] * setup['dx'] * 1e3
    ts = eg[:, 0] * tEnd
    im = ax[0].pcolormesh(xmm, ts, uEx, cmap='Blues', shading='auto')
    fig.colorbar(im, ax=ax[0], label='θ exact (K)')
    ax[0].plot(np.array(setup['sensors']) * xmm[-1], [tEnd * 1.0] * len(setup['sensors']), 'v', color='#b3261e',
               ms=8, label='sensors (inverse problem)')
    ax[0].set_xlabel('x (mm)')
    ax[0].set_ylabel('t (s)')
    ax[0].set_title('Exact field of the line cut')
    ax[0].legend(fontsize=8, loc='lower right')
    im = ax[1].pcolormesh(xmm, ts, uF - uEx, cmap='RdBu_r', shading='auto',
                          vmin=-np.abs(uF - uEx).max(), vmax=np.abs(uF - uEx).max())
    fig.colorbar(im, ax=ax[1], label='error (K)')
    ax[1].set_xlabel('x (mm)')
    ax[1].set_ylabel('t (s)')
    ax[1].set_title('PINN error, equation only')
    for k, ls in [(10, ':'), (20, '--'), (60, '-')]:
        ax[2].plot(xmm, uEx[k], ls, color='#7a9cc6', lw=2.5, label='exact, t = %.2f s' % ts[k] if k == 60 else None)
        ax[2].plot(xmm, uI[k], ls, color='#1f3b73', lw=1.2, label='PINN inverse' if k == 60 else None)
        ax[2].plot(xmm, uD[k], ls, color='#b3261e', lw=1.2, label='data-only MLP' if k == 60 else None)
    ax[2].plot(np.array(setup['sensors']) * xmm[-1], dU[-len(setup['sensors']):, 0], 'v', color='#b3261e', ms=7)
    ax[2].set_xlabel('x (mm)')
    ax[2].set_ylabel('θ (K)')
    ax[2].set_title('Profiles at t = 0.34, 0.69, 2.06 s')
    ax[2].legend(fontsize=8)
    ax[3].plot(np.array(histI['b']) * setup['rhoCd'] / tEnd, color='#1f3b73', label='estimate (inverse PINN)')
    ax[3].axhline(hTrue, color='#b3261e', ls='--', label='true h')
    ax[3].set_xlabel('iteration (-)')
    ax[3].set_ylabel('h (W/(m²K))')
    ax[3].set_title('Inverse problem: heat transfer coefficient')
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/pinnBasics.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
