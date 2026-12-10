#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Flat minima and sharpness-aware minimisation (SAM)
# File:         flatMinima
# Date:         09.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Learning script for flat minima [1, 2] and sharpness-aware minimisation (SAM) [3]. The MLP of dnnBasics.py (window
W = 40, hidden [32, 32], 2401 weights) is trained on a deliberately small and noisy data set of the RC task of the
reference plate (4 sequences of 100 steps = 400 windows, sensor noise σ = 0.03 K on the labels), so that the network
can fit the noise and the choice of the minimum matters. All optimisers use plain (S)GD steps, so that the step size
η and the curvature can be compared directly. The script has six parts:

    1) Sharp and flat minima on a 1D toy loss: a shift between training and test loss hurts the sharp minimum more
    2) Hessian check: largest eigenvalue by power iteration with Hessian-vector products vs. the full Hessian
    3) Training of four optimisers (GD η = 0.1, GD η = 0.02, SGD batch 16, SAM ρ = 0.05), 3 seeds each:
       train/test RMSE and the sharpness λ_max over the iterations, compared with the stability limit 2/η of GD
    4) Loss landscape along filter-normalised random directions [4]
    5) Robustness: test RMSE under random relative perturbations of all weights
    6) SAM radius sweep ρ = 0 ... 0.2
    M) Mission profile (mission.py): the trained models on the common loss profile, 0D output over time

Sharpness measures (L: training loss, w: weights, H = ∇²L(w)):

    λ_max = max eigenvalue of H                                         (curvature in the sharpest direction)
    S_ρ   = max_{‖ε‖ ≤ ρ} L(w + ε) − L(w) ≈ ρ ‖∇L‖ + ρ²/2 λ_max         (SAM sharpness)
    H v   ≈ (∇L(w + h v) − ∇L(w − h v)) / (2h)                         (Hessian-vector product, two gradients)

SAM step [3]:  ε = ρ ∇L(w) / ‖∇L(w)‖,   w ← w − η ∇L(w + ε)
GD on a quadratic is stable only for λ_max < 2/η, so the step size bounds the sharpness that GD can settle in [5].

Inputs:     none (all settings in the section 'Settings'); run from the repository root: python -m src.SAM.flatMinima
Outputs:    console report, figures results/figures/flatMinima.png and flatMinima_mission.png,
            mission result src/Profile/mission/flatMinima.npz

References:
[1] S. Hochreiter and J. Schmidhuber, "Flat minima," Neural Computation, vol. 9, no. 1, pp. 1-42, 1997.
[2] N. S. Keskar, D. Mudigere, J. Nocedal, M. Smelyanskiy and P. T. P. Tang, "On large-batch training for deep
    learning: generalization gap and sharp minima," Proc. ICLR, 2017.
[3] P. Foret, A. Kleiner, H. Mobahi and B. Neyshabur, "Sharpness-aware minimization for efficiently improving
    generalization," Proc. ICLR, 2021.
[4] H. Li, Z. Xu, G. Taylor, C. Studer and T. Goldstein, "Visualizing the loss landscape of neural nets," Proc.
    NeurIPS, 2018.
[5] J. M. Cohen, S. Kaur, Y. Li, J. Z. Kolter and A. Talwalkar, "Gradient descent on neural networks typically occurs
    at the edge of stability," Proc. ICLR, 2021.
[6] L. Dinh, R. Pascanu, S. Bengio and Y. Bengio, "Sharp minima can generalize for deep nets," Proc. ICML, 2017.
[7] B. A. Pearlmutter, "Fast exact multiplication by the Hessian," Neural Computation, vol. 6, no. 1, pp. 147-160,
    1994.

V1.0: 09.12.2026, Pascal Schirmer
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
from src.Profile import mission as ms
from src.physics import genThermal
from src.auxilary import makeWindows, rmse, mseLoss
from src.DNN.dnnBasics import initMlp, mlpForward, mlpBackward, nParam

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed of the data (-)
setup['seeds'] = [1, 2, 3]          # seeds of the weight initialisation and batches (-)
setup['W'] = 40                     # input window of the MLP (samples), 2τ
setup['hidden'] = [32, 32]          # neurons per hidden layer (-)
setup['tau'] = 20.0                 # thermal time constant of the RC task (samples), τ_c of the plate
setup['Rth'] = 1.0                  # thermal resistance of the RC task (K/W)
setup['nTr'] = 4                    # training sequences (-), small on purpose
setup['T'] = 100                    # training sequence length (samples)
setup['noise'] = 0.03               # sensor noise on the training labels (K)
setup['nTe'] = 64                   # test sequences, clean, length 2T (-)
setup['iter'] = 20000               # iterations of every optimiser (-)
setup['eval'] = 1000                # evaluation interval of λ_max (iterations)
setup['opt'] = {'GD, η = 0.1': {'lr': 0.1, 'B': None, 'rho': 0.0},
                'GD, η = 0.02': {'lr': 0.02, 'B': None, 'rho': 0.0},
                'SGD, η = 0.1, B = 16': {'lr': 0.1, 'B': 16, 'rho': 0.0},
                'SAM, η = 0.1, ρ = 0.05': {'lr': 0.1, 'B': None, 'rho': 0.05}}   # optimisers of part 3
setup['nPow'] = 30                  # power iterations for λ_max (-)
setup['hHv'] = 1e-4                 # step of the finite-difference Hessian-vector product (-)
setup['nDir'] = 5                   # random directions of the loss landscape (-)
setup['alpha'] = np.linspace(-1.0, 1.0, 41)          # step along a filter-normalised direction (-)
setup['sigW'] = [0.0, 0.02, 0.05, 0.1, 0.2]          # relative weight perturbations of part 5 (-)
setup['nPert'] = 20                 # perturbations per level (-)
setup['rhoSweep'] = [0.0, 0.02, 0.05, 0.1, 0.2]      # SAM radii of part 6 (-)


#######################################################################################################################
# Loss, gradient and curvature
#######################################################################################################################
def lossGrad(par, X, Y):
    """
    This function computes the MSE loss and its gradient for the MLP of dnnBasics.py.
    Inputs:     1) par:     weights (dict)
                2) X, Y:    windows (N x W) and labels (N x 1)
    Outputs:    1) L:       loss (K²)
                2) grad:    gradient (dict)
    """
    Yp, acts = mlpForward(X, par)
    L, dY = mseLoss(Yp, Y)

    return L, mlpBackward(dY, acts, par)


def dot(a, b):
    """
    Inner product of two weight dicts.
    Inputs:     1) a, b:    dicts with the same keys and shapes
    Outputs:    1) value
    """
    return float(sum(np.sum(a[k] * b[k]) for k in a))


def hvp(par, v, X, Y, h):
    """
    This function computes the Hessian-vector product H v by a central difference of two gradients [7].
    Inputs:     1) par:     weights (dict)
                2) v:       direction (dict, unit norm)
                3) X, Y:    data
                4) h:       step (-)
    Outputs:    1) Hv:      dict
    """
    gP = lossGrad({k: par[k] + h * v[k] for k in par}, X, Y)[1]
    gM = lossGrad({k: par[k] - h * v[k] for k in par}, X, Y)[1]

    return {k: (gP[k] - gM[k]) / (2.0 * h) for k in par}


def lamMax(par, X, Y, setup, rng):
    """
    This function estimates the largest eigenvalue of the Hessian by power iteration with Hessian-vector products.
    Inputs:     1) par:     weights (dict)
                2) X, Y:    data
                3) setup:   settings (nPow, hHv)
                4) rng:     numpy random generator
    Outputs:    1) lam:     λ_max (K² per unit weight²)
    """
    v = {k: rng.normal(size=p.shape) for k, p in par.items()}
    lam = 0.0
    for _ in range(setup['nPow']):
        n = np.sqrt(dot(v, v))
        v = {k: x / n for k, x in v.items()}
        Hv = hvp(par, v, X, Y, setup['hHv'])
        lam = dot(Hv, v)                                            # Rayleigh quotient v^T H v
        v = Hv

    return lam


def samSharp(par, X, Y, rho):
    """
    This function evaluates the first-order SAM sharpness S_ρ = L(w + ε) − L(w), ε = ρ ∇L / ‖∇L‖.
    Inputs:     1) par:     weights (dict)
                2) X, Y:    data
                3) rho:     radius (-)
    Outputs:    1) S:       sharpness (K²)
    """
    L, g = lossGrad(par, X, Y)
    gn = np.sqrt(dot(g, g)) + 1e-12
    Le = lossGrad({k: par[k] + rho * g[k] / gn for k in par}, X, Y)[0]

    return Le - L


#######################################################################################################################
# Training
#######################################################################################################################
def trainOpt(opt, X, Y, Xte, Yte, setup, seed):
    """
    This function trains the MLP with (S)GD or SAM and records the training RMSE, test RMSE and λ_max.
    Inputs:     1) opt:         optimiser settings (lr, B, rho)
                2) X, Y:        training windows and noisy labels
                3) Xte, Yte:    test windows and clean labels
                4) setup:       settings
                5) seed:        seed of the initialisation and the batches
    Outputs:    1) par:         trained weights
                2) hist:        dict it, train, test, lam (lists)
    """
    rng = np.random.default_rng(seed)
    par = initMlp([setup['W']] + setup['hidden'] + [1], rng)
    hist = {'it': [], 'train': [], 'test': [], 'lam': []}
    N = X.shape[0]
    for n in range(setup['iter'] + 1):
        if n % setup['eval'] == 0:
            hist['it'].append(n)
            hist['train'].append(np.sqrt(lossGrad(par, X, Y)[0]))
            hist['test'].append(np.sqrt(mseLoss(mlpForward(Xte, par)[0], Yte)[0]))
            hist['lam'].append(lamMax(par, X, Y, setup, rng))
        if n == setup['iter']:
            break
        if opt['B']:
            idx = rng.choice(N, opt['B'], replace=False)
            Xb, Yb = X[idx], Y[idx]
        else:
            Xb, Yb = X, Y
        _, g = lossGrad(par, Xb, Yb)
        if opt['rho'] > 0:                                          # SAM: gradient at the worst point of the ball
            gn = np.sqrt(dot(g, g)) + 1e-12
            _, g = lossGrad({k: par[k] + opt['rho'] * g[k] / gn for k in par}, Xb, Yb)
        for k in par:
            par[k] -= opt['lr'] * g[k]

    return par, hist


def filterDir(par, rng):
    """
    This function draws a random direction and normalises each row (neuron) to the norm of the weights of that row
    (filter normalisation [4]), so that the landscape of differently scaled networks can be compared.
    Inputs:     1) par:     weights (dict)
                2) rng:     numpy random generator
    Outputs:    1) d:       direction (dict)
    """
    d = {}
    for k, p in par.items():
        r = rng.normal(size=p.shape)
        if p.ndim == 2:
            r *= np.linalg.norm(p, axis=1, keepdims=True) / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-12)
        else:
            r *= 0.0                                                # biases are not perturbed [4]
        d[k] = r

    return d


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    rng = np.random.default_rng(setup['seed'])
    W = setup['W']
    P, th = genThermal(setup['nTr'], setup['T'], setup['tau'], setup['Rth'], rng)
    X = makeWindows(P, W)
    Y = th.reshape(-1, 1) + setup['noise'] * rng.normal(size=(X.shape[0], 1))
    Pte, thTe = genThermal(setup['nTe'], 2 * setup['T'], setup['tau'], setup['Rth'], rng)
    Xte, Yte = makeWindows(Pte, W), thTe.reshape(-1, 1)
    print('Data: %d training windows (noise σ = %.3f K), %d test windows (clean); MLP %s, %d weights'
          % (X.shape[0], setup['noise'], Xte.shape[0], [W] + setup['hidden'] + [1],
             nParam(initMlp([W] + setup['hidden'] + [1], rng))))

    # ==============================================================================
    # 1) Sharp and flat minima on a 1D toy loss
    # ==============================================================================
    print('=' * 100)
    print('1) Toy loss L(w) = min(50 (w + 1)², 2 (w − 1)²) with a sharp minimum at w = −1 and a flat one at w = +1;')
    print('   the test loss is the same curve shifted by δ = 0.15 (training and test data differ slightly)')
    print('=' * 100)
    toy = lambda w: np.minimum(50.0 * (w + 1.0) ** 2, 2.0 * (w - 1.0) ** 2)
    d = 0.15
    for w0, name in [(-1.0, 'sharp'), (1.0, 'flat')]:
        print('%-6s minimum w = %+.1f: curvature %4.0f, training loss %.3f, test loss L(w − δ) = %.4f'
              % (name, w0, 100.0 if w0 < 0 else 4.0, toy(w0), toy(w0 - d)))
    print('Both minima fit the training data perfectly; the same shift costs 25 times more at the sharp minimum.')

    # ==============================================================================
    # 2) Hessian check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Hessian check: power iteration with Hessian-vector products vs. full Hessian (MLP [5, 4, 1], N = 20)')
    print('=' * 100)
    parC = initMlp([5, 4, 1], rng)
    Xc, Yc = rng.normal(size=(20, 5)), rng.normal(size=(20, 1))
    keys = list(parC.keys())
    sizes = [parC[k].size for k in keys]
    nP = sum(sizes)
    Hfull = np.zeros((nP, nP))
    for i in range(nP):                                             # column i = H e_i
        e = np.zeros(nP)
        e[i] = 1.0
        ed, o = {}, 0
        for k, s in zip(keys, sizes):
            ed[k] = e[o:o + s].reshape(parC[k].shape)
            o += s
        Hv = hvp(parC, ed, Xc, Yc, setup['hHv'])
        Hfull[:, i] = np.concatenate([Hv[k].ravel() for k in keys])
    eig = np.linalg.eigvalsh(0.5 * (Hfull + Hfull.T))
    lamP = lamMax(parC, Xc, Yc, setup, rng)
    print('%d weights; full Hessian: λ_max = %.5f, λ_min = %.5f (negative: not a minimum, random weights)'
          % (nP, eig[-1], eig[0]))
    print('Power iteration (%d Hessian-vector products): λ_max = %.5f, rel. error %.1e'
          % (setup['nPow'], lamP, abs(lamP - eig[-1]) / abs(eig[-1])))

    # ==============================================================================
    # 3) Training of the four optimisers
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Training: %d iterations, %d seeds; λ_max of the training loss, GD stability limit 2/η'
          % (setup['iter'], len(setup['seeds'])))
    print('=' * 100)
    runs = {}
    for name, opt in setup['opt'].items():
        t0 = time.time()
        runs[name] = [trainOpt(opt, X, Y, Xte, Yte, setup, s) for s in setup['seeds']]
        r = np.array([[h['train'][-1], h['test'][-1], h['lam'][-1], samSharp(p, X, Y, 0.05)] for p, h in runs[name]])
        m, s = r.mean(axis=0), r.std(axis=0)
        print('%-24s train %.4f ± %.4f K  test %.4f ± %.4f K  λ_max %5.1f ± %4.1f (2/η = %5.1f)  S_0.05 %.1e  '
              '(%.0f s)' % (name, m[0], s[0], m[1], s[1], m[2], s[2], 2.0 / opt['lr'], m[3], time.time() - t0))
    print('Noise level of the training labels: %.4f K. A training RMSE below it means that the noise is fitted.'
          % setup['noise'])

    # ==============================================================================
    # 4) Loss landscape
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Loss landscape along %d filter-normalised random directions (seed %d)' % (setup['nDir'],
                                                                                        setup['seeds'][0]))
    print('=' * 100)
    land = {}
    rngD = np.random.default_rng(7)
    for name in runs:
        par = runs[name][0][0]
        curves = []
        for _ in range(setup['nDir']):
            dr = filterDir(par, rngD)
            curves.append([np.sqrt(lossGrad({k: par[k] + a * dr[k] for k in par}, X, Y)[0]) for a in setup['alpha']])
        land[name] = np.mean(curves, axis=0)
        i1 = np.argmin(np.abs(setup['alpha'] - 0.2))
        print('%-24s training RMSE at α = 0: %.4f K, at α = ±0.2: %.4f K (mean of the directions)'
              % (name, land[name][len(setup['alpha']) // 2], 0.5 * (land[name][i1] + land[name][-1 - i1])))

    # ==============================================================================
    # 5) Robustness to weight perturbations
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Robustness: test RMSE (K) when every weight is multiplied by (1 + σ_w n), n ~ N(0, 1), %d draws'
          % setup['nPert'])
    print('=' * 100)
    rob = {}
    print('%-24s' % 'σ_w' + ''.join('%9.2f' % s for s in setup['sigW']))
    for name in runs:
        rngP = np.random.default_rng(11)
        rob[name] = []
        for sw in setup['sigW']:
            v = [rmse(mlpForward(Xte, {k: p * (1 + sw * rngP.normal(size=p.shape)) for k, p in par.items()})[0], Yte)
                 for par, _ in runs[name] for _ in range(setup['nPert'] // len(runs[name]) + 1)]
            rob[name].append(np.mean(v))
        print('%-24s' % name + ''.join('%9.4f' % v for v in rob[name]))

    # ==============================================================================
    # 6) SAM radius sweep
    # ==============================================================================
    print('\n' + '=' * 100)
    print('6) SAM radius sweep (η = 0.1, full batch, %d seeds); ρ = 0 is plain GD' % len(setup['seeds']))
    print('=' * 100)
    sweep = {'rho': [], 'train': [], 'test': [], 'lam': []}
    for rho in setup['rhoSweep']:
        r = []
        for s in setup['seeds']:
            if rho == 0.0:
                p, h = runs['GD, η = 0.1'][setup['seeds'].index(s)]
            elif rho == 0.05:
                p, h = runs['SAM, η = 0.1, ρ = 0.05'][setup['seeds'].index(s)]
            else:
                p, h = trainOpt({'lr': 0.1, 'B': None, 'rho': rho}, X, Y, Xte, Yte, setup, s)
            r.append([h['train'][-1], h['test'][-1], h['lam'][-1]])
        m = np.mean(r, axis=0)
        for k, v in zip(['rho', 'train', 'test', 'lam'], [rho, m[0], m[1], m[2]]):
            sweep[k].append(v)
        print('ρ = %.2f:  train %.4f K  test %.4f K  λ_max %5.1f' % (rho, m[0], m[1], m[2]))
    print('A small radius flattens the minimum and stops the network at the noise level; a large radius also')
    print('flattens, but no longer fits the signal (training and test error rise together).')

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, R_th = 1 K/W, models of seed %d' % (ms.T, setup['seeds'][0]))
    print('=' * 100)
    Pm = np.append(ms.profile(), 0.0)[:, None, None]
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    preds = {'MLP, ' + name: mlpForward(makeWindows(Pm, W), runs[name][0][0])[0].ravel() / setup['Rth']
             for name in runs}
    ms.report(y0, preds)
    ms.save('flatMinima', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('flatMinima', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    cols = dict(zip(runs, ['#1f3b73', '#7a9cc6', '#e08a00', '#b3261e']))
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    w = np.linspace(-2, 2.5, 600)
    ax[0, 0].plot(w, toy(w), color='#1f3b73', lw=2, label='training loss L(w)')
    ax[0, 0].plot(w, toy(w - d), '--', color='#b3261e', label='test loss L(w − δ)')
    for w0 in [-1.0, 1.0]:
        ax[0, 0].plot([w0, w0], [0, toy(w0 - d)], ':', color='grey')
        ax[0, 0].plot(w0, toy(w0 - d), 'o', color='#b3261e')
    ax[0, 0].set_ylim(0, 3)
    ax[0, 0].set_xlabel('weight w (-)')
    ax[0, 0].set_ylabel('loss (-)')
    ax[0, 0].set_title('(a) Toy loss: sharp (w = −1) and flat (w = +1) minimum')
    ax[0, 0].legend(fontsize=8)
    for name in runs:
        h = runs[name][0][1]
        ax[0, 1].semilogy(h['it'], h['lam'], color=cols[name], label=name)
        if setup['opt'][name]['B'] is None and setup['opt'][name]['rho'] == 0 and setup['opt'][name]['lr'] == 0.1:
            ax[0, 1].axhline(2.0 / setup['opt'][name]['lr'], color=cols[name], ls=':', lw=1, label='2/η = 20')
    ax[0, 1].set_xlabel('iteration (-)')
    ax[0, 1].set_ylabel('λ_max of the training loss (-)')
    ax[0, 1].set_title('(b) Sharpness during training (seed %d)' % setup['seeds'][0])
    ax[0, 1].legend(fontsize=8)
    names = list(runs)
    tr = [np.mean([h['train'][-1] for _, h in runs[n]]) for n in names]
    te = [np.mean([h['test'][-1] for _, h in runs[n]]) for n in names]
    teS = [np.std([h['test'][-1] for _, h in runs[n]]) for n in names]
    xb = np.arange(len(names))
    ax[0, 2].bar(xb - 0.2, tr, 0.4, color='#7a9cc6', label='training (noisy labels)')
    ax[0, 2].bar(xb + 0.2, te, 0.4, yerr=teS, color='#1f3b73', label='test (clean)')
    ax[0, 2].axhline(setup['noise'], color='#b3261e', ls='--', lw=1, label='label noise σ')
    ax[0, 2].set_xticks(xb)
    ax[0, 2].set_xticklabels([n.replace(', ', '\n', 1) for n in names], fontsize=8)
    ax[0, 2].set_ylabel('RMSE (K)')
    ax[0, 2].set_title('(c) Training and test error, mean of %d seeds' % len(setup['seeds']))
    ax[0, 2].legend(fontsize=8)
    for name in runs:
        ax[1, 0].plot(setup['alpha'], land[name], color=cols[name], label=name)
    ax[1, 0].set_yscale('log')
    ax[1, 0].set_xlabel('step α along a filter-normalised direction (-)')
    ax[1, 0].set_ylabel('training RMSE (K)')
    ax[1, 0].set_title('(d) Loss landscape around the minimum')
    ax[1, 0].legend(fontsize=8)
    for name in runs:
        ax[1, 1].plot(setup['sigW'], rob[name], 'o-', color=cols[name], label=name)
    ax[1, 1].set_xlabel('relative weight perturbation σ_w (-)')
    ax[1, 1].set_ylabel('test RMSE (K)')
    ax[1, 1].set_title('(e) Robustness to weight perturbations')
    ax[1, 1].legend(fontsize=8)
    ax[1, 2].plot(sweep['rho'], sweep['train'], 'o-', color='#7a9cc6', label='training RMSE')
    ax[1, 2].plot(sweep['rho'], sweep['test'], 'o-', color='#1f3b73', label='test RMSE')
    ax[1, 2].axhline(setup['noise'], color='#b3261e', ls='--', lw=1, label='label noise σ')
    ax[1, 2].set_xlabel('SAM radius ρ (-)')
    ax[1, 2].set_ylabel('RMSE (K)')
    a2 = ax[1, 2].twinx()
    a2.semilogy(sweep['rho'], sweep['lam'], 's--', color='#e08a00', label='λ_max')
    a2.set_ylabel('λ_max (-)', color='#e08a00')
    ax[1, 2].set_title('(f) SAM radius sweep (η = 0.1)')
    h1, l1 = ax[1, 2].get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper center')
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/flatMinima.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
