#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Hyperparameter optimisation
# File:         hyperparameterOptimisation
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
Learning script for hyperparameter optimisation [1-8]. The SiLU MLP of activationFunctions.py is trained on the same
Joule task (input current i, losses P = R i², window W = 80), and the settings that are fixed before training are
varied: learning rate, number of hidden layers, neurons per layer and batch size. The script has five parts:

    1) Learning rate: sweep of η over three decades (2 seeds), learning curves
    2) Depth and width: grid of 1-4 hidden layers x 8-64 neurons, validation RMSE vs. number of parameters
    3) Batch size: B = 2 ... 128 sequences at a fixed number of training sequences (B x iterations = const.), constant
       learning rate vs. square-root scaling η ∝ sqrt(B) [6]; wall time per run
    4) Search strategies at the same budget: grid search (2 values per hyperparameter), random search [2] and
       successive halving [3, 4]; selection on a validation set, test once with the selected model
    M) Mission profile (mission.py): default MLP of activationFunctions.py vs. the tuned MLP

Data: training sequences are drawn fresh in every iteration; the validation set (32 sequences, seed 10) selects the
hyperparameters, the test set (64 sequences, seed 0, as in activationFunctions.py) is used only for the final models.

Search space of part 4 (random search and successive halving draw from it, the grid takes two values per axis):

    learning rate η:    log-uniform in [1e-4, 1e-1]           grid: 1e-3, 1e-2
    hidden layers L:    uniform in {1, 2, 3}                   grid: 1, 3
    neurons N:          log-uniform in [8, 64], rounded        grid: 16, 64
    batch size B:       log-uniform in [4, 64], rounded        grid: 8, 32

Successive halving [3]: n configurations are trained with a small budget r, the best third continues with three times
the budget, and so on (here 48 x 50, 16 x 150, 5 x 450 iterations, each rung trained from scratch). Grid and random
search train 16 configurations with 440 iterations each, the same total of about 7000 iterations.

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.HPO.hyperparameterOptimisation
Outputs:    console report, figures results/figures/hyperparameterOptimisation.png and
            hyperparameterOptimisation_mission.png, mission result src/Profile/mission/hyperparameterOptimisation.npz

References:
[1] Y. Bengio, "Practical recommendations for gradient-based training of deep architectures," in Neural Networks:
    Tricks of the Trade, 2nd ed., Springer, 2012, pp. 437-478.
[2] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," J. Mach. Learn. Res., vol. 13,
    pp. 281-305, 2012.
[3] K. Jamieson and A. Talwalkar, "Non-stochastic best arm identification and hyperparameter optimization," Proc.
    AISTATS, 2016.
[4] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh and A. Talwalkar, "Hyperband: a novel bandit-based approach to
    hyperparameter optimization," J. Mach. Learn. Res., vol. 18, no. 185, pp. 1-52, 2018.
[5] P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour," arXiv:1706.02677, 2017.
[6] S. Malladi, K. Lyu, A. Panigrahi and S. Arora, "On the SDEs and scaling rules for adaptive gradient algorithms,"
    Proc. NeurIPS, 2022.
[7] N. S. Keskar, D. Mudigere, J. Nocedal, M. Smelyanskiy and P. T. P. Tang, "On large-batch training for deep
    learning: generalization gap and sharp minima," Proc. ICLR, 2017.
[8] J. Snoek, H. Larochelle and R. P. Adams, "Practical Bayesian optimization of machine learning algorithms," Proc.
    NeurIPS, 2012.

V1.0: 10.12.2026, Pascal Schirmer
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
from src.auxilary import makeWindows, mseLoss, adamStep
from src.ACT.activationFunctions import initNet, netForward, netBackward, genJoule

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seedTe'] = 0                 # random seed of the test data (-), as activationFunctions.py
setup['seedVa'] = 10                # random seed of the validation data (-)
setup['seeds'] = [1, 2]             # seeds of the weight initialisation and the training data (-)
setup['act'] = 'SiLU'               # activation of the hidden layers, best of activationFunctions.py
setup['W'] = 80                     # input window of the MLP (samples)
setup['tau'] = 20.0                 # thermal time constant (samples), τ_c of the plate
setup['Rth'] = 1.0                  # thermal resistance (K/W)
setup['Rel'] = 1.0                  # electrical resistance (Ω), P = R i²
setup['iMax'] = 1.0                 # largest current of the training data (A)
setup['T'] = 100                    # training sequence length (samples), validation and test: 2T
setup['nVa'] = 32                   # validation sequences (-)
setup['nTe'] = 64                   # test sequences (-)
setup['eval'] = 50                  # evaluation interval of the learning curves (iterations)
setup['default'] = {'lr': 1e-2, 'depth': 2, 'width': 32, 'B': 32}      # default of activationFunctions.py
setup['iter'] = 1000                # iterations of the sweeps of parts 1 and 2 (-)
setup['iterFinal'] = 1500           # iterations of the final models (-), as activationFunctions.py
setup['lrs'] = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]               # learning rates of part 1 (-)
setup['depths'] = [1, 2, 3, 4]      # hidden layers of part 2 (-)
setup['widths'] = [8, 16, 32, 64]   # neurons per hidden layer of part 2 (-)
setup['Bs'] = [2, 4, 8, 16, 32, 64, 128]                                # batch sizes of part 3 (sequences)
setup['seqBudget'] = 32000          # training sequences of every run of part 3 (B x iterations)
setup['nTrial'] = 16                # configurations of grid and random search (-)
setup['iterTrial'] = 440            # iterations per configuration of grid and random search (-)
setup['shN'] = 48                   # configurations of the first rung of successive halving (-)
setup['shR'] = 50                   # iterations of the first rung (-)
setup['shEta'] = 3                  # reduction factor of successive halving (-)
setup['grid'] = {'lr': [1e-3, 1e-2], 'depth': [1, 3], 'width': [16, 64], 'B': [8, 32]}   # grid of part 4

#######################################################################################################################
# Internal
#######################################################################################################################
COLS = {'grid': '#9e9e9e', 'random': '#1f3b73', 'halving': '#b3261e'}
DCOLS = ['#7a9cc6', '#1f3b73', '#e08a00', '#b3261e']


#######################################################################################################################
# Training
#######################################################################################################################
def trainHP(hp, iters, setup, seed, Xva, Yva, evalEvery=None):
    """
    This function trains the MLP for one set of hyperparameters (Adam, gradient clipping, cosine decay of the learning
    rate over the given number of iterations, as activationFunctions.py).
    Inputs:     1) hp:          dict with lr (-), depth (-), width (-), B (sequences)
                2) iters:       training iterations (-)
                3) setup:       settings
                4) seed:        seed of the initialisation and the training data
                5) Xva, Yva:    validation windows and labels
                6) evalEvery:   interval of the learning curve (iterations), None: only at the end
    Outputs:    1) par:         trained weights
                2) hist:        dict it, val (lists), val RMSE at the end, wall time (s)
    """
    rngI, rngD = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    par = initNet([setup['W']] + [hp['width']] * hp['depth'] + [1], setup['act'], rngI)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = {'it': [], 'val': []}
    t0 = time.time()
    for n in range(iters):
        if evalEvery and n % evalEvery == 0:
            hist['it'].append(n)
            hist['val'].append(rmseNet(par, Xva, Yva, setup))
        I, theta = genJoule(hp['B'], setup['T'], setup, rngD)
        X, Y = makeWindows(I, setup['W']), theta.reshape(-1, 1)
        Yp, cache = netForward(X, par, setup['act'])
        _, dY = mseLoss(Yp, Y)
        grad = netBackward(dY, cache, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:                                                # gradient clipping (norm 1)
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, hp['lr'] * 0.5 * (1 + np.cos(np.pi * n / iters)))
    hist['time'] = time.time() - t0
    hist['final'] = rmseNet(par, Xva, Yva, setup)
    if evalEvery:
        hist['it'].append(iters)
        hist['val'].append(hist['final'])

    return par, hist


def rmseNet(par, X, Y, setup):
    """
    This function computes the RMSE of the network on a data set; a diverged network (NaN) counts as 1 K.
    Inputs:     1) par:     weights
                2) X, Y:    windows and labels
                3) setup:   settings (act)
    Outputs:    1) e:       RMSE (K)
    """
    with np.errstate(all='ignore'):
        e = float(np.sqrt(mseLoss(netForward(X, par, setup['act'])[0], Y)[0]))

    return e if np.isfinite(e) else 1.0


def nParam(hp, setup):
    """
    This function counts the weights and biases of the MLP.
    Inputs:     1) hp:      hyperparameters (depth, width)
                2) setup:   settings (W)
    Outputs:    1) n:       number of parameters (-)
    """
    sizes = [setup['W']] + [hp['width']] * hp['depth'] + [1]

    return int(sum((sizes[l - 1] + 1) * sizes[l] for l in range(1, len(sizes))))


def drawHP(rng):
    """
    This function draws one configuration from the search space of part 4.
    Inputs:     1) rng:     numpy random generator
    Outputs:    1) hp:      dict with lr, depth, width, B
    """
    return {'lr': float(10 ** rng.uniform(-4, -1)), 'depth': int(rng.integers(1, 4)),
            'width': int(round(2 ** rng.uniform(3, 6))), 'B': int(round(2 ** rng.uniform(2, 6)))}


def hpStr(hp):
    """
    This function formats a configuration.
    Inputs:     1) hp:      hyperparameters
    Outputs:    1) s:       string
    """
    return 'η = %.1e, %d x %2d, B = %2d' % (hp['lr'], hp['depth'], hp['width'], hp['B'])


#######################################################################################################################
# Search strategies
#######################################################################################################################
def runTrials(cfgs, iters, setup, Xva, Yva, Xte, Yte, seed0):
    """
    This function trains a list of configurations with the same budget and evaluates them on the validation and the
    test set (the test value is stored only to show the selection bias; it is not used for the selection).
    Inputs:     1) cfgs:        list of configurations
                2) iters:       iterations per configuration (-)
                3) setup:       settings
                4) Xva, Yva:    validation data
                5) Xte, Yte:    test data
                6) seed0:       seed of the first configuration (then +1)
    Outputs:    1) res:         list of dicts hp, val, test, iters, time
    """
    res = []
    for k, hp in enumerate(cfgs):
        par, h = trainHP(hp, iters, setup, seed0 + k, Xva, Yva)
        res.append({'hp': hp, 'val': h['final'], 'test': rmseNet(par, Xte, Yte, setup), 'iters': iters,
                    'time': h['time']})

    return res


def successiveHalving(cfgs, setup, Xva, Yva, Xte, Yte, seed0):
    """
    This function runs successive halving [3]: all configurations get r iterations, the best 1/η_SH (rounded down)
    continue with η_SH times the budget (trained from scratch with the same seed), until a rung of at most η_SH + 2
    configurations has been trained.
    Inputs:     1) cfgs:        list of configurations of the first rung
                2) setup:       settings (shR, shEta)
                3) Xva, Yva:    validation data
                4) Xte, Yte:    test data
                5) seed0:       seed of the first configuration
    Outputs:    1) rungs:       list of rungs, each a list of trial dicts (runTrials) with the key 'id'
    """
    ids, r, rungs = list(range(len(cfgs))), setup['shR'], []
    while True:
        rung = []
        for i in ids:
            res = runTrials([cfgs[i]], r, setup, Xva, Yva, Xte, Yte, seed0 + i)[0]
            res['id'] = i
            rung.append(res)
        rungs.append(rung)
        if len(ids) <= setup['shEta'] + 2:
            break
        rung = sorted(rung, key=lambda x: x['val'])
        ids = [x['id'] for x in rung[:max(1, len(rung) // setup['shEta'])]]
        r *= setup['shEta']

    return rungs


def bestSoFar(trials):
    """
    This function computes the best validation RMSE over the cumulated training iterations of a search.
    Inputs:     1) trials:  list of trial dicts in the order of training
    Outputs:    1) cum:     cumulated iterations (-)
                2) best:    best validation RMSE so far (K)
    """
    cum = np.cumsum([t['iters'] for t in trials])
    best = np.minimum.accumulate([t['val'] for t in trials])

    return cum, best


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    W = setup['W']
    Ite, thTe = genJoule(setup['nTe'], 2 * setup['T'], setup, np.random.default_rng(setup['seedTe']))
    Iva, thVa = genJoule(setup['nVa'], 2 * setup['T'], setup, np.random.default_rng(setup['seedVa']))
    Xte, Yte = makeWindows(Ite, W), thTe.reshape(-1, 1)
    Xva, Yva = makeWindows(Iva, W), thVa.reshape(-1, 1)
    dflt = setup['default']
    print('Task: Joule task of activationFunctions.py (i in ±%.0f A, W = %d), %s MLP; %d validation and %d test '
          'windows' % (setup['iMax'], W, setup['act'], Xva.shape[0], Xte.shape[0]))
    print('Default: %s, %d parameters' % (hpStr(dflt), nParam(dflt, setup)))

    # ==============================================================================
    # 1) Learning rate
    # ==============================================================================
    print('=' * 100)
    print('1) Learning rate: %d values, default architecture, %d iterations, seeds %s (validation RMSE)'
          % (len(setup['lrs']), setup['iter'], setup['seeds']))
    print('=' * 100)
    lrRes = {}
    for lr in setup['lrs']:
        hp = dict(dflt, lr=lr)
        lrRes[lr] = [trainHP(hp, setup['iter'], setup, s, Xva, Yva, setup['eval']) for s in setup['seeds']]
        v = [h['final'] for _, h in lrRes[lr]]
        print('η = %.0e:  val RMSE %.4f K (seeds: %s)' % (lr, np.mean(v), ', '.join('%.4f' % x for x in v)))
    vLr = np.array([np.mean([h['final'] for _, h in lrRes[lr]]) for lr in setup['lrs']])
    lrBest = setup['lrs'][int(np.argmin(vLr))]
    good = [lr for lr, v in zip(setup['lrs'], vLr) if v < 1.5 * vLr.min()]
    print('Best η = %.0e; within 1.5x of the best: η = %.0e ... %.0e (%.1f decades).'
          % (lrBest, min(good), max(good), np.log10(max(good) / min(good))))

    # ==============================================================================
    # 2) Depth and width
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Depth and width: %d x %d grid, η = %.0e, B = %d, %d iterations, seed %d (validation RMSE in K)'
          % (len(setup['depths']), len(setup['widths']), dflt['lr'], dflt['B'], setup['iter'], setup['seeds'][0]))
    print('=' * 100)
    dw = np.zeros((len(setup['depths']), len(setup['widths'])))
    dwT = np.zeros_like(dw)
    dwPar = {}
    print('%-10s' % 'L \\ N' + ''.join('%10d' % w for w in setup['widths']))
    for i, d in enumerate(setup['depths']):
        for j, w in enumerate(setup['widths']):
            hp = dict(dflt, depth=d, width=w)
            par, h = trainHP(hp, setup['iter'], setup, setup['seeds'][0], Xva, Yva)
            dw[i, j], dwT[i, j], dwPar[(d, w)] = h['final'], h['time'] / setup['iter'], par
        print('%-10d' % d + ''.join('%10.4f' % v for v in dw[i]))
    i0, j0 = np.unravel_index(np.argmin(dw), dw.shape)
    print('Best: %d x %d (%d parameters), %.4f K; smallest 1 x 8 (%d parameters) %.4f K; time per iteration '
          '%.1f ... %.1f ms' % (setup['depths'][i0], setup['widths'][j0],
                                nParam({'depth': setup['depths'][i0], 'width': setup['widths'][j0]}, setup),
                                dw.min(), nParam({'depth': 1, 'width': 8}, setup), dw[0, 0], 1e3 * dwT.min(),
                                1e3 * dwT.max()))

    # ==============================================================================
    # 3) Batch size
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Batch size at a fixed budget of %d training sequences (iterations = budget / B), seed %d'
          % (setup['seqBudget'], setup['seeds'][0]))
    print('=' * 100)
    bRes = {'const': [], 'sqrt': []}
    print('%6s %8s | %-26s | %-26s' % ('B', 'iter.', 'η = 1e-2 (constant)', 'η = 1e-2 sqrt(B/32)'))
    for B in setup['Bs']:
        it = setup['seqBudget'] // B
        row = []
        for rule in ['const', 'sqrt']:
            lr = dflt['lr'] * (1.0 if rule == 'const' else np.sqrt(B / 32.0))
            _, h = trainHP(dict(dflt, B=B, lr=lr), it, setup, setup['seeds'][0], Xva, Yva)
            bRes[rule].append((h['final'], h['time']))
            row.append('%.4f K, %5.1f s' % (h['final'], h['time']))
        print('%6d %8d | %-26s | %-26s' % (B, it, row[0], row[1]))
    print('Small batches make many noisy steps, large batches few accurate ones; per training sequence the small')
    print('batches learn more, but each step has a fixed overhead, so the wall time grows below B ≈ 16.')

    # ==============================================================================
    # 4) Search strategies
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Search strategies: grid (2^4) and random search, %d x %d iterations; successive halving %d x %d, ...'
          % (setup['nTrial'], setup['iterTrial'], setup['shN'], setup['shR']))
    print('=' * 100)
    g = setup['grid']
    cfgGrid = [{'lr': a, 'depth': b, 'width': c, 'B': d} for a in g['lr'] for b in g['depth'] for c in g['width']
               for d in g['B']]
    rngS = np.random.default_rng(7)
    cfgRand = [drawHP(rngS) for _ in range(setup['nTrial'])]
    cfgSH = [drawHP(rngS) for _ in range(setup['shN'])]
    srch = {}
    t0 = time.time()
    srch['grid'] = runTrials(cfgGrid, setup['iterTrial'], setup, Xva, Yva, Xte, Yte, 100)
    tGrid = time.time() - t0
    t0 = time.time()
    srch['random'] = runTrials(cfgRand, setup['iterTrial'], setup, Xva, Yva, Xte, Yte, 200)
    tRand = time.time() - t0
    t0 = time.time()
    rungs = successiveHalving(cfgSH, setup, Xva, Yva, Xte, Yte, 300)
    srch['halving'] = [t for rung in rungs for t in rung]
    tSH = time.time() - t0
    tSrch = {'grid': tGrid, 'random': tRand, 'halving': tSH}
    print('Successive halving: rungs of %s configurations with %s iterations'
          % ([len(r) for r in rungs], [r[0]['iters'] for r in rungs]))
    win = {}
    for k in srch:
        pool = rungs[-1] if k == 'halving' else srch[k]
        win[k] = min(pool, key=lambda x: x['val'])
        nIt = sum(t['iters'] for t in srch[k])
        nEta = len(set(round(np.log10(t['hp']['lr']), 3) for t in srch[k]))
        print('%-8s %5d iterations, %5.0f s, %2d distinct η | winner %s: val %.4f K, test %.4f K'
              % (k, nIt, tSrch[k], nEta, hpStr(win[k]['hp']), win[k]['val'], win[k]['test']))
    vals = np.array([t['val'] for t in srch['random']])
    tests = np.array([t['test'] for t in srch['random']])
    print('Selection bias (random search): the winner is %.1f %% better on validation than on test; over all trials'
          % (100 * (win['random']['test'] / win['random']['val'] - 1)))
    print('the mean ratio test/val is %.3f. Rank correlation val vs. test: %.2f.'
          % (np.mean(tests / vals), np.corrcoef(np.argsort(np.argsort(vals)), np.argsort(np.argsort(tests)))[0, 1]))

    # ==============================================================================
    # Final models: retrain the winners with the full budget, test once
    # ==============================================================================
    print('\n' + '=' * 100)
    print('Final models: %d iterations, seed %d, test RMSE (test set used only here)'
          % (setup['iterFinal'], setup['seeds'][0]))
    print('=' * 100)
    final = {}
    for k, hp in [('default', dflt)] + [(k, win[k]['hp']) for k in srch]:
        par, h = trainHP(hp, setup['iterFinal'], setup, setup['seeds'][0], Xva, Yva)
        final[k] = {'hp': hp, 'par': par, 'val': h['final'], 'test': rmseNet(par, Xte, Yte, setup), 'time': h['time']}
        print('%-8s %s (%5d parameters): val %.4f K, test %.4f K, %.0f s'
              % (k, hpStr(hp), nParam(hp, setup), final[k]['val'], final[k]['test'], h['time']))
    kTuned = min(srch, key=lambda k: final[k]['val'])
    print('Selected by validation: %s search; test improvement over the default %.0f %%.'
          % (kTuned, 100 * (1 - final[kTuned]['test'] / final['default']['test'])))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, current i = sqrt(P)' % ms.T)
    print('=' * 100)
    Im = np.sqrt(np.append(ms.profile(), 0.0))[:, None, None]
    Xm = makeWindows(Im, W)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    netM = {'MLP, default': (final['default']['par']),
            'MLP, tuned': final[kTuned]['par'],
            'MLP, η = 1e-4': lrRes[1e-4][0][0],
            'MLP, 1 x 8': dwPar[(1, 8)]}
    preds = {k: netForward(Xm, p, setup['act'])[0].ravel() / setup['Rth'] for k, p in netM.items()}
    ms.report(y0, preds)
    ms.save('hyperparameterOptimisation', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('hyperparameterOptimisation', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for s in range(len(setup['seeds'])):
        ax[0, 0].loglog(setup['lrs'], [lrRes[lr][s][1]['final'] for lr in setup['lrs']], 'o', ms=4,
                        color='#7a9cc6', label='seeds' if s == 0 else None)
    ax[0, 0].loglog(setup['lrs'], vLr, '-', color='#1f3b73', label='mean')
    ax[0, 0].axvline(dflt['lr'], color='#9e9e9e', ls=':', lw=1)
    ax[0, 0].set_xlabel('learning rate η (-)')
    ax[0, 0].set_ylabel('validation RMSE (K)')
    ax[0, 0].set_title('(a) Learning rate, %d x %d, B = %d' % (dflt['depth'], dflt['width'], dflt['B']))
    ax[0, 0].legend(fontsize=8)
    for lr, c in zip([1e-4, 1e-3, 1e-2, 1e-1], ['#7a9cc6', '#1f3b73', '#2e7d32', '#b3261e']):
        h = lrRes[lr][0][1]
        ax[0, 1].semilogy(h['it'], h['val'], color=c, label='η = %.0e' % lr)
    ax[0, 1].set_xlabel('iteration (-)')
    ax[0, 1].set_ylabel('validation RMSE (K)')
    ax[0, 1].set_title('(b) Learning curves (seed %d)' % setup['seeds'][0])
    ax[0, 1].legend(fontsize=8)
    im = ax[0, 2].imshow(np.log10(dw), cmap='RdBu_r', aspect='auto')
    for i in range(dw.shape[0]):
        for j in range(dw.shape[1]):
            ax[0, 2].text(j, i, '%.4f' % dw[i, j], ha='center', va='center', fontsize=8)
    ax[0, 2].set_xticks(range(len(setup['widths'])))
    ax[0, 2].set_xticklabels(setup['widths'])
    ax[0, 2].set_yticks(range(len(setup['depths'])))
    ax[0, 2].set_yticklabels(setup['depths'])
    ax[0, 2].set_xlabel('neurons per hidden layer N (-)')
    ax[0, 2].set_ylabel('hidden layers L (-)')
    ax[0, 2].set_title('(c) Validation RMSE (K) vs. depth and width')
    fig.colorbar(im, ax=ax[0, 2], label='log10 RMSE')
    for i, d in enumerate(setup['depths']):
        npar = [nParam({'depth': d, 'width': w}, setup) for w in setup['widths']]
        ax[1, 0].loglog(npar, dw[i], 'o-', ms=4, color=DCOLS[i], label='L = %d' % d)
    ax[1, 0].set_xlabel('number of parameters (-)')
    ax[1, 0].set_ylabel('validation RMSE (K)')
    ax[1, 0].set_title('(d) Error vs. model size (N = %s)' % setup['widths'])
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].loglog(setup['Bs'], [v for v, _ in bRes['const']], 'o-', color='#1f3b73', label='η = 1e-2 (constant)')
    ax[1, 1].loglog(setup['Bs'], [v for v, _ in bRes['sqrt']], 's--', color='#b3261e', label='η = 1e-2 sqrt(B/32)')
    ax[1, 1].set_xlabel('batch size B (sequences); iterations = %d / B' % setup['seqBudget'])
    ax[1, 1].set_ylabel('validation RMSE (K)')
    ax[1, 1].set_title('(e) Batch size at a fixed number of training sequences')
    ax[1, 1].legend(fontsize=8, loc='upper left')
    axT = ax[1, 1].twinx()
    axT.semilogx(setup['Bs'], [t for _, t in bRes['const']], ':', color='#9e9e9e')
    axT.set_ylabel('wall time per run (s), dotted grey', color='#6e6e6e')
    for k in srch:
        cum, best = bestSoFar(srch[k])
        ax[1, 2].semilogy(cum, best, drawstyle='steps-post', color=COLS[k], label='%s search' % k
                          if k != 'halving' else 'successive halving')
        ax[1, 2].plot(cum, [t['val'] for t in srch[k]], '.', ms=4, color=COLS[k], alpha=0.5)
    ax[1, 2].set_ylim(5e-3, 1.0)
    ax[1, 2].set_xlabel('cumulated training iterations (-)')
    ax[1, 2].set_ylabel('validation RMSE (K)')
    ax[1, 2].set_title('(f) Search: best so far (line) and every trial (dots)')
    ax[1, 2].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '../../results/figures/hyperparameterOptimisation.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
