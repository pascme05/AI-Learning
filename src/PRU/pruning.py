#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Network pruning
# File:         pruning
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
Learning script for network pruning [1-7]. The 4 x 32 SiLU MLP of layerAnalysis.py is trained on the Joule task of
activationFunctions.py (input current i, P = R i², window W = 80) and then made smaller by removing weights
(unstructured) or whole neurons (structured). The script has five parts:

    1) Dense networks: 3 seeds, 1500 iterations (the reference)
    2) One-shot pruning without retraining: global magnitude, layer-wise magnitude and random masks over the sparsity
       s = 1 − 0.6^r (r = 1 ... 8); per-layer sparsity and the input weights kept per lag
    3) One-shot global magnitude pruning with fine-tuning (300 iterations, masked Adam) [1, 2]
    4) Iterative magnitude pruning with rewinding to the initial weights (lottery ticket [3]): 6 rounds of 40 %, each
       a full training; control: the same masks with fresh random weights
    5) Structured pruning: hidden neurons with the smallest contribution std(a_j) ‖W_{l+1}[:, j]‖ removed (scores
       normalised per layer [8], global ranking), fine-tuned; compared with the same small architecture trained from
       scratch [5]
    M) Mission profile (mission.py): dense, one-shot + fine-tuning, lottery ticket, structured

Magnitude pruning keeps the weights with the largest |w| (biases are never pruned):

    m_ij = 1 if |w_ij| ≥ t else 0,     W ← m ⊙ W,     t: quantile s of |w| over all layers (global) or per layer

Masked training: after every Adam step W ← m ⊙ W, so that a pruned weight stays zero. Sparsity s = removed weights /
all weights (biases not counted).

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.PRU.pruning
Outputs:    console report, figures results/figures/pruning.png and pruning_mission.png,
            mission result src/Profile/mission/pruning.npz

References:
[1] Y. LeCun, J. S. Denker and S. A. Solla, "Optimal brain damage," Proc. NeurIPS, 1990.
[2] S. Han, J. Pool, J. Tran and W. J. Dally, "Learning both weights and connections for efficient neural networks,"
    Proc. NeurIPS, 2015.
[3] J. Frankle and M. Carbin, "The lottery ticket hypothesis: finding sparse, trainable neural networks," Proc. ICLR,
    2019.
[4] H. Li, A. Kadav, I. Durdanovic, H. Samet and H. P. Graf, "Pruning filters for efficient ConvNets," Proc. ICLR,
    2017.
[5] Z. Liu, M. Sun, T. Zhou, G. Huang and T. Darrell, "Rethinking the value of network pruning," Proc. ICLR, 2019.
[6] D. Blalock, J. J. Gonzalez Ortiz, J. Frankle and J. Guttag, "What is the state of neural network pruning?," Proc.
    MLSys, 2020.
[7] T. Hoefler, D. Alistarh, T. Ben-Nun, N. Dryden and A. Peste, "Sparsity in deep learning: pruning and growth for
    efficient inference and training in neural networks," Journal of Machine Learning Research, vol. 22, no. 241,
    pp. 1-124, 2021.
[8] P. Molchanov, S. Tyree, T. Karras, T. Aila and J. Kautz, "Pruning convolutional neural networks for resource
    efficient inference," Proc. ICLR, 2017.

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
setup['seedFit'] = 20               # random seed of the data for the neuron scores (-)
setup['seeds'] = [1, 2, 3]          # seeds of the dense networks (-)
setup['seedsImp'] = [1, 2]          # seeds of the iterative pruning (-), each round is a full training
setup['W'] = 80                     # input window of the MLP (samples)
setup['tau'] = 20.0                 # thermal time constant (samples)
setup['Rth'] = 1.0                  # thermal resistance (K/W)
setup['Rel'] = 1.0                  # electrical resistance (Ω), P = R i²
setup['iMax'] = 1.0                 # largest current of the training data (A)
setup['T'] = 100                    # training sequence length (samples), test: 2T
setup['B'] = 32                     # batch size (sequences)
setup['nTe'] = 64                   # test sequences (-)
setup['nFit'] = 16                  # sequences for the neuron scores (-)
setup['iter'] = 1500                # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-), cosine decay
setup['iterFt'] = 300               # fine-tuning iterations after pruning (-)
setup['lrFt'] = 3e-3                # learning rate of the fine-tuning (-), cosine decay
setup['act'] = 'SiLU'               # activation (-)
setup['hidden'] = [32, 32, 32, 32]  # hidden layers (-)
setup['rate'] = 0.4                 # pruned fraction of the remaining weights per round (-)
setup['rounds'] = 6                 # rounds of the iterative pruning (-)
setup['sGrid'] = 1 - 0.6 ** np.arange(1, 9)          # sparsities of parts 2 and 3 (-)
setup['fNeu'] = [0.25, 0.5, 0.75, 0.875]             # removed fraction of the hidden neurons, part 5 (-)

#######################################################################################################################
# Internal
#######################################################################################################################
COLS = {'global': '#1f3b73', 'layer': '#7a9cc6', 'random': '#9e9e9e', 'ft': '#2e7d32', 'ticket': '#b3261e',
        'reinit': '#e08a00', 'struct': '#6a1b9a', 'scratch': '#00838f'}


#######################################################################################################################
# Training with a mask
#######################################################################################################################
def trainMasked(par0, mask, setup, seedD, nIter, lr):
    """
    This function trains the MLP with fixed pruning masks (Adam, gradient clipping to norm 1, cosine decay, as
    activationFunctions.py); pruned weights stay zero. With a mask of ones it is the dense training.
    Inputs:     1) par0:    initial weights (not changed)
                2) mask:    dict W1 ... W(L+1) -> 0/1 arrays, None: dense
                3) setup:   settings
                4) seedD:   seed of the training data
                5) nIter:   iterations (-)
                6) lr:      peak learning rate (-)
    Outputs:    1) par:     trained weights
    """
    rngD = np.random.default_rng(seedD)
    par = {k: v.copy() for k, v in par0.items()}
    mask = mask if mask is not None else {k: np.ones_like(v) for k, v in par.items() if k[0] == 'W'}
    applyMask(par, mask)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    for n in range(nIter):
        I, theta = genJoule(setup['B'], setup['T'], setup, rngD)
        X, Y = makeWindows(I, setup['W']), theta.reshape(-1, 1)
        Yp, cache = netForward(X, par, setup['act'])
        grad = netBackward(mseLoss(Yp, Y)[1], cache, par)
        applyMask(grad, mask)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, lr * 0.5 * (1 + np.cos(np.pi * n / nIter)))
        applyMask(par, mask)

    return par


def applyMask(par, mask):
    """
    This function multiplies the weight matrices with their masks in place.
    Inputs:     1) par:     weights or gradients (dict)
                2) mask:    dict W1 ... -> 0/1 arrays
    Outputs:    none
    """
    for k, m in mask.items():
        par[k] *= m


def rmseNet(par, X, Y, act):
    """
    Test RMSE of the network output (K).
    Inputs:     1) par:     weights
                2) X, Y:    windows and labels
                3) act:     activation
    Outputs:    1) e:       RMSE (K)
    """
    return float(np.sqrt(np.mean((netForward(X, par, act)[0] - Y) ** 2)))


#######################################################################################################################
# Masks
#######################################################################################################################
def magMask(par, s, mode='global', old=None, rng=None):
    """
    This function computes a pruning mask with sparsity s over all weight matrices (biases not pruned).
    Inputs:     1) par:     weights
                2) s:       sparsity, fraction of all weights set to zero (-)
                3) mode:    'global' (one threshold for all layers), 'layer' (same s in every layer) or 'random'
                4) old:     previous mask; pruned weights stay pruned (iterative pruning), None: none
                5) rng:     numpy random generator (mode 'random')
    Outputs:    1) mask:    dict W1 ... -> 0/1 arrays
    """
    keys = [k for k in par if k[0] == 'W']
    old = old if old is not None else {k: np.ones_like(par[k]) for k in keys}
    if mode == 'layer':
        mask = {}
        for k in keys:
            a = np.abs(par[k]) * old[k]
            t = np.quantile(a, s)
            mask[k] = (a > t).astype(float)
        return mask
    score = {k: (np.abs(par[k]) if mode == 'global' else rng.random(par[k].shape)) * old[k] for k in keys}
    allS = np.concatenate([score[k].ravel() for k in keys])
    t = np.quantile(allS, s)

    return {k: (score[k] > t).astype(float) for k in keys}


def sparsity(mask):
    """
    Fraction of the weights that are zero (-).
    Inputs:     1) mask:    dict of 0/1 arrays
    Outputs:    1) s:       sparsity (-)
    """
    return 1.0 - sum(m.sum() for m in mask.values()) / sum(m.size for m in mask.values())


#######################################################################################################################
# Structured pruning
#######################################################################################################################
def pruneNeurons(par, X, f, act):
    """
    This function removes the fraction f of all hidden neurons with the smallest contribution
    c_j = std(a_j) ‖W_{l+1}[:, j]‖, divided by the l2 norm of the scores of its layer [8] (the raw scores of the last
    hidden layer are smaller, because it has one output instead of 32); global ranking, at least one neuron per layer. The mean contribution of a
    removed neuron, mean(a_j) W_{l+1}[:, j], is added to the bias of the next layer.
    Inputs:     1) par:     weights
                2) X:       windows for the activation statistics
                3) f:       removed fraction of the hidden neurons (-)
                4) act:     activation
    Outputs:    1) new:     weights of the smaller network
                2) sizes:   new hidden layer sizes
    """
    acts = netForward(X, par, act)[1][0][1:]
    L = len(acts)
    sc = [a.std(axis=0) * np.linalg.norm(par['W%d' % (l + 2)], axis=0) for l, a in enumerate(acts)]
    sc = [c / np.linalg.norm(c) for c in sc]                        # layer-wise normalisation [8]
    allS = np.sort(np.concatenate(sc))
    t = allS[int(f * allS.size) - 1] if f > 0 else -1.0
    new = {k: v.copy() for k, v in par.items()}
    sizes = []
    for l in range(L):
        keep = sc[l] > t
        if not keep.any():
            keep[np.argmax(sc[l])] = True
        a = acts[l]
        nxt = 'W%d' % (l + 2)
        new['b%d' % (l + 2)] = new['b%d' % (l + 2)] + new[nxt][:, ~keep] @ a[:, ~keep].mean(axis=0)
        new['W%d' % (l + 1)] = new['W%d' % (l + 1)][keep]
        new['b%d' % (l + 1)] = new['b%d' % (l + 1)][keep]
        new[nxt] = new[nxt][:, keep]
        sizes.append(int(keep.sum()))

    return new, sizes


def nWeights(sizes, W):
    """
    Number of weights (multiply-adds per window) of an MLP W - sizes - 1 (biases not counted).
    Inputs:     1) sizes:   hidden layer sizes
                2) W:       input size
    Outputs:    1) n:       weights (-)
    """
    s = [W] + list(sizes) + [1]

    return int(sum(s[i] * s[i + 1] for i in range(len(s) - 1)))


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    W, act = setup['W'], setup['act']
    sizes0 = [W] + setup['hidden'] + [1]
    Ite, thTe = genJoule(setup['nTe'], 2 * setup['T'], setup, np.random.default_rng(setup['seedTe']))
    If, _ = genJoule(setup['nFit'], 2 * setup['T'], setup, np.random.default_rng(setup['seedFit']))
    Xte, Yte = makeWindows(Ite, W), thTe.reshape(-1, 1)
    Xf = makeWindows(If, W)
    nW0 = nWeights(setup['hidden'], W)
    L = len(setup['hidden'])
    keys = ['W%d' % l for l in range(1, L + 2)]
    print('Task: Joule task (i in ±%.0f A, W = %d); MLP %s, %s, %d weights + %d biases; %d test windows'
          % (setup['iMax'], W, sizes0, act, nW0, sum(setup['hidden']) + 1, Xte.shape[0]))

    # ==============================================================================
    # 1) Dense networks
    # ==============================================================================
    print('=' * 100)
    print('1) Dense networks: %d iterations, seeds %s' % (setup['iter'], setup['seeds']))
    print('=' * 100)
    init, dense = {}, {}
    for s in setup['seeds']:
        init[s] = initNet(sizes0, act, np.random.default_rng(s))
        dense[s] = trainMasked(init[s], None, setup, 1000 + s, setup['iter'], setup['lr'])
        print('seed %d: test RMSE %.4f K' % (s, rmseNet(dense[s], Xte, Yte, act)))
    eD = np.array([rmseNet(dense[s], Xte, Yte, act) for s in setup['seeds']])
    print('mean %.4f ± %.4f K' % (eD.mean(), eD.std()))

    # ==============================================================================
    # 2) One-shot pruning without retraining
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) One-shot pruning without retraining: test RMSE (K), mean of %d seeds' % len(setup['seeds']))
    print('=' * 100)
    sG = setup['sGrid']
    one = {m: np.zeros((len(setup['seeds']), len(sG))) for m in ['global', 'layer', 'random']}
    perLay = np.zeros((len(setup['seeds']), len(sG), L + 1))
    keepLag = np.zeros((len(setup['seeds']), len(sG), W))
    for j, s in enumerate(setup['seeds']):
        for i, sp in enumerate(sG):
            for m in one:
                mk = magMask(dense[s], sp, m, rng=np.random.default_rng(100 + i))
                p = {k: v.copy() for k, v in dense[s].items()}
                applyMask(p, mk)
                one[m][j, i] = rmseNet(p, Xte, Yte, act)
                if m == 'global':
                    perLay[j, i] = [1.0 - mk[k].mean() for k in keys]
                    keepLag[j, i] = mk['W1'].mean(axis=0)
    print('%-10s' % 'sparsity' + ''.join('%8.1f%%' % (100 * x) for x in sG))
    for m in one:
        print('%-10s' % m + ''.join('%9.4f' % v for v in one[m].mean(axis=0)))
    print('Sparsity per layer of the global mask (mean of seeds):')
    print('%-10s' % 'sparsity' + ''.join('%9s' % k for k in keys))
    for i, sp in enumerate(sG):
        print('%-10s' % ('%.1f %%' % (100 * sp)) + ''.join('%8.1f%%' % (100 * v) for v in perLay[:, i].mean(axis=0)))
    a = np.exp(-1.0 / setup['tau'])
    for i in [3, 5]:
        kl = keepLag[:, i].mean(axis=0)
        print('Global %.1f %%: input weights kept per lag: k = 0: %.3f, 1: %.3f, 10: %.3f, 20: %.3f, 40: %.3f, '
              '79: %.3f; correlation with a^(k−1): %.3f'
              % (100 * sG[i], kl[0], kl[1], kl[10], kl[20], kl[40], kl[79],
                 np.corrcoef(kl[1:], a ** np.arange(W - 1))[0, 1]))

    # ==============================================================================
    # 3) One-shot pruning with fine-tuning
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) One-shot global magnitude pruning + fine-tuning (%d iterations, η = %.0e), mean of %d seeds'
          % (setup['iterFt'], setup['lrFt'], len(setup['seeds'])))
    print('=' * 100)
    ft = np.zeros((len(setup['seeds']), len(sG)))
    ftPar = {}
    for j, s in enumerate(setup['seeds']):
        for i, sp in enumerate(sG):
            mk = magMask(dense[s], sp, 'global')
            ftPar[(s, i)] = trainMasked(dense[s], mk, setup, 2000 + s, setup['iterFt'], setup['lrFt'])
            ft[j, i] = rmseNet(ftPar[(s, i)], Xte, Yte, act)
    ftD = np.array([rmseNet(trainMasked(dense[s], None, setup, 2000 + s, setup['iterFt'], setup['lrFt']), Xte, Yte,
                            act) for s in setup['seeds']])
    print('dense + the same fine-tuning (control): %.4f ± %.4f K' % (ftD.mean(), ftD.std()))
    for i, sp in enumerate(sG):
        print('sparsity %5.1f %% (%4d weights): without fine-tuning %.4f K, with %.4f ± %.4f K'
              % (100 * sp, round((1 - sp) * nW0), one['global'][:, i].mean(), ft[:, i].mean(), ft[:, i].std()))

    # ==============================================================================
    # 4) Iterative magnitude pruning with rewinding (lottery ticket)
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Iterative magnitude pruning: %d rounds of %.0f %%, rewind to the initial weights, %d iterations per'
          ' round; seeds %s' % (setup['rounds'], 100 * setup['rate'], setup['iter'], setup['seedsImp']))
    print('=' * 100)
    nR = setup['rounds']
    sImp = 1 - (1 - setup['rate']) ** np.arange(1, nR + 1)
    tick = np.zeros((len(setup['seedsImp']), nR))
    rein = np.zeros((len(setup['seedsImp']), nR))
    tickPar, tickMask = {}, {}
    for j, s in enumerate(setup['seedsImp']):
        p, mk = dense[s], None
        for r in range(nR):
            mk = magMask(p, sImp[r], 'global', old=mk)
            p = trainMasked(init[s], mk, setup, 1000 + s, setup['iter'], setup['lr'])
            tick[j, r] = rmseNet(p, Xte, Yte, act)
            pR = initNet(sizes0, act, np.random.default_rng(500 + 10 * s + r))
            rein[j, r] = rmseNet(trainMasked(pR, mk, setup, 1000 + s, setup['iter'], setup['lr']), Xte, Yte, act)
            tickPar[(s, r)], tickMask[(s, r)] = p, mk
            print('seed %d, round %d: sparsity %5.1f %% (%4d weights): ticket %.4f K, same mask with random '
                  'weights %.4f K   (%.0f s)' % (s, r + 1, 100 * sparsity(mk), round((1 - sparsity(mk)) * nW0),
                                               tick[j, r], rein[j, r], time.time() - tStart))
    print('%-28s' % 'sparsity' + ''.join('%8.1f%%' % (100 * x) for x in sImp))
    print('%-28s' % 'ticket (rewind to init)' + ''.join('%9.4f' % v for v in tick.mean(axis=0)))
    print('%-28s' % 'same mask, random weights' + ''.join('%9.4f' % v for v in rein.mean(axis=0)))
    print('%-28s' % 'one-shot + fine-tuning' + ''.join('%9.4f' % v for v in ft[:, :nR].mean(axis=0)))
    lagT = np.mean([tickMask[(s, nR - 1)]['W1'].mean(axis=0) for s in setup['seedsImp']], axis=0)
    print('Ticket of round %d: sparsity per layer %s; input weights kept at lag 0: %.2f, 1-20: %.2f, 41-79: %.2f'
          % (nR, ', '.join('%s %.0f %%' % (k, 100 * (1 - np.mean([tickMask[(s, nR - 1)][k].mean()
                                                                  for s in setup['seedsImp']]))) for k in keys),
             lagT[0], lagT[1:21].mean(), lagT[41:].mean()))

    # ==============================================================================
    # 5) Structured pruning
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Structured pruning: remove hidden neurons (global ranking by std(a_j) ‖W_{l+1}[:, j]‖), fine-tune %d'
          ' iterations; small network of the same size from scratch (%d iterations)' % (setup['iterFt'], setup['iter']))
    print('=' * 100)
    nF = len(setup['fNeu'])
    stNo, stFt, stSc = np.zeros((len(setup['seeds']), nF)), np.zeros((len(setup['seeds']), nF)), \
        np.zeros((len(setup['seeds']), nF))
    stSize, stPar = {}, {}
    for j, s in enumerate(setup['seeds']):
        for i, f in enumerate(setup['fNeu']):
            p, sz = pruneNeurons(dense[s], Xf, f, act)
            stNo[j, i] = rmseNet(p, Xte, Yte, act)
            stPar[(s, i)] = trainMasked(p, None, setup, 2000 + s, setup['iterFt'], setup['lrFt'])
            stFt[j, i] = rmseNet(stPar[(s, i)], Xte, Yte, act)
            pS = initNet([W] + sz + [1], act, np.random.default_rng(s))
            stSc[j, i] = rmseNet(trainMasked(pS, None, setup, 1000 + s, setup['iter'], setup['lr']), Xte, Yte, act)
            stSize[(s, i)] = sz
            print('seed %d, %4.1f %% neurons removed: %-16s %4d weights; no fine-tuning %.4f, fine-tuned %.4f, '
                  'from scratch %.4f K' % (s, 100 * f, sz, nWeights(sz, W), stNo[j, i], stFt[j, i], stSc[j, i]))
    for i, f in enumerate(setup['fNeu']):
        nw = np.mean([nWeights(stSize[(s, i)], W) for s in setup['seeds']])
        print('%4.1f %% removed (mean %4.0f weights, %.0f %% of the dense): fine-tuned %.4f ± %.4f, from scratch '
              '%.4f ± %.4f K' % (100 * f, nw, 100 * nw / nW0, stFt[:, i].mean(), stFt[:, i].std(), stSc[:, i].mean(),
                                  stSc[:, i].std()))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, current i = sqrt(P), seed %d' % (ms.T, setup['seeds'][0]))
    print('=' * 100)
    s0 = setup['seeds'][0]
    iFt, iSt = 2, 2                                                 # 78 % one-shot + FT, 75 % neurons removed
    Xm = makeWindows(np.sqrt(np.append(ms.profile(), 0.0))[:, None, None], W)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    models = {'MLP 4 x 32, dense': dense[s0],
              'MLP, %.0f %% pruned + fine-tuned' % (100 * sG[iFt]): ftPar[(s0, iFt)],
              'MLP, lottery ticket %.0f %%' % (100 * sImp[-1]): tickPar[(s0, nR - 1)],
              'MLP %s, structured' % 'x'.join(str(n) for n in stSize[(s0, iSt)]): stPar[(s0, iSt)]}
    preds = {k: netForward(Xm, p, act)[0].ravel() / setup['Rth'] for k, p in models.items()}
    ms.report(y0, preds)
    ms.save('pruning', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('pruning', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    x = 100 * sG
    for m, lab in [('global', 'global magnitude'), ('layer', 'layer-wise magnitude'), ('random', 'random')]:
        ax[0, 0].semilogy(x, one[m].mean(axis=0), 'o-', ms=4, color=COLS[m], label=lab + ', no retraining')
    ax[0, 0].semilogy(x, ft.mean(axis=0), 's-', ms=4, color=COLS['ft'], label='global + fine-tuning')
    ax[0, 0].axhline(eD.mean(), color='k', lw=0.8, ls=':', label='dense')
    ax[0, 0].axhline(Yte.std(), color='k', lw=0.8, ls='--', label='std of θ (predict the mean)')
    ax[0, 0].set_xlabel('sparsity (%)')
    ax[0, 0].set_ylabel('test RMSE (K)')
    ax[0, 0].set_title('(a) One-shot pruning, mean of %d seeds' % len(setup['seeds']))
    ax[0, 0].legend(fontsize=7)
    xi = 100 * sImp
    ax[0, 1].semilogy(xi, tick.mean(axis=0), 'o-', ms=4, color=COLS['ticket'], label='lottery ticket (rewind to init)')
    ax[0, 1].semilogy(xi, rein.mean(axis=0), 's-', ms=4, color=COLS['reinit'], label='same mask, random weights')
    ax[0, 1].semilogy(x, ft.mean(axis=0), 'd--', ms=4, color=COLS['ft'], lw=1, label='one-shot + fine-tuning')
    ax[0, 1].axhline(eD.mean(), color='k', lw=0.8, ls=':', label='dense')
    ax[0, 1].set_xlabel('sparsity (%)')
    ax[0, 1].set_ylabel('test RMSE (K)')
    ax[0, 1].set_title('(b) Iterative pruning, mean of %d seeds' % len(setup['seedsImp']))
    ax[0, 1].legend(fontsize=7)
    xb = np.arange(L + 1)
    for n, i in enumerate([2, 4, 6]):
        ax[0, 2].bar(xb + (n - 1) * 0.27, 100 * perLay[:, i].mean(axis=0), width=0.27,
                     color=['#c9d3dd', '#7a9cc6', '#1f3b73'][n], label='global %.0f %%' % (100 * sG[i]))
    ax[0, 2].set_xticks(xb)
    ax[0, 2].set_xticklabels(['W%d\n%dx%d' % (l + 1, sizes0[l + 1], sizes0[l]) for l in range(L + 1)], fontsize=8)
    ax[0, 2].set_ylabel('pruned weights of the layer (%)')
    ax[0, 2].set_ylim(0, 125)
    ax[0, 2].set_title('(c) Sparsity per layer, global magnitude mask')
    ax[0, 2].legend(fontsize=8, ncol=3, loc='upper center')
    lags = np.arange(W)
    gEx = np.where(lags > 0, a ** (lags - 1.0), 0.0)
    for n, i in enumerate([1, 3]):
        kl = keepLag[:, i].mean(axis=0)
        ax[1, 0].plot(lags, kl / kl.max(), color=['#7a9cc6', '#1f3b73'][n],
                      label='global %.0f %% (max. %.2f)' % (100 * sG[i], kl.max()))
    ax[1, 0].plot(lags, lagT / lagT.max(), color=COLS['ticket'],
                  label='ticket %.0f %% (max. %.2f)' % (100 * sImp[-1], lagT.max()))
    ax[1, 0].plot(lags, gEx, color='#c9d3dd', lw=4, zorder=0, label='exact sensitivity a^(k−1)')
    ax[1, 0].set_xlabel('lag k (samples)')
    ax[1, 0].set_ylabel('input weights kept per lag / its maximum (-)')
    ax[1, 0].set_title('(d) Which input samples survive pruning')
    ax[1, 0].legend(fontsize=7)
    nwS = [np.mean([nWeights(stSize[(s, i)], W) for s in setup['seeds']]) for i in range(nF)]
    ax[1, 1].loglog(nwS, stFt.mean(axis=0), 'o-', color=COLS['struct'], label='pruned neurons + fine-tuning')
    ax[1, 1].loglog(nwS, stSc.mean(axis=0), 's-', color=COLS['scratch'], label='same size from scratch')
    ax[1, 1].loglog(nwS, stNo.mean(axis=0), 'x:', color=COLS['random'], label='pruned, no fine-tuning')
    ax[1, 1].loglog((1 - sG) * nW0, ft.mean(axis=0), 'd--', ms=4, color=COLS['ft'], lw=1,
                    label='unstructured + fine-tuning')
    ax[1, 1].axhline(eD.mean(), color='k', lw=0.8, ls=':', label='dense (%d weights)' % nW0)
    ax[1, 1].set_xlabel('remaining weights (-)')
    ax[1, 1].set_ylabel('test RMSE (K)')
    ax[1, 1].set_title('(e) Structured vs. unstructured, mean of %d seeds' % len(setup['seeds']))
    ax[1, 1].legend(fontsize=7)
    for i in range(nF):
        szM = np.mean([stSize[(s, i)] for s in setup['seeds']], axis=0)
        ax[1, 2].plot(np.arange(1, L + 1), szM, 'o-', color=plt.cm.Blues(0.4 + 0.15 * i),
                      label='%.1f %% removed' % (100 * setup['fNeu'][i]))
    ax[1, 2].set_xticks(np.arange(1, L + 1))
    ax[1, 2].set_xlabel('hidden layer l (-)')
    ax[1, 2].set_ylabel('neurons left (mean of seeds)')
    ax[1, 2].set_title('(f) Structured pruning: neurons left per layer')
    ax[1, 2].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/pruning.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
