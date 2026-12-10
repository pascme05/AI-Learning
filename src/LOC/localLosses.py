#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Local losses (a loss in every layer)
# File:         localLosses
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
Learning script for local losses [1-8]. Every hidden layer l of the MLP gets its own linear read-out (head)
ŷ_l = v_l^T a_l + c_l that predicts the temperature rise, and its own loss L_l = mean((ŷ_l − θ)²). The output layer
of the network is the head of the last layer. Four ways to train the same network are compared on the Joule task of
activationFunctions.py (input current i, P = R i², window W = 80):

    end-to-end (E2E):       L = L_L, gradient by backpropagation through all layers (reference)
    deep supervision (DS):  L = L_L + α Σ_{l<L} L_l, still backpropagated through all layers [1, 2]
    greedy layer-wise (GL): stage s trains layer s and its head with L_s, layers 1 ... s−1 frozen [3, 4, 6]
    decoupled local (DL):   all layers at once, layer l is trained only by L_l; no gradient passes from layer l to
                            layer l−1 (stop-gradient) [5, 6, 7]

Gradient of the pre-activation z_l = W_l a_{l−1} + b_l of layer l (δ_l = ∂L/∂z_l, ⊙: element-wise product):

    E2E:    δ_l = (W_{l+1}^T δ_{l+1}) ⊙ f'(z_l)
    DS:     δ_l = (W_{l+1}^T δ_{l+1} + α_l v_l ∂L_l/∂ŷ_l) ⊙ f'(z_l)          (α_L = 1)
    DL, GL: δ_l = (v_l ∂L_l/∂ŷ_l) ⊙ f'(z_l)                               (local, no W_{l+1}^T δ_{l+1})

The script has five parts:

    1) Four methods on a 4 x 32 SiLU MLP (2 seeds): test RMSE of the output and learning curves
    2) Linear probes: RMSE of the best linear read-out of θ from every hidden layer, for every method
    3) Deep sigmoid network (10 x 32, Glorot), where the gradient vanishes (activationFunctions.py, part 2): E2E vs.
       DS vs. DL, gradient norm per layer
    4) Memory and parallelism: activations that must be stored for the update, and the longest chain of dependent
       layer computations
    M) Mission profile (mission.py): the four methods of part 1

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.LOC.localLosses
Outputs:    console report, figures results/figures/localLosses.png and localLosses_mission.png,
            mission result src/Profile/mission/localLosses.npz

References:
[1] C.-Y. Lee, S. Xie, P. Gallagher, Z. Zhang and Z. Tu, "Deeply-supervised nets," Proc. AISTATS, 2015.
[2] C. Szegedy et al., "Going deeper with convolutions," Proc. CVPR, 2015.
[3] G. E. Hinton and R. R. Salakhutdinov, "Reducing the dimensionality of data with neural networks," Science,
    vol. 313, no. 5786, pp. 504-507, 2006.
[4] Y. Bengio, P. Lamblin, D. Popovici and H. Larochelle, "Greedy layer-wise training of deep networks," Proc.
    NeurIPS, 2007.
[5] A. Nøkland and L. H. Eidnes, "Training neural networks with local error signals," Proc. ICML, 2019.
[6] E. Belilovsky, M. Eickenberg and E. Oyallon, "Greedy layerwise learning can scale to ImageNet," Proc. ICML, 2019.
[7] E. Belilovsky, M. Eickenberg and E. Oyallon, "Decoupled greedy learning of CNNs," Proc. ICML, 2020.
[8] M. Jaderberg et al., "Decoupled neural interfaces using synthetic gradients," Proc. ICML, 2017.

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
from src.auxilary import makeWindows, adamStep
from src.ACT.activationFunctions import actFun, genJoule

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seedTe'] = 0                 # random seed of the test data (-), as activationFunctions.py
setup['seedFit'] = 20               # random seed of the data of the linear probes (-)
setup['seeds'] = [1, 2]             # seeds of the weight initialisation and the training data (-)
setup['W'] = 80                     # input window of the MLP (samples)
setup['tau'] = 20.0                 # thermal time constant (samples)
setup['Rth'] = 1.0                  # thermal resistance (K/W)
setup['Rel'] = 1.0                  # electrical resistance (Ω), P = R i²
setup['iMax'] = 1.0                 # largest current of the training data (A)
setup['T'] = 100                    # training sequence length (samples), test: 2T
setup['B'] = 32                     # batch size (sequences)
setup['nTe'] = 64                   # test sequences (-)
setup['nFit'] = 64                  # sequences for fitting the linear probes (-)
setup['iter'] = 1500                # training iterations (-); greedy: iter / L per stage
setup['lr'] = 1e-2                  # learning rate of Adam (-), cosine decay
setup['eval'] = 50                  # evaluation interval of the learning curves (iterations)
setup['alpha'] = 0.3                # weight of the hidden-layer losses of deep supervision (-)
setup['act'] = 'SiLU'               # activation of part 1
setup['hidden'] = [32, 32, 32, 32]  # hidden layers of part 1 (-)
setup['deepAct'] = 'sigmoid'        # activation of part 3
setup['deepHidden'] = [32] * 10     # hidden layers of part 3 (-)
setup['methods'] = ['E2E', 'DS', 'GL', 'DL']                            # methods of part 1

#######################################################################################################################
# Internal
#######################################################################################################################
HE = ['ReLU', 'leaky ReLU', 'ELU', 'GELU', 'SiLU']  # activations with He initialisation, others Glorot
NAMES = {'E2E': 'end-to-end', 'DS': 'deep supervision', 'GL': 'greedy layer-wise', 'DL': 'decoupled local'}
COLS = {'E2E': '#1f3b73', 'DS': '#2e7d32', 'GL': '#e08a00', 'DL': '#b3261e'}


#######################################################################################################################
# Network with one head per hidden layer
#######################################################################################################################
def initLoc(sizes, act, rng):
    """
    This function initialises an MLP with a linear head after every hidden layer: He-normal [He] for the ReLU family,
    Glorot-uniform otherwise; heads Glorot-uniform; zero biases.
    Inputs:     1) sizes:   [D, H_1, ..., H_L] (-)
                2) act:     activation
                3) rng:     numpy random generator
    Outputs:    1) par:     dict W1, b1, V1, c1, ..., WL, bL, VL, cL
    """
    par = {}
    for l in range(1, len(sizes)):
        nIn, nOut = sizes[l - 1], sizes[l]
        if act in HE:
            par['W%d' % l] = rng.normal(0.0, np.sqrt(2.0 / nIn), (nOut, nIn))
        else:
            s = np.sqrt(6.0 / (nIn + nOut))
            par['W%d' % l] = rng.uniform(-s, s, (nOut, nIn))
        par['b%d' % l] = np.zeros(nOut)
        s = np.sqrt(6.0 / (nOut + 1))
        par['V%d' % l] = rng.uniform(-s, s, (1, nOut))
        par['c%d' % l] = np.zeros(1)

    return par


def nLay(par):
    """
    Number of hidden layers of a network of initLoc.
    Inputs:     1) par:     weights
    Outputs:    1) L:       hidden layers (-)
    """
    return len(par) // 4


def fwdLoc(X, par, act):
    """
    This function computes the forward pass and the prediction of every head.
    Inputs:     1) X:       input windows (N x D)
                2) par:     weights (initLoc)
                3) act:     activation
    Outputs:    1) ys:      list of head outputs ŷ_1 ... ŷ_L (N x 1 each); ŷ_L is the network output
                2) cache:   activations a_0 ... a_L and derivatives f'(z_1) ... f'(z_L)
    """
    a, acts, ders, ys = X, [X], [], []
    for l in range(1, nLay(par) + 1):
        a, da = actFun(act, a @ par['W%d' % l].T + par['b%d' % l])
        acts.append(a)
        ders.append(da)
        ys.append(a @ par['V%d' % l].T + par['c%d' % l])

    return ys, (acts, ders)


def gradLoc(ys, Y, cache, par, method, alpha, layers=None):
    """
    This function computes the gradients of the four methods (see the description of the script).
    Inputs:     1) ys:      head outputs (fwdLoc)
                2) Y:       labels (N x 1)
                3) cache:   output of fwdLoc
                4) par:     weights
                5) method:  'E2E', 'DS', 'DL' or 'GL'
                6) alpha:   weight of the hidden-layer losses of DS (-)
                7) layers:  layers that are trained (GL: the current stage), None: all
    Outputs:    1) grad:    dict with the gradients of the trained parameters
                2) gn:      list of the norms ‖∂L/∂W_l‖ of the layers 1 ... L
    """
    acts, ders = cache
    L = nLay(par)
    layers = list(range(1, L + 1)) if layers is None else layers
    wHead = {l: (1.0 if l == L else (alpha if method == 'DS' else (1.0 if method in ['DL', 'GL'] else 0.0)))
             for l in range(1, L + 1)}
    grad, gn = {}, [0.0] * L
    up = np.zeros_like(acts[L])                                     # W_{l+1}^T δ_{l+1}, from the layer above
    for l in range(L, 0, -1):
        dy = wHead[l] * 2.0 * (ys[l - 1] - Y) / Y.size              # ∂L/∂ŷ_l, weighted
        gA = dy @ par['V%d' % l] + (up if method in ['E2E', 'DS'] else 0.0)
        delta = gA * ders[l - 1]
        if l in layers:
            grad['V%d' % l] = dy.T @ acts[l]
            grad['c%d' % l] = dy.sum(axis=0)
            grad['W%d' % l] = delta.T @ acts[l - 1]
            grad['b%d' % l] = delta.sum(axis=0)
            gn[l - 1] = float(np.linalg.norm(grad['W%d' % l]))
        up = delta @ par['W%d' % l]

    return grad, gn


#######################################################################################################################
# Training
#######################################################################################################################
def trainLoc(method, hidden, act, Xte, Yte, setup, seed):
    """
    This function trains the network with one of the four methods (Adam, gradient clipping to norm 1, cosine decay;
    greedy: one cosine cycle and a fresh Adam state per stage). All methods of one seed see the same initial weights
    and the same training data.
    Inputs:     1) method:      'E2E', 'DS', 'GL' or 'DL'
                2) hidden:      hidden layer sizes (-)
                3) act:         activation
                4) Xte, Yte:    test windows and labels
                5) setup:       settings
                6) seed:        seed of the initialisation and the data
    Outputs:    1) par:         trained weights
                2) hist:        dict it, test (RMSE of the output; GL: of the head of the current stage),
                                gn (gradient norms per layer at the first iteration), time per iteration (s)
    """
    rngI, rngD = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    par = initLoc([setup['W']] + hidden, act, rngI)
    L = len(hidden)
    stages = [[l] for l in range(1, L + 1)] if method == 'GL' else [list(range(1, L + 1))]
    nIt = setup['iter'] // len(stages)
    hist = {'it': [], 'test': [], 'gn': None}
    n = 0
    t0 = time.time()
    for layers in stages:
        keys = [k + '%d' % l for l in layers for k in 'WbVc']
        sub = {k: par[k] for k in keys}                            # same arrays: Adam updates par in place
        state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in sub.items()},
                 'v': {k: np.zeros_like(v) for k, v in sub.items()}}
        for j in range(nIt):
            if n % setup['eval'] == 0:
                hist['it'].append(n)
                hist['test'].append(rmseOut(par, Xte, Yte, act, layers[-1]))
            I, theta = genJoule(setup['B'], setup['T'], setup, rngD)
            X, Y = makeWindows(I, setup['W']), theta.reshape(-1, 1)
            ys, cache = fwdLoc(X, par, act)
            grad, gn = gradLoc(ys, Y, cache, par, method, setup['alpha'], layers)
            if hist['gn'] is None:
                hist['gn'] = gn
            g = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
            if g > 1.0:                                             # gradient clipping (norm 1)
                grad = {k: v / g for k, v in grad.items()}
            adamStep(sub, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * j / nIt)))
            n += 1
    hist['it'].append(n)
    hist['test'].append(rmseOut(par, Xte, Yte, act))
    hist['time'] = (time.time() - t0) / n

    return par, hist


def rmseOut(par, X, Y, act, head=None):
    """
    This function computes the RMSE of a head (default: the network output, head of the last layer); a diverged
    network counts as 1 K.
    Inputs:     1) par:     weights
                2) X, Y:    windows and labels
                3) act:     activation
                4) head:    layer of the head (1 ... L), None: L
    Outputs:    1) e:       RMSE (K)
    """
    head = nLay(par) if head is None else head
    with np.errstate(all='ignore'):
        e = float(np.sqrt(np.mean((fwdLoc(X, par, act)[0][head - 1] - Y) ** 2)))

    return e if np.isfinite(e) else 1.0


def probes(par, act, Xf, Yf, Xte, Yte):
    """
    This function fits the best linear read-out of θ from every hidden layer by least squares (on the fit data) and
    evaluates it on the test data, independent of the trained heads.
    Inputs:     1) par:         weights
                2) act:         activation
                3) Xf, Yf:      fit windows and labels
                4) Xte, Yte:    test windows and labels
    Outputs:    1) e:           list of test RMSE per layer (K); entry 0: linear read-out of the input window
    """
    aF, aT = fwdLoc(Xf, par, act)[1][0], fwdLoc(Xte, par, act)[1][0]
    e = []
    for A, B in zip(aF, aT):
        w = np.linalg.lstsq(np.hstack([A, np.ones((A.shape[0], 1))]), Yf, rcond=None)[0]
        e.append(float(np.sqrt(np.mean((np.hstack([B, np.ones((B.shape[0], 1))]) @ w - Yte) ** 2))))

    return e


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    W = setup['W']
    Ite, thTe = genJoule(setup['nTe'], 2 * setup['T'], setup, np.random.default_rng(setup['seedTe']))
    If, thF = genJoule(setup['nFit'], 2 * setup['T'], setup, np.random.default_rng(setup['seedFit']))
    Xte, Yte = makeWindows(Ite, W), thTe.reshape(-1, 1)
    Xf, Yf = makeWindows(If, W), thF.reshape(-1, 1)
    print('Task: Joule task of activationFunctions.py (i in ±%.0f A, W = %d); %d test windows'
          % (setup['iMax'], W, Xte.shape[0]))

    # ==============================================================================
    # 1) Four methods
    # ==============================================================================
    print('=' * 100)
    print('1) Four methods, MLP %s, %s, %d iterations (GL: %d per layer), α = %.1f, seeds %s'
          % (setup['hidden'], setup['act'], setup['iter'], setup['iter'] // len(setup['hidden']), setup['alpha'],
             setup['seeds']))
    print('=' * 100)
    runs = {}
    for m in setup['methods']:
        runs[m] = [trainLoc(m, setup['hidden'], setup['act'], Xte, Yte, setup, s) for s in setup['seeds']]
        te = [h['test'][-1] for _, h in runs[m]]
        print('%-4s %-18s test RMSE %.4f ± %.4f K   (%.1f ms per iteration)'
              % (m, NAMES[m], np.mean(te), np.std(te), 1e3 * np.mean([h['time'] for _, h in runs[m]])))

    # ==============================================================================
    # 2) Linear probes
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Linear probes: test RMSE (K) of the best linear read-out of θ from layer l (seed %d)'
          % setup['seeds'][0])
    print('=' * 100)
    L = len(setup['hidden'])
    prb = {m: probes(runs[m][0][0], setup['act'], Xf, Yf, Xte, Yte) for m in setup['methods']}
    heads = {m: [float(np.sqrt(np.mean((y - Yte) ** 2))) for y in fwdLoc(Xte, runs[m][0][0], setup['act'])[0]]
             for m in setup['methods']}
    print('%-22s' % 'layer' + ''.join('%9s' % ('input' if l == 0 else 'l = %d' % l) for l in range(L + 1)))
    for m in setup['methods']:
        print('%-22s' % (m + ', probe') + ''.join('%9.4f' % e for e in prb[m]))
        print('%-22s' % (m + ', own head') + ' ' * 9 + ''.join('%9.4f' % e for e in heads[m]))
    print('The input row is the linear filter on i (not i²): it cannot do better than the constant mean.')

    # ==============================================================================
    # 3) Deep sigmoid network
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Deep network: %d x %d, %s with Glorot weights, %d iterations, seed %d'
          % (len(setup['deepHidden']), setup['deepHidden'][0], setup['deepAct'], setup['iter'], setup['seeds'][0]))
    print('=' * 100)
    deep = {}
    for m in ['E2E', 'DS', 'DL']:
        deep[m] = trainLoc(m, setup['deepHidden'], setup['deepAct'], Xte, Yte, setup, setup['seeds'][0])
        gn = deep[m][1]['gn']
        print('%-4s %-18s test RMSE %.4f K;  first step ‖∂L/∂W_1‖ = %.1e, ‖∂L/∂W_%d‖ = %.1e (ratio %.1e)'
              % (m, NAMES[m], deep[m][1]['test'][-1], gn[0], len(gn), gn[-1], gn[0] / gn[-1]))

    # ==============================================================================
    # 4) Memory and parallelism
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Memory and parallelism per update (batch of %d windows, float64)' % (setup['B'] * setup['T']))
    print('=' * 100)
    nW = setup['B'] * setup['T']
    for hid in [setup['hidden'], setup['deepHidden']]:
        Lh = len(hid)
        memE = nW * (W + 2 * sum(hid)) * 8 / 2 ** 20                # a_0 ... a_L and f'(z_1 ... z_L)
        memL = nW * (W + 2 * max(hid)) * 8 / 2 ** 20                # one layer at a time
        print('%2d x %d: E2E/DS store %.1f MB, DL/GL %.1f MB (one layer); chain of dependent layer steps per update:'
              ' E2E/DS %d (forward + backward), DL %d (layers update in a pipeline)'
              % (Lh, hid[0], memE, memL, 2 * Lh, Lh + 1))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, current i = sqrt(P), models of seed %d'
          % (ms.T, setup['seeds'][0]))
    print('=' * 100)
    Xm = makeWindows(np.sqrt(np.append(ms.profile(), 0.0))[:, None, None], W)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    preds = {'MLP 4 x 32, %s' % NAMES[m]: fwdLoc(Xm, runs[m][0][0], setup['act'])[0][-1].ravel() / setup['Rth']
             for m in setup['methods']}
    ms.report(y0, preds)
    ms.save('localLosses', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('localLosses', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for m in setup['methods']:
        h = runs[m][0][1]
        ax[0, 0].semilogy(h['it'], h['test'], color=COLS[m], label=NAMES[m])
    for s in range(1, L):
        ax[0, 0].axvline(s * setup['iter'] // L, color=COLS['GL'], ls=':', lw=0.8)
    ax[0, 0].set_xlabel('iteration (-); dotted: next greedy stage (GL: head of the current layer)')
    ax[0, 0].set_ylabel('test RMSE of the output (K)')
    ax[0, 0].set_title('(a) Learning curves, %d x %d %s (seed %d)'
                       % (L, setup['hidden'][0], setup['act'], setup['seeds'][0]))
    ax[0, 0].legend(fontsize=8)
    te = [np.mean([h['test'][-1] for _, h in runs[m]]) for m in setup['methods']]
    teS = [np.std([h['test'][-1] for _, h in runs[m]]) for m in setup['methods']]
    xb = np.arange(len(setup['methods']))
    ax[0, 1].bar(xb, te, yerr=teS, color=[COLS[m] for m in setup['methods']])
    ax[0, 1].set_xticks(xb)
    ax[0, 1].set_xticklabels([NAMES[m].replace(' ', '\n', 1) for m in setup['methods']], fontsize=8)
    ax[0, 1].set_ylabel('test RMSE (K)')
    ax[0, 1].set_title('(b) Test error after %d iterations, mean of %d seeds' % (setup['iter'], len(setup['seeds'])))
    for m in setup['methods']:
        ax[0, 2].semilogy(range(L + 1), prb[m], 'o-', ms=4, color=COLS[m], label=NAMES[m] + ' (probe)')
        ax[0, 2].semilogy(range(1, L + 1), heads[m], 'x--', ms=5, color=COLS[m], lw=0.8)
    ax[0, 2].set_xticks(range(L + 1))
    ax[0, 2].set_xticklabels(['input'] + ['%d' % l for l in range(1, L + 1)])
    ax[0, 2].set_xlabel('layer l (-)')
    ax[0, 2].set_ylabel('test RMSE of a linear read-out (K)')
    ax[0, 2].set_title('(c) Linear probes (solid) and own heads (crosses)')
    ax[0, 2].legend(fontsize=7)
    for m in ['E2E', 'DS', 'DL']:
        h = deep[m][1]
        ax[1, 0].semilogy(h['it'], h['test'], color=COLS[m], label=NAMES[m])
    ax[1, 0].set_xlabel('iteration (-)')
    ax[1, 0].set_ylabel('test RMSE of the output (K)')
    ax[1, 0].set_title('(d) Deep %s network, %d x %d' % (setup['deepAct'], len(setup['deepHidden']),
                                                        setup['deepHidden'][0]))
    ax[1, 0].legend(fontsize=8)
    for m in ['E2E', 'DS', 'DL']:
        ax[1, 1].semilogy(range(1, len(setup['deepHidden']) + 1), deep[m][1]['gn'], 'o-', ms=4, color=COLS[m],
                          label=NAMES[m])
    ax[1, 1].set_xlabel('layer l (-)')
    ax[1, 1].set_ylabel('‖∂L/∂W_l‖ at the first step (-)')
    ax[1, 1].set_title('(e) Gradient per layer, deep %s network' % setup['deepAct'])
    ax[1, 1].legend(fontsize=8)
    Lh = np.arange(1, 21)
    nW = setup['B'] * setup['T']
    ax[1, 2].plot(Lh, nW * (W + 2 * 32 * Lh) * 8 / 2 ** 20, color=COLS['E2E'], label='E2E, DS: all layers')
    ax[1, 2].plot(Lh, nW * (W + 2 * 32) * 8 / 2 ** 20 * np.ones_like(Lh), color=COLS['DL'], label='DL, GL: one layer')
    ax[1, 2].set_xlabel('hidden layers L (N = 32) (-)')
    ax[1, 2].set_ylabel('stored activations per update (MB)')
    ax[1, 2].set_title('(f) Memory for the update, batch of %d windows' % nW)
    ax[1, 2].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/localLosses.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
