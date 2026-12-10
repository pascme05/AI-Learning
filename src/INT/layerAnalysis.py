#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Where is it learned? (layer analysis of an MLP)
# File:         layerAnalysis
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
Learning script for the question where inside a trained network the parts of the task are learned [1-6]. The
4 x 32 SiLU MLP of localLosses.py (end-to-end) is trained on the Joule task of activationFunctions.py (input current
i, P = R i², window W = 80, θ_{n+1} = a θ_n + (1 − a) R_th R i_n²) with three seeds and then taken apart with five
tools:

    1) Training: 3 seeds, test RMSE, weight checkpoints during training
    2) Linear probes [1]: coefficient of determination R² of the best linear read-out of six physical quantities from
       every layer, trained network vs. the same network at initialisation (random features)
    3) Layer rewinding [2]: one layer is set back to its weights at an earlier checkpoint (iteration 0:
       re-initialisation) or to fresh random weights, all other layers stay trained; test RMSE
    4) Representation similarity [3]: linear CKA between the layers of networks trained from different seeds, and
       between every layer and its own state at initialisation; relative weight change per layer
    5) Input sensitivity [4, 5]: mean |∂ŷ/∂i_{n−k}| over the test windows vs. the lag k, compared with the exact
       sensitivity of the RC element
    M) Mission profile (mission.py): the trained network and the network with its most and least critical layer
       re-initialised

Linear probe of a quantity q from layer l (activations A_l, fit and test data separate):

    w = argmin ‖[A_l 1] w − q‖²,        R² = 1 − mean((q̂ − q)²) / var(q)          (on the test data)

Linear centred kernel alignment (CKA) of two representations X (n x p) and Y (n x r) of the same n inputs [3]:

    CKA(X, Y) = ‖Y_c^T X_c‖_F² / (‖X_c^T X_c‖_F ‖Y_c^T Y_c‖_F),      X_c, Y_c: column means removed

CKA = 1 if Y is an orthogonal transform and scaling of X (the same features in another basis), 0 if unrelated.

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.INT.layerAnalysis
Outputs:    console report, figures results/figures/layerAnalysis.png and layerAnalysis_mission.png,
            mission result src/Profile/mission/layerAnalysis.npz

References:
[1] G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes," Proc. ICLR Workshop,
    2017.
[2] C. Zhang, S. Bengio and Y. Singer, "Are all layers created equal?," Journal of Machine Learning Research, vol. 23,
    no. 67, pp. 1-28, 2022.
[3] S. Kornblith, M. Norouzi, H. Lee and G. Hinton, "Similarity of neural network representations revisited," Proc.
    ICML, 2019.
[4] K. Simonyan, A. Vedaldi and A. Zisserman, "Deep inside convolutional networks: visualising image classification
    models and saliency maps," Proc. ICLR Workshop, 2014.
[5] J. Yosinski, J. Clune, Y. Bengio and H. Lipson, "How transferable are features in deep neural networks?," Proc.
    NeurIPS, 2014.
[6] M. Raghu, J. Gilmer, J. Yosinski and J. Sohl-Dickstein, "SVCCA: singular vector canonical correlation analysis
    for deep learning dynamics and interpretability," Proc. NeurIPS, 2017.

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
import copy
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
setup['seedFit'] = 20               # random seed of the data of the linear probes (-), as localLosses.py
setup['seedRnd'] = 99               # random seed of the fresh weights of part 3 (-)
setup['seeds'] = [1, 2, 3]          # seeds of the weight initialisation and the training data (-)
setup['W'] = 80                     # input window of the MLP (samples)
setup['tau'] = 20.0                 # thermal time constant of the task (samples)
setup['Rth'] = 1.0                  # thermal resistance (K/W)
setup['Rel'] = 1.0                  # electrical resistance (Ω), P = R i²
setup['iMax'] = 1.0                 # largest current of the training data (A)
setup['T'] = 100                    # training sequence length (samples), test: 2T
setup['B'] = 32                     # batch size (sequences)
setup['nTe'] = 64                   # test sequences (-)
setup['nFit'] = 64                  # sequences for fitting the linear probes (-)
setup['iter'] = 1500                # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-), cosine decay
setup['act'] = 'SiLU'               # activation (-)
setup['hidden'] = [32, 32, 32, 32]  # hidden layers (-)
setup['ckpt'] = [0, 10, 30, 100, 300, 1500]           # iterations of the stored checkpoints (-)
setup['tauProbe'] = [5.0, 20.0, 60.0]                 # time constants of the probed temperatures (samples)
setup['lagProbe'] = 40              # lag of the probed past power P_{n−k} (samples), 2τ
setup['nCka'] = 4000                # windows used for CKA (-)

#######################################################################################################################
# Internal
#######################################################################################################################
COLS = ['#1f3b73', '#b3261e', '#2e7d32', '#e08a00', '#6a1b9a', '#00838f']


#######################################################################################################################
# Training with checkpoints
#######################################################################################################################
def trainCk(setup, seed, Xte, Yte):
    """
    This function trains the MLP end-to-end (Adam, gradient clipping to norm 1, cosine decay, as activationFunctions.py)
    and stores copies of the weights at the iterations setup['ckpt'].
    Inputs:     1) setup:       settings
                2) seed:        seed of the initialisation and the training data
                3) Xte, Yte:    test windows and labels
    Outputs:    1) par:         trained weights
                2) ck:          dict iteration -> weights
                3) rmse:        test RMSE of the trained network (K)
    """
    rngI, rngD = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    par = initNet([setup['W']] + setup['hidden'] + [1], setup['act'], rngI)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    ck = {}
    for n in range(setup['iter'] + 1):
        if n in setup['ckpt']:
            ck[n] = copy.deepcopy(par)
        if n == setup['iter']:
            break
        I, theta = genJoule(setup['B'], setup['T'], setup, rngD)
        X, Y = makeWindows(I, setup['W']), theta.reshape(-1, 1)
        Yp, cache = netForward(X, par, setup['act'])
        grad = netBackward(mseLoss(Yp, Y)[1], cache, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))

    return par, ck, rmseNet(par, Xte, Yte, setup['act'])


def rmseNet(par, X, Y, act):
    """
    Test RMSE of the network output (K).
    Inputs:     1) par:     weights
                2) X, Y:    windows and labels
                3) act:     activation
    Outputs:    1) e:       RMSE (K)
    """
    return float(np.sqrt(np.mean((netForward(X, par, act)[0] - Y) ** 2)))


def layerReps(par, X, act):
    """
    This function returns the representation of every layer: input window, hidden layers 1 ... L, output.
    Inputs:     1) par:     weights
                2) X:       input windows (N x W)
                3) act:     activation
    Outputs:    1) reps:    list of arrays (N x p_l), length L + 2
    """
    y, (acts, _) = netForward(X, par, act)

    return acts + [y]


#######################################################################################################################
# Analysis tools
#######################################################################################################################
def probeR2(Af, qf, At, qt):
    """
    This function fits the best linear read-out (with bias) of a quantity on the fit data and returns its R² on the
    test data.
    Inputs:     1) Af, qf:  representation (N x p) and quantity (N) of the fit data
                2) At, qt:  the same for the test data
    Outputs:    1) r2:      coefficient of determination on the test data (-)
    """
    w = np.linalg.lstsq(np.hstack([Af, np.ones((Af.shape[0], 1))]), qf, rcond=None)[0]
    e = np.hstack([At, np.ones((At.shape[0], 1))]) @ w - qt

    return float(1.0 - np.mean(e ** 2) / np.var(qt))


def linCka(X, Y):
    """
    This function computes the linear centred kernel alignment of two representations of the same inputs [3].
    Inputs:     1) X:       representation (N x p)
                2) Y:       representation (N x r)
    Outputs:    1) cka:     similarity in [0, 1] (-)
    """
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    num = np.linalg.norm(Yc.T @ Xc) ** 2
    den = np.linalg.norm(Xc.T @ Xc) * np.linalg.norm(Yc.T @ Yc)

    return float(num / den) if den > 0 else 0.0


def inputGrad(par, X, act):
    """
    This function computes the gradient of the network output with respect to every input sample, ∂ŷ/∂x_k, by
    backpropagation of ∂ŷ/∂ŷ = 1 down to the input.
    Inputs:     1) par:     weights
                2) X:       input windows (N x W)
                3) act:     activation
    Outputs:    1) g:       gradients (N x W), column k = lag k
    """
    _, (_, ders) = netForward(X, par, act)
    nL = len(par) // 2
    delta = np.ones((X.shape[0], 1))
    for l in range(nL, 1, -1):
        delta = (delta @ par['W%d' % l]) * ders[l - 2]

    return delta @ par['W1']


def quantities(I, setup):
    """
    This function computes the probed physical quantities of every window (row order of makeWindows: t·B + b).
    Inputs:     1) I:       current (T x B x 1, A)
                2) setup:   settings
    Outputs:    1) q:       dict name -> array (T·B)
    """
    T, B, _ = I.shape
    k = setup['lagProbe']
    P = setup['Rel'] * I[:, :, 0] ** 2
    Pm1 = np.vstack([np.zeros((1, B)), P[:-1]])                     # P_{n−1}: the newest power θ_n depends on
    Pmk = np.vstack([np.zeros((k + 1, B)), P[:-k - 1]])             # P_{n−1−k}
    Im1 = np.vstack([np.zeros((1, B)), I[:-1, :, 0]])
    q = {'i_{n-1}': Im1.ravel(), 'P_{n-1}': Pm1.ravel(), 'P_{n-%d}' % (k + 1): Pmk.ravel()}
    for tau in setup['tauProbe']:
        a = np.exp(-1.0 / tau)
        th = np.zeros((T, B))
        for t in range(1, T):
            th[t] = a * th[t - 1] + (1 - a) * setup['Rth'] * P[t - 1]
        q['θ (τ = %d)' % tau] = th.ravel()

    return q


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    W, act = setup['W'], setup['act']
    Ite, thTe = genJoule(setup['nTe'], 2 * setup['T'], setup, np.random.default_rng(setup['seedTe']))
    If, _ = genJoule(setup['nFit'], 2 * setup['T'], setup, np.random.default_rng(setup['seedFit']))
    Xte, Yte = makeWindows(Ite, W), thTe.reshape(-1, 1)
    Xf = makeWindows(If, W)
    L = len(setup['hidden'])
    names = ['input'] + ['%d' % l for l in range(1, L + 1)] + ['out']   # layers of the representations
    print('Task: Joule task (i in ±%.0f A, W = %d, τ = %.0f); MLP %s, %s; %d test windows'
          % (setup['iMax'], W, setup['tau'], [W] + setup['hidden'] + [1], act, Xte.shape[0]))

    # ==============================================================================
    # 1) Training
    # ==============================================================================
    print('=' * 100)
    print('1) End-to-end training, %d iterations, seeds %s, checkpoints at %s'
          % (setup['iter'], setup['seeds'], setup['ckpt']))
    print('=' * 100)
    runs = {}
    for s in setup['seeds']:
        runs[s] = trainCk(setup, s, Xte, Yte)
        print('seed %d: test RMSE %.4f K (at initialisation %.3f K)'
              % (s, runs[s][2], rmseNet(runs[s][1][0], Xte, Yte, act)))
    eRef = np.array([runs[s][2] for s in setup['seeds']])
    print('mean %.4f ± %.4f K; standard deviation of θ: %.3f K' % (eRef.mean(), eRef.std(), Yte.std()))

    # ==============================================================================
    # 2) Linear probes
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Linear probes: test R² of the best linear read-out from every layer (mean of %d seeds)'
          % len(setup['seeds']))
    print('=' * 100)
    qF, qT = quantities(If, setup), quantities(Ite, setup)
    r2 = {'trained': {q: np.zeros((len(setup['seeds']), L + 2)) for q in qT},
          'init': {q: np.zeros((len(setup['seeds']), L + 2)) for q in qT}}
    for j, s in enumerate(setup['seeds']):
        for st, p in [('trained', runs[s][0]), ('init', runs[s][1][0])]:
            rF, rT = layerReps(p, Xf, act), layerReps(p, Xte, act)
            for q in qT:
                r2[st][q][j] = [probeR2(a, qF[q], b, qT[q]) for a, b in zip(rF, rT)]
    print('%-26s' % 'layer' + ''.join('%8s' % n for n in names))
    for q in qT:
        for st in ['init', 'trained']:
            print('%-26s' % ('%s, %s' % (q, st)) + ''.join('%8.3f' % v for v in r2[st][q].mean(axis=0)))
    print('i_{n-1} is the input itself (R² = 1 at the input); P_{n-1} = R i² cannot be read linearly from i.')
    print('The window of %d samples holds %.0f %% of the step response for τ = 60 (probe limited by the window).'
          % (W, 100 * (1 - np.exp(-W / 60.0))))

    # ==============================================================================
    # 3) Layer rewinding
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Layer rewinding: layer l set back to checkpoint c (0: re-initialisation) or to fresh random weights,')
    print('   other layers trained; test RMSE (K), mean of %d seeds (trained: %.4f K)' % (len(setup['seeds']),
                                                                                       eRef.mean()))
    print('=' * 100)
    nP = L + 1                                                      # weight layers 1 ... L + 1 (output)
    rew = np.zeros((len(setup['seeds']), nP, len(setup['ckpt'])))
    rnd = np.zeros((len(setup['seeds']), nP))
    for j, s in enumerate(setup['seeds']):
        par, ck, _ = runs[s]
        fresh = initNet([W] + setup['hidden'] + [1], act, np.random.default_rng(setup['seedRnd']))
        for l in range(1, nP + 1):
            for c, it in enumerate(setup['ckpt']):
                p = dict(par)
                p['W%d' % l], p['b%d' % l] = ck[it]['W%d' % l], ck[it]['b%d' % l]
                rew[j, l - 1, c] = rmseNet(p, Xte, Yte, act)
            p = dict(par)
            p['W%d' % l], p['b%d' % l] = fresh['W%d' % l], fresh['b%d' % l]
            rnd[j, l - 1] = rmseNet(p, Xte, Yte, act)
    print('%-10s' % 'layer' + ''.join('%10s' % ('it %d' % c) for c in setup['ckpt']) + '%10s' % 'random')
    for l in range(nP):
        print('%-10s' % ('W%d' % (l + 1)) + ''.join('%10.4f' % v for v in rew[:, l].mean(axis=0))
              + '%10.3f' % rnd[:, l].mean())
    eInit = rew[:, :, 0].mean(axis=0)
    lCrit, lRob = int(np.argmax(eInit)) + 1, int(np.argmin(eInit)) + 1
    print('Most critical layer W%d (re-init %.3f K), most robust W%d (re-init %.4f K, %.1f x the trained error).'
          % (lCrit, eInit[lCrit - 1], lRob, eInit[lRob - 1], eInit[lRob - 1] / eRef.mean()))

    # ==============================================================================
    # 4) Representation similarity and weight change
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Linear CKA on %d test windows; relative weight change ‖W_end − W_0‖ / ‖W_0‖' % setup['nCka'])
    print('=' * 100)
    Xc = Xte[np.random.default_rng(3).choice(Xte.shape[0], setup['nCka'], replace=False)]
    reps = {s: layerReps(runs[s][0], Xc, act) for s in setup['seeds']}
    pairs = [(a, b) for i, a in enumerate(setup['seeds']) for b in setup['seeds'][i + 1:]]
    cka = np.mean([[[linCka(reps[a][i], reps[b][k]) for k in range(L + 2)] for i in range(L + 2)]
                   for a, b in pairs], axis=0)
    print('CKA between seeds (rows: layer of seed a, columns: layer of seed b, mean of %d pairs)' % len(pairs))
    print('%-8s' % '' + ''.join('%8s' % n for n in names))
    for i in range(L + 2):
        print('%-8s' % names[i] + ''.join('%8.3f' % v for v in cka[i]))
    ckaInit = np.array([[linCka(reps[s][i], layerReps(runs[s][1][0], Xc, act)[i]) for i in range(L + 2)]
                        for s in setup['seeds']])
    ckaIn = np.array([[linCka(reps[s][0], reps[s][i]) for i in range(L + 2)] for s in setup['seeds']])
    dW = np.array([[np.linalg.norm(runs[s][0]['W%d' % l] - runs[s][1][0]['W%d' % l])
                    / np.linalg.norm(runs[s][1][0]['W%d' % l]) for l in range(1, nP + 1)] for s in setup['seeds']])
    print('%-26s' % 'layer' + ''.join('%8s' % n for n in names))
    print('%-26s' % 'CKA same seeds, trained-init' + ''.join('%8.3f' % v for v in ckaInit.mean(axis=0)))
    print('%-26s' % 'CKA with the input' + ''.join('%8.3f' % v for v in ckaIn.mean(axis=0)))
    print('%-26s' % 'relative weight change' + ' ' * 8 + ''.join('%8.2f' % v for v in dW.mean(axis=0)))

    # ==============================================================================
    # 5) Input sensitivity
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Input sensitivity: mean |∂ŷ/∂i_{n−k}| over the test windows vs. exact 2 R_th R (1 − a) a^{k−1} E|i|')
    print('=' * 100)
    a = np.exp(-1.0 / setup['tau'])
    lags = np.arange(W)
    absI = np.abs(Xte)                                              # |i_{n−k}| of every window and lag
    gEx = 2 * setup['Rth'] * setup['Rel'] * (1 - a) * np.where(lags > 0, a ** (lags - 1.0), 0.0)
    sEx = np.mean(absI * gEx, axis=0)                               # exact mean |∂θ/∂i_{n−k}|
    sNet = np.array([np.mean(np.abs(inputGrad(runs[s][0], Xte, act)), axis=0) for s in setup['seeds']])
    sInit = np.mean(np.abs(inputGrad(runs[setup['seeds'][0]][1][0], Xte, act)), axis=0)
    for k in [0, 1, 5, 20, 40, 79]:
        print('lag %2d: network %.4f ± %.4f, exact %.4f, at initialisation %.4f K/A'
              % (k, sNet[:, k].mean(), sNet[:, k].std(), sEx[k], sInit[k]))
    print('Sum over all lags: network %.3f, exact %.3f K/A; correlation network-exact %.3f'
          % (sNet.mean(axis=0).sum(), sEx.sum(), np.corrcoef(sNet.mean(axis=0), sEx)[0, 1]))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, current i = sqrt(P), seed %d' % (ms.T, setup['seeds'][0]))
    print('=' * 100)
    s0 = setup['seeds'][0]
    Xm = makeWindows(np.sqrt(np.append(ms.profile(), 0.0))[:, None, None], W)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    preds = {'MLP 4 x 32, trained': netForward(Xm, runs[s0][0], act)[0].ravel() / setup['Rth']}
    for l in [lRob, lCrit]:
        p = dict(runs[s0][0])
        p['W%d' % l], p['b%d' % l] = runs[s0][1][0]['W%d' % l], runs[s0][1][0]['b%d' % l]
        preds['MLP 4 x 32, W%d re-initialised' % l] = netForward(Xm, p, act)[0].ravel() / setup['Rth']
    ms.report(y0, preds)
    ms.save('layerAnalysis', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('layerAnalysis', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    xl = np.arange(L + 2)
    for i, q in enumerate(list(qT)[:3]):
        ax[0, 0].plot(xl, r2['trained'][q].mean(axis=0), 'o-', ms=4, color=COLS[i], label=q + ', trained')
        ax[0, 0].plot(xl, r2['init'][q].mean(axis=0), 's:', ms=3, color=COLS[i], lw=0.9, label=q + ', init')
    for i, q in enumerate(list(qT)[3:]):
        ax[0, 1].plot(xl, r2['trained'][q].mean(axis=0), 'o-', ms=4, color=COLS[3 + i], label=q + ', trained')
        ax[0, 1].plot(xl, r2['init'][q].mean(axis=0), 's:', ms=3, color=COLS[3 + i], lw=0.9, label=q + ', init')
    for k, t in [(0, '(a) Probes of the input and the losses'), (1, '(b) Probes of temperatures with other τ')]:
        ax[0, k].set_xticks(xl)
        ax[0, k].set_xticklabels(names)
        ax[0, k].set_ylim(-0.05, 1.3)
        ax[0, k].set_xlabel('layer (-); solid: trained, dotted: at initialisation')
        ax[0, k].set_ylabel('test R² of a linear read-out (-)')
        ax[0, k].set_title(t)
        ax[0, k].legend(fontsize=7, ncol=3, loc='upper center')
    im = ax[0, 2].imshow(np.log10(rew.mean(axis=0)), cmap='Blues', aspect='auto')
    for l in range(nP):
        for c in range(len(setup['ckpt'])):
            v = rew[:, l, c].mean()
            ax[0, 2].text(c, l, '%.3f' % v, ha='center', va='center', fontsize=7,
                          color='w' if np.log10(v) > np.log10(rew.mean(axis=0)).mean() else 'k')
    ax[0, 2].set_xticks(range(len(setup['ckpt'])))
    ax[0, 2].set_xticklabels(setup['ckpt'])
    ax[0, 2].set_yticks(range(nP))
    ax[0, 2].set_yticklabels(['W%d' % (l + 1) for l in range(nP)])
    ax[0, 2].set_xlabel('checkpoint the layer is rewound to (iteration)')
    ax[0, 2].set_ylabel('rewound layer (-)')
    ax[0, 2].set_title('(c) Test RMSE (K) after rewinding one layer')
    fig.colorbar(im, ax=ax[0, 2], label='log10 RMSE (K)')
    im = ax[1, 0].imshow(cka, cmap='Blues', vmin=0, vmax=1, origin='lower')
    for i in range(L + 2):
        for k in range(L + 2):
            ax[1, 0].text(k, i, '%.2f' % cka[i, k], ha='center', va='center', fontsize=7,
                          color='w' if cka[i, k] > 0.6 else 'k')
    ax[1, 0].set_xticks(xl)
    ax[1, 0].set_xticklabels(names)
    ax[1, 0].set_yticks(xl)
    ax[1, 0].set_yticklabels(names)
    ax[1, 0].set_xlabel('layer of network b (-)')
    ax[1, 0].set_ylabel('layer of network a (-)')
    ax[1, 0].set_title('(d) Linear CKA between seeds, mean of %d pairs' % len(pairs))
    fig.colorbar(im, ax=ax[1, 0])
    ax[1, 1].plot(xl, ckaInit.mean(axis=0), 'o-', color=COLS[0], label='CKA(trained, init), same layer')
    ax[1, 1].plot(xl, ckaIn.mean(axis=0), 's-', color=COLS[2], label='CKA(layer, input)')
    ax[1, 1].bar(xl[1:], dW.mean(axis=0), yerr=dW.std(axis=0), color='#c9d3dd', width=0.5,
                 label='‖W_end − W_0‖ / ‖W_0‖ (layer into)')
    ax[1, 1].set_xticks(xl)
    ax[1, 1].set_xticklabels(names)
    ax[1, 1].set_xlabel('layer (-)')
    ax[1, 1].set_ylabel('(-)')
    ax[1, 1].set_title('(e) Change by training, per layer')
    ax[1, 1].legend(fontsize=7)
    ax[1, 2].plot(lags, sEx, color='#c9d3dd', lw=4, label='exact RC element')
    ax[1, 2].plot(lags, sNet.mean(axis=0), '--', color=COLS[0], lw=1.3, label='trained network (mean of seeds)')
    ax[1, 2].plot(lags, sInit, ':', color=COLS[1], lw=1.0, label='network at initialisation')
    ax[1, 2].set_xlabel('lag k (samples)')
    ax[1, 2].set_ylabel('mean |∂ŷ/∂i_{n−k}| (K/A)')
    ax[1, 2].set_title('(f) Input sensitivity: which past samples are used')
    ax[1, 2].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/layerAnalysis.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
