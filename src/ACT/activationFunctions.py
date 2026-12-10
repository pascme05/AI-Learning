#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Activation functions
# File:         activationFunctions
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
Learning script for activation functions [1-10]. The MLP of dnnBasics.py (hidden [32, 32]) is trained with eight
activation functions on a Joule-heating version of the RC task of the reference plate: the input is the current i(t)
instead of the losses, so that the losses P = R i² are a quadratic function of the input and the network must be
non-linear (with R = 1 Ω and R_th = 1 K/W the steady rise is θ_ss = i² K). The window is W = 80 = 4τ instead of 40:
it holds 98 % of the step response, so that the window does not mask the differences of the activations. The script
has six parts:

    1) Functions and derivatives: value range, slope at zero, largest slope, derivative check by central differences
    2) Signal propagation at initialisation through a deep stack (20 layers of 64 neurons): standard deviation of the
       activations and gradient norm per layer, Glorot [2] vs. He [3] initialisation
    3) Training of the eight activations on the Joule task (Adam, 3 seeds): test RMSE and learning curves
    4) Dead ReLUs: fraction of hidden neurons that are zero for all test windows, for three learning rates
    5) Extrapolation: steady rise for constant currents |i| up to 2 A, twice the training range of 1 A
    M) Mission profile (mission.py): i(t) = sqrt(P(t)), so that the target is the common 0D mission output

Activation functions a = f(z) (z: pre-activation of a neuron):

    linear:      f = z                                            (no activation; the network is a linear filter)
    sigmoid:     f = σ(z) = 1 / (1 + e^{-z}),       f' = σ (1 − σ) ≤ 1/4
    tanh:        f = tanh(z),                       f' = 1 − tanh² ≤ 1
    ReLU:        f = max(0, z),                     f' = 1 for z > 0, else 0 [4, 5]
    leaky ReLU:  f = max(0.01 z, z),                f' = 1 or 0.01 [6]
    ELU:         f = z for z > 0, else e^z − 1,     f' = 1 or e^z [7]
    GELU:        f = z Φ(z) ≈ ½ z (1 + tanh(c (z + 0.044715 z³))),  c = sqrt(2/π) [8]
    SiLU/Swish:  f = z σ(z),                        f' = σ + z σ (1 − σ) [9, 10]

Backpropagation through a layer: δ_{l−1} = (W_l^T δ_l) ⊙ f'(z_{l−1}); over L layers the gradient is multiplied by L
factors W^T diag(f'). The initialisation keeps their product near one: Var(W) = 2/(n_in + n_out) for tanh [2],
Var(W) = 2/n_in for ReLU, which zeroes half of the inputs [3].

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.ACT.activationFunctions
Outputs:    console report, figures results/figures/activationFunctions.png and activationFunctions_mission.png,
            mission result src/Profile/mission/activationFunctions.npz

References:
[1] I. Goodfellow, Y. Bengio and A. Courville, Deep Learning. MIT Press, 2016, ch. 6.3.
[2] X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," Proc.
    AISTATS, 2010.
[3] K. He, X. Zhang, S. Ren and J. Sun, "Delving deep into rectifiers: surpassing human-level performance on ImageNet
    classification," Proc. ICCV, 2015.
[4] V. Nair and G. E. Hinton, "Rectified linear units improve restricted Boltzmann machines," Proc. ICML, 2010.
[5] X. Glorot, A. Bordes and Y. Bengio, "Deep sparse rectifier neural networks," Proc. AISTATS, 2011.
[6] A. L. Maas, A. Y. Hannun and A. Y. Ng, "Rectifier nonlinearities improve neural network acoustic models," Proc.
    ICML Workshop on Deep Learning for Audio, Speech and Language Processing, 2013.
[7] D.-A. Clevert, T. Unterthiner and S. Hochreiter, "Fast and accurate deep network learning by exponential linear
    units (ELUs)," Proc. ICLR, 2016.
[8] D. Hendrycks and K. Gimpel, "Gaussian error linear units (GELUs)," arXiv:1606.08415, 2016.
[9] S. Elfwing, E. Uchibe and K. Doya, "Sigmoid-weighted linear units for neural network function approximation in
    reinforcement learning," Neural Networks, vol. 107, pp. 3-11, 2018.
[10] P. Ramachandran, B. Zoph and Q. V. Le, "Searching for activation functions," Proc. ICLR Workshop, 2018.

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

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed of the test data (-)
setup['seeds'] = [1, 2, 3]          # seeds of the weight initialisation and the training data (-)
setup['W'] = 80                     # input window of the MLP (samples), 4τ: holds 98 % of the step response
setup['hidden'] = [32, 32]          # neurons per hidden layer (-)
setup['tau'] = 20.0                 # thermal time constant (samples), τ_c of the plate
setup['Rth'] = 1.0                  # thermal resistance (K/W)
setup['Rel'] = 1.0                  # electrical resistance (Ω), P = R i²
setup['iMax'] = 1.0                 # largest current of the training data (A)
setup['T'] = 100                    # training sequence length (samples), test: 2T
setup['B'] = 32                     # batch size (sequences), fresh data in every iteration
setup['iter'] = 1500                # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-), cosine decay
setup['eval'] = 50                  # evaluation interval of the test RMSE (iterations)
setup['nTe'] = 64                   # test sequences (-)
setup['acts'] = ['linear', 'sigmoid', 'tanh', 'ReLU', 'leaky ReLU', 'ELU', 'GELU', 'SiLU']   # activations of part 3
setup['lrDead'] = [1e-2, 3e-2, 1e-1]                 # learning rates of part 4 (-)
setup['deepL'] = 20                 # layers of the deep stack of part 2 (-)
setup['deepN'] = 64                 # neurons per layer of the deep stack (-)
setup['iSteady'] = np.linspace(-2.0, 2.0, 81)        # constant currents of part 5 (A)

#######################################################################################################################
# Internal
#######################################################################################################################
HE = ['ReLU', 'leaky ReLU', 'ELU', 'GELU', 'SiLU']  # activations with He initialisation, others Glorot
COLS = {'linear': '#9e9e9e', 'sigmoid': '#7a9cc6', 'tanh': '#1f3b73', 'ReLU': '#b3261e', 'leaky ReLU': '#e08a00',
        'ELU': '#2e7d32', 'GELU': '#6a1b9a', 'SiLU': '#00838f'}


#######################################################################################################################
# Activation functions
#######################################################################################################################
def actFun(name, z):
    """
    This function evaluates an activation function and its derivative.
    Inputs:     1) name:    activation (see setup['acts'])
                2) z:       pre-activation (array)
    Outputs:    1) a:       activation f(z)
                2) da:      derivative f'(z)
    """
    if name == 'linear':
        return z, np.ones_like(z)
    if name == 'sigmoid':
        s = 1.0 / (1.0 + np.exp(-z))
        return s, s * (1.0 - s)
    if name == 'tanh':
        t = np.tanh(z)
        return t, 1.0 - t ** 2
    if name == 'ReLU':
        return np.maximum(z, 0.0), (z > 0).astype(float)
    if name == 'leaky ReLU':
        return np.where(z > 0, z, 0.01 * z), np.where(z > 0, 1.0, 0.01)
    if name == 'ELU':
        e = np.exp(np.minimum(z, 0.0))                              # min() avoids overflow for large z
        return np.where(z > 0, z, e - 1.0), np.where(z > 0, 1.0, e)
    if name == 'GELU':
        c = np.sqrt(2.0 / np.pi)
        t = np.tanh(c * (z + 0.044715 * z ** 3))                    # tanh approximation of z Φ(z) [8]
        return 0.5 * z * (1.0 + t), 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * c * (1.0 + 3 * 0.044715 * z ** 2)
    if name == 'SiLU':
        s = 1.0 / (1.0 + np.exp(-z))
        return z * s, s + z * s * (1.0 - s)
    raise ValueError('unknown activation %s' % name)


#######################################################################################################################
# MLP with a selectable activation
#######################################################################################################################
def initNet(sizes, act, rng):
    """
    This function initialises an MLP: He-normal weights [3] for the ReLU family, Glorot-uniform [2] otherwise; zero
    biases.
    Inputs:     1) sizes:   layer sizes [D, H_1, ..., H_L, 1] (-)
                2) act:     activation (selects the initialisation)
                3) rng:     numpy random generator
    Outputs:    1) par:     dict with W1, b1, ..., W(L+1), b(L+1)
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

    return par


def netForward(X, par, act):
    """
    This function computes the forward pass (activation act in the hidden layers, linear output).
    Inputs:     1) X:       input (N x D)
                2) par:     weights (initNet)
                3) act:     activation
    Outputs:    1) y:       prediction (N x 1)
                2) cache:   activations a_0 ... a_L and derivatives f'(z_1) ... f'(z_L)
    """
    nL = len(par) // 2
    acts, ders = [X], []
    a = X
    for l in range(1, nL):
        a, da = actFun(act, a @ par['W%d' % l].T + par['b%d' % l])
        acts.append(a)
        ders.append(da)
    y = a @ par['W%d' % nL].T + par['b%d' % nL]

    return y, (acts, ders)


def netBackward(dY, cache, par):
    """
    This function computes the gradients by backpropagation, δ_{l−1} = (W_l^T δ_l) ⊙ f'(z_{l−1}).
    Inputs:     1) dY:      ∂L/∂ŷ (N x 1)
                2) cache:   output of netForward
                3) par:     weights
    Outputs:    1) grad:    dict, same keys and shapes as par
    """
    acts, ders = cache
    nL = len(par) // 2
    grad = {}
    delta = dY
    for l in range(nL, 0, -1):
        grad['W%d' % l] = delta.T @ acts[l - 1]
        grad['b%d' % l] = delta.sum(axis=0)
        if l > 1:
            delta = (delta @ par['W%d' % l]) * ders[l - 2]

    return grad


#######################################################################################################################
# Data
#######################################################################################################################
def genJoule(B, T, setup, rng, iMax=None):
    """
    This function generates random piecewise-constant currents i (A) and the temperature rise θ (K) of the RC element
    heated by P = R i², integrated exactly with zero-order hold: θ_{n+1} = a θ_n + (1 − a) R_th R i_n², a = exp(−1/τ).
    Inputs:     1) B, T:    number and length of the sequences (-)
                2) setup:   settings (tau, Rth, Rel, iMax)
                3) rng:     numpy random generator
                4) iMax:    largest current (A), default setup['iMax']
    Outputs:    1) I:       current (T x B x 1, A)
                2) theta:   temperature rise (T x B x 1, K)
    """
    iMax = setup['iMax'] if iMax is None else iMax
    a = np.exp(-1.0 / setup['tau'])
    I = np.zeros((T, B, 1))
    for b in range(B):
        t = 0
        while t < T:
            n = rng.integers(5, 30)                                 # step length (samples)
            I[t:t + n, b, 0] = rng.uniform(-iMax, iMax)
            t += n
    theta = np.zeros((T, B, 1))
    for t in range(1, T):
        theta[t] = a * theta[t - 1] + (1 - a) * setup['Rth'] * setup['Rel'] * I[t - 1] ** 2

    return I, theta


#######################################################################################################################
# Training
#######################################################################################################################
def trainAct(act, lr, Xte, Yte, setup, seed):
    """
    This function trains the MLP with one activation (Adam, gradient clipping, cosine decay as dnnBasics.py). All
    activations of one seed see the same initial random stream and the same training data.
    Inputs:     1) act:         activation
                2) lr:          learning rate (-)
                3) Xte, Yte:    test windows and labels
                4) setup:       settings
                5) seed:        seed of the initialisation and the data
    Outputs:    1) par:         trained weights
                2) hist:        dict it, test (lists), time per iteration (s)
    """
    rngI, rngD = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    par = initNet([setup['W']] + setup['hidden'] + [1], act, rngI)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = {'it': [], 'test': []}
    t0 = time.time()
    for n in range(setup['iter'] + 1):
        if n % setup['eval'] == 0:
            hist['it'].append(n)
            hist['test'].append(np.sqrt(mseLoss(netForward(Xte, par, act)[0], Yte)[0]))
        if n == setup['iter']:
            break
        I, theta = genJoule(setup['B'], setup['T'], setup, rngD)
        X, Y = makeWindows(I, setup['W']), theta.reshape(-1, 1)
        Yp, cache = netForward(X, par, act)
        _, dY = mseLoss(Yp, Y)
        grad = netBackward(dY, cache, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:                                                # gradient clipping (norm 1)
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, lr * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
    hist['time'] = (time.time() - t0) / setup['iter']

    return par, hist


def deadFrac(par, X, act):
    """
    This function computes the fraction of hidden neurons whose activation is zero for every input window.
    Inputs:     1) par:     weights
                2) X:       input windows
                3) act:     activation
    Outputs:    1) frac:    dead neurons / hidden neurons (-)
    """
    acts = netForward(X, par, act)[1][0][1:]

    return float(np.mean(np.concatenate([np.all(a == 0.0, axis=0) for a in acts])))


def deepStack(act, init, setup, rng):
    """
    This function sends a unit-variance input through a deep stack of fully connected layers at initialisation
    (no biases) and backpropagates a unit-variance output gradient.
    Inputs:     1) act:     activation
                2) init:    'Glorot' or 'He'
                3) setup:   settings (deepL, deepN)
                4) rng:     numpy random generator
    Outputs:    1) sd:      standard deviation of the activations of the layers 0 ... L
                2) gW:      norm of the weight gradient of the layers 1 ... L
    """
    L, N = setup['deepL'], setup['deepN']
    Ws = [rng.normal(0.0, np.sqrt(2.0 / N), (N, N)) if init == 'He' else
          rng.uniform(-np.sqrt(3.0 / N), np.sqrt(3.0 / N), (N, N)) for _ in range(L)]
    a = rng.normal(size=(1000, N))
    acts, ders, sd = [a], [], [a.std()]
    for W in Ws:
        a, da = actFun(act, a @ W.T)
        acts.append(a)
        ders.append(da)
        sd.append(a.std())
    delta = rng.normal(size=a.shape) * ders[-1]
    gW = [0.0] * L
    for l in range(L - 1, -1, -1):
        gW[l] = np.linalg.norm(delta.T @ acts[l]) / acts[l].shape[0]
        if l > 0:
            delta = (delta @ Ws[l]) * ders[l - 1]

    return np.array(sd), np.array(gW)


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    rng = np.random.default_rng(setup['seed'])
    W = setup['W']
    Ite, thTe = genJoule(setup['nTe'], 2 * setup['T'], setup, rng)
    Xte, Yte = makeWindows(Ite, W), thTe.reshape(-1, 1)
    print('Task: RC element heated by P = R i², i uniform in ±%.1f A; MLP %s, %d test windows'
          % (setup['iMax'], [W] + setup['hidden'] + [1], Xte.shape[0]))

    # ==============================================================================
    # 1) Functions and derivatives
    # ==============================================================================
    print('=' * 100)
    print('1) Activation functions: range, slope at z = 0, largest slope, derivative check (central differences)')
    print('=' * 100)
    z = np.linspace(-4.0, 4.0, 801)
    h = 1e-5
    print('%-12s %-14s %8s %8s %12s' % ('activation', 'range', "f'(0)", "max f'", 'check error'))
    rngs = {'linear': '(−∞, ∞)', 'sigmoid': '(0, 1)', 'tanh': '(−1, 1)', 'ReLU': '[0, ∞)', 'leaky ReLU': '(−∞, ∞)',
            'ELU': '(−1, ∞)', 'GELU': '[−0.17, ∞)', 'SiLU': '[−0.28, ∞)'}
    zc = z[np.abs(z) > 1e-3]                                        # the kink of the ReLU family is excluded
    for act in setup['acts']:
        fd = (actFun(act, zc + h)[0] - actFun(act, zc - h)[0]) / (2 * h)
        err = np.max(np.abs(fd - actFun(act, zc)[1]))
        print('%-12s %-14s %8.3f %8.3f %12.1e' % (act, rngs[act], actFun(act, np.array([1e-9]))[1][0],
                                                   actFun(act, z)[1].max(), err))
    print('Sigmoid: f\'(0) = 1/4 and f(0) = 1/2 (not zero-centred); tanh = 2σ(2z) − 1 is its centred, 4x steeper')
    print('form.')

    # ==============================================================================
    # 2) Signal propagation at initialisation
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Deep stack at initialisation: %d layers x %d neurons, unit-variance input and output gradient'
          % (setup['deepL'], setup['deepN']))
    print('=' * 100)
    deep = {}
    for act, init in [('linear', 'Glorot'), ('sigmoid', 'Glorot'), ('tanh', 'Glorot'), ('ReLU', 'Glorot'),
                      ('ReLU', 'He'), ('GELU', 'He'), ('SiLU', 'He')]:
        deep[act + ', ' + init] = deepStack(act, init, setup, np.random.default_rng(5))
        sd, gW = deep[act + ', ' + init]
        print('%-16s std of a_l: layer 5 %.2e, layer %d %.2e;  ‖∂L/∂W_1‖ = %.1e, ‖∂L/∂W_%d‖ = %.1e'
              % (act + ', ' + init, sd[5], setup['deepL'], sd[-1], gW[0], setup['deepL'], gW[-1]))
    print('Glorot keeps tanh in its linear range; for ReLU it loses a factor 1/sqrt(2) per layer, He restores it.')

    # ==============================================================================
    # 3) Training of the eight activations
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Training: Adam η = %.0e, %d iterations, batch %d sequences, %d seeds (Glorot: linear, sigmoid, tanh;'
          ' He: rest)' % (setup['lr'], setup['iter'], setup['B'], len(setup['seeds'])))
    print('=' * 100)
    runs = {}
    for act in setup['acts']:
        runs[act] = [trainAct(act, setup['lr'], Xte, Yte, setup, s) for s in setup['seeds']]
        te = np.array([h['test'][-1] for _, h in runs[act]])
        print('%-12s test RMSE %.4f ± %.4f K   (%.1f ms per iteration)'
              % (act, te.mean(), te.std(), 1e3 * np.mean([h['time'] for _, h in runs[act]])))
    print('The linear network can only predict a constant, the mean rise of the training data (below')
    print('R_th R E[i²] = %.3f K, because every sequence starts at θ = 0).'
          % (setup['Rth'] * setup['Rel'] * setup['iMax'] ** 2 / 3))

    # ==============================================================================
    # 4) Dead ReLUs
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Dead neurons (zero for all %d test windows) after training, ReLU vs. leaky ReLU' % Xte.shape[0])
    print('=' * 100)
    dead = {'ReLU': [], 'leaky ReLU': []}
    deadTe = {'ReLU': [], 'leaky ReLU': []}
    for lr in setup['lrDead']:
        for act in dead:
            rr = runs[act] if lr == setup['lr'] else [trainAct(act, lr, Xte, Yte, setup, s) for s in setup['seeds']]
            dead[act].append(np.mean([deadFrac(p, Xte, act) for p, _ in rr]))
            deadTe[act].append(np.mean([h['test'][-1] for _, h in rr]))
        print('η = %.0e:  ReLU dead %4.1f %%, test %.4f K;   leaky ReLU dead %4.1f %%, test %.4f K'
              % (lr, 100 * dead['ReLU'][-1], deadTe['ReLU'][-1], 100 * dead['leaky ReLU'][-1],
                 deadTe['leaky ReLU'][-1]))

    # ==============================================================================
    # 5) Extrapolation
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Extrapolation: constant current i for W = %d steps, exact steady rise θ = R_th R i² (seed %d)'
          % (W, setup['seeds'][0]))
    print('=' * 100)
    Xs = np.repeat(setup['iSteady'][:, None], W, axis=1)
    a40 = 1.0 - np.exp(-W / setup['tau'])                           # part of the rise the window can explain
    thS = setup['Rth'] * setup['Rel'] * setup['iSteady'] ** 2
    ext = {act: netForward(Xs, runs[act][0][0], act)[0].ravel() for act in setup['acts']}
    iQ = [0.5, 1.0, 1.5, 2.0]
    print('%-12s' % 'i (A)' + ''.join('%9.1f' % q for q in iQ))
    print('%-12s' % 'exact θ (K)' + ''.join('%9.3f' % q ** 2 for q in iQ))
    for act in setup['acts']:
        print('%-12s' % act + ''.join('%9.3f' % np.interp(q, setup['iSteady'], ext[act]) for q in iQ))
    print('Inside the training range (|i| ≤ %.0f A) all non-linear networks agree; outside, the network continues'
          % setup['iMax'])
    print('with the shape of its activation: bounded (sigmoid, tanh) or linear in i (ReLU family). Note: the window')
    print('holds %.0f %% of the step response, so even a perfect window model is biased at steady state.'
          % (100 * a40))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, current i = sqrt(P), models of seed %d'
          % (ms.T, setup['seeds'][0]))
    print('=' * 100)
    Im = np.sqrt(np.append(ms.profile(), 0.0))[:, None, None]
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    preds = {'MLP, ' + act: netForward(makeWindows(Im, W), runs[act][0][0], act)[0].ravel() / setup['Rth']
             for act in setup['acts']}
    ms.report(y0, preds)
    ms.save('activationFunctions', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('activationFunctions', ms.profile(), y0,
              {'MLP, ' + k: preds['MLP, ' + k] for k in ['sigmoid', 'tanh', 'ReLU', 'GELU', 'SiLU']})

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for act in setup['acts']:
        f, df = actFun(act, z)
        ax[0, 0].plot(z, f, color=COLS[act], label=act)
        ax[0, 1].plot(z, df, color=COLS[act], label=act)
    ax[0, 0].set_ylim(-1.5, 3)
    ax[0, 0].set_xlabel('pre-activation z (-)')
    ax[0, 0].set_ylabel('f(z) (-)')
    ax[0, 0].set_title('(a) Activation functions')
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].set_xlabel('pre-activation z (-)')
    ax[0, 1].set_ylabel("f'(z) (-)")
    ax[0, 1].set_title('(b) Derivatives: the factor of every backpropagation step')
    ax[0, 1].legend(fontsize=8)
    for k, (sd, _) in deep.items():
        act, init = k.split(', ')
        ax[0, 2].semilogy(np.arange(len(sd)), sd, 'o-' if init == 'He' else 's--', ms=3,
                          color=COLS[act], label=k)
    ax[0, 2].set_xlabel('layer l (-)')
    ax[0, 2].set_ylabel('standard deviation of a_l (-)')
    ax[0, 2].set_title('(c) Signal at initialisation, %d x %d stack' % (setup['deepL'], setup['deepN']))
    ax[0, 2].legend(fontsize=7)
    for act in setup['acts']:
        h = runs[act][0][1]
        ax[1, 0].semilogy(h['it'], h['test'], color=COLS[act], label=act)
    ax[1, 0].set_xlabel('iteration (-)')
    ax[1, 0].set_ylabel('test RMSE (K)')
    ax[1, 0].set_title('(d) Learning curves (seed %d)' % setup['seeds'][0])
    ax[1, 0].legend(fontsize=8)
    te = [np.mean([h['test'][-1] for _, h in runs[a]]) for a in setup['acts']]
    teS = [np.std([h['test'][-1] for _, h in runs[a]]) for a in setup['acts']]
    xb = np.arange(len(setup['acts']))
    ax[1, 1].bar(xb, te, yerr=teS, color=[COLS[a] for a in setup['acts']])
    ax[1, 1].set_yscale('log')
    ax[1, 1].set_xticks(xb)
    ax[1, 1].set_xticklabels([a.replace(' ', '\n') for a in setup['acts']], fontsize=8)
    ax[1, 1].set_ylabel('test RMSE (K)')
    ax[1, 1].set_title('(e) Test error after %d iterations, mean of %d seeds' % (setup['iter'], len(setup['seeds'])))
    ax[1, 2].plot(setup['iSteady'], thS, color='#c9d3dd', lw=4, label='exact R_th R i²')
    ax[1, 2].plot(setup['iSteady'], a40 * thS, ':', color='k', lw=1, label='window limit (1 − exp(−W/τ)) i²')
    for act in ['linear', 'sigmoid', 'tanh', 'ReLU', 'GELU', 'SiLU']:
        ax[1, 2].plot(setup['iSteady'], ext[act], '--', color=COLS[act], lw=1.3, label=act)
    ax[1, 2].axvspan(-setup['iMax'], setup['iMax'], color='#f2f2f2', zorder=0)
    ax[1, 2].set_ylim(-0.5, 4.5)
    ax[1, 2].set_xlabel('constant current i (A); grey: training range')
    ax[1, 2].set_ylabel('steady rise θ (K)')
    ax[1, 2].set_title('(f) Extrapolation beyond the training range')
    ax[1, 2].legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/activationFunctions.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
