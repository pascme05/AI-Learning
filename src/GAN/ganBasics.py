#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Generative adversarial network (GAN): generating temperature profiles of the line cut
# File:         ganBasics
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
Learning script for generative adversarial networks [1] (level D of the learning log): a generator G(z) and a
discriminator D(θ), both MLPs written from scratch in NumPy, play the minimax game on steady-state temperature
profiles of the line cut of the reference plate (copper spreader on a cold plate, 1D view, L = 256 mm, 64 cells),
each heated by one chip of random position, width and loss. The samples of the generator are checked with physics:
the energy balance gives the total loss of a profile, P' = h ∫θ dx, and the heat equation gives the implied loss
density q'' = h θ − k d θ'', which must not be negative. Five parts:

    1) The optimal discriminator on a 1D toy problem: D*(x) = p_data / (p_data + p_g) and the Jensen-Shannon
       divergence
    2) Gradient check of the MLP with leaky ReLU (weights and input, since the generator learns through D)
    3) Training of the GAN on the temperature profiles (non-saturating loss [1], Adam with β1 = 0.5 [2])
    4) Physics check of the samples: chip position, peak temperature, total loss (energy balance), negative
       implied loss density; distances to the data (Wasserstein-1)
    5) Classical reference: a Gaussian model (mean and covariance of the data, i.e. PCA with all components)

Minimax game [1] (D outputs a logit l, σ = sigmoid):

    max_D  E_data[log σ(l(θ))] + E_z[log(1 − σ(l(G(z))))]
    min_G  −E_z[log σ(l(G(z)))]                           (non-saturating generator loss)

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py, dnnBasics.py and fnoBasics.py in the same
            folder
Outputs:    console report, figure ganBasics.png next to this file

References:
[1] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville and Y. Bengio,
    "Generative adversarial nets," Advances in Neural Information Processing Systems, vol. 27, pp. 2672-2680, 2014.
[2] A. Radford, L. Metz and S. Chintala, "Unsupervised representation learning with deep convolutional generative
    adversarial networks," Proc. International Conference on Learning Representations (ICLR), 2016.
[3] M. Arjovsky, S. Chintala and L. Bottou, "Wasserstein generative adversarial networks," Proc. International
    Conference on Machine Learning (ICML), pp. 214-223, 2017.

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
from src.auxilary import adamStep
from src.physics import sample
from src.DNN.dnnBasics import nParam


#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['L'] = 0.256                  # length of the line cut (m)
setup['k'] = 401.0                  # thermal conductivity of copper (W/(m K))
setup['d'] = 1e-3                   # thickness of the spreader (m)
setup['h'] = 5000.0                 # heat transfer coefficient of the cold plate (W/(m²K))
setup['qMax'] = 5000.0              # largest loss density of a chip (W/m²)
setup['N'] = 64                     # cells of the line cut, Δx = 4 mm (-)
setup['nData'] = 4000               # training profiles (-)
setup['nEval'] = 2000               # samples for the evaluation (-)
setup['z'] = 8                      # dimension of the latent vector z (-)
setup['hidden'] = [128, 128]        # hidden layers of G and D (leaky ReLU) (-)
setup['slope'] = 0.2                # slope of the leaky ReLU for negative inputs (-)
setup['B'] = 64                     # batch size (-)
setup['iter'] = 16000               # training iterations (one D and one G step each) (-)
setup['lr'] = 2e-4                  # learning rate of Adam [2] (-)
setup['beta1'] = 0.5                # first-moment decay of Adam [2] (-)
setup['every'] = 2000               # evaluation interval (iterations) (-)


#######################################################################################################################
# Data and physics checks
#######################################################################################################################
def genProfiles(n, rng, setup):
    """
    Steady-state temperature profiles of the line cut with one chip each (width 8-24 mm, loss 20-100 % of qMax).
    Inputs:     1) n:       number of profiles (-)
                2) rng:     numpy random generator
                3) setup:   settings
    Outputs:    1) TH:      temperature rise at the cell centres (n x N, K)
                2) info:    chip centre (m) and total loss per unit depth (W/m) per profile (n x 2)
    """
    chips, info = [], []
    for _ in range(n):
        w = rng.uniform(0.008, 0.024)
        x0 = rng.uniform(0.0, setup['L'] - w)
        q = rng.uniform(0.2, 1.0) * setup['qMax']
        chips.append([(x0, x0 + w, q)])
        info.append((x0 + 0.5 * w, q * w))
    _, TH = sample(chips, setup['N'], setup)

    return TH[:, 0], np.array(info)


def physics(TH, setup):
    """
    This function computes physical features of temperature profiles.
    Inputs:     1) TH:      profiles (n x N, K)
                2) setup:   settings
    Outputs:    1) feat:    dict 'pos' (position of the maximum, mm), 'peak' (K), 'P' (total loss h ∫θ dx, W/m),
                            'neg' (share of negative implied loss density, -)
    """
    N = TH.shape[1]
    dx = setup['L'] / N
    T = np.concatenate([TH[:, :1], TH, TH[:, -1:]], axis=1)         # mirrored ends: insulated
    q = setup['h'] * TH - setup['k'] * setup['d'] * (T[:, 2:] - 2 * TH + T[:, :-2]) / dx ** 2
    neg = np.clip(-q, 0, None).sum(axis=1) / np.abs(q).sum(axis=1)

    return {'pos': (np.argmax(TH, axis=1) + 0.5) * dx * 1e3, 'peak': TH.max(axis=1),
            'P': setup['h'] * TH.sum(axis=1) * dx, 'neg': neg}


def wasserstein1(a, b):
    """
    Wasserstein-1 distance of two 1D samples of equal size (mean distance of the sorted samples).
    Inputs:     1) a, b:    samples (n)
    Outputs:    1) W1:      distance (unit of the samples)
    """
    return np.mean(np.abs(np.sort(a) - np.sort(b)))


#######################################################################################################################
# MLP with leaky ReLU (NumPy)
#######################################################################################################################
def initNet(sizes, rng):
    """
    He-uniform weights for leaky-ReLU layers, zero biases.
    Inputs:     1) sizes:   layer sizes (-)
                2) rng:     numpy random generator
    Outputs:    1) par:     dict W1, b1, ...
    """
    par = {}
    for l in range(1, len(sizes)):
        s = np.sqrt(6.0 / sizes[l - 1])
        par['W%d' % l] = rng.uniform(-s, s, (sizes[l], sizes[l - 1])) * (0.5 if l == len(sizes) - 1 else 1.0)
        par['b%d' % l] = np.zeros(sizes[l])

    return par


def netForward(X, par, slope):
    """
    Forward pass: leaky ReLU hidden layers, linear output.
    Inputs:     1) X:       input (n x D)
                2) par:     weights
                3) slope:   leaky-ReLU slope (-)
    Outputs:    1) Y:       output (n x D_out)
                2) cache:   inputs and pre-activations per layer
    """
    nL = len(par) // 2
    a, cache = X, []
    for l in range(1, nL + 1):
        z = a @ par['W%d' % l].T + par['b%d' % l]
        cache.append((a, z))
        a = np.where(z > 0, z, slope * z) if l < nL else z

    return a, cache


def netBackward(dY, cache, par, slope):
    """
    Backward pass of netForward.
    Inputs:     1) dY:      ∂L/∂Y (n x D_out)
                2) cache:   from netForward
                3) par:     weights
                4) slope:   leaky-ReLU slope (-)
    Outputs:    1) grad:    dict of ∂L/∂(weights)
                2) dX:      ∂L/∂X (n x D), needed to train the generator through D
    """
    nL = len(par) // 2
    grad, dz = {}, dY
    for l in range(nL, 0, -1):
        a, z = cache[l - 1]
        grad['W%d' % l] = dz.T @ a
        grad['b%d' % l] = dz.sum(axis=0)
        da = dz @ par['W%d' % l]
        if l > 1:
            dz = da * np.where(cache[l - 2][1] > 0, 1.0, slope)

    return grad, da


def genForward(Z, G, slope):
    """
    Generator: MLP with a tanh output, so that the samples lie in (-1, 1) like the scaled data [2].
    Inputs:     1) Z:       latent vectors (n x z)
                2) G:       weights
                3) slope:   leaky-ReLU slope (-)
    Outputs:    1) X:       samples (n x N), scaled
                2) cache:   for genBackward
    """
    Y, cache = netForward(Z, G, slope)
    X = np.tanh(Y)

    return X, (cache, X)


def genBackward(dX, cache, G, slope):
    """
    Backward pass of genForward.
    Inputs:     1) dX:      ∂L/∂X (n x N)
                2) cache:   from genForward
                3) G:       weights
                4) slope:   leaky-ReLU slope (-)
    Outputs:    1) grad:    dict of ∂L/∂(weights)
    """
    c, X = cache

    return netBackward(dX * (1.0 - X ** 2), c, G, slope)[0]


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def softplus(z):
    return np.logaddexp(0.0, z)


#######################################################################################################################
# Training
#######################################################################################################################
def trainGan(data, setup, rng, evalFn=None):
    """
    This function trains G and D alternately (one step each) with the non-saturating loss.
    Inputs:     1) data:    training profiles, scaled (n x N)
                2) setup:   settings
                3) rng:     numpy random generator
                4) evalFn:  function(G weights, iteration) called every setup['every'] iterations, or None
    Outputs:    1) G, D:    trained weights
                2) hist:    dict of losses and mean D outputs per iteration
    """
    N, nz, sl = data.shape[1], setup['z'], setup['slope']
    G = initNet([nz] + setup['hidden'] + [N], rng)
    D = initNet([N] + setup['hidden'] + [1], rng)
    sG = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in G.items()}, 'v': {k: np.zeros_like(v) for k, v in G.items()}}
    sD = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in D.items()}, 'v': {k: np.zeros_like(v) for k, v in D.items()}}
    hist = {'LD': [], 'LG': [], 'Dr': [], 'Df': []}
    B = setup['B']
    
    for n in range(setup['iter']):
        # discriminator step: L_D = softplus(−l_real) + softplus(l_fake)
        xr = data[rng.integers(0, data.shape[0], B)]
        xf, _ = genForward(rng.standard_normal((B, nz)), G, sl)
        lr_, cr = netForward(xr, D, sl)
        lf, cf = netForward(xf, D, sl)
        gr, _ = netBackward(-sigmoid(-lr_) / B, cr, D, sl)
        gf, _ = netBackward(sigmoid(lf) / B, cf, D, sl)
        adamStep(D, {k: gr[k] + gf[k] for k in D}, sD, setup['lr'], beta1=setup['beta1'])
        LD = np.mean(softplus(-lr_) + softplus(lf))

        # generator step: L_G = softplus(−l(G(z)))
        zz = rng.standard_normal((B, nz))
        xf, cg = genForward(zz, G, sl)
        lf, cf = netForward(xf, D, sl)
        _, dx = netBackward(-sigmoid(-lf) / B, cf, D, sl)
        gG = genBackward(dx, cg, G, sl)
        adamStep(G, gG, sG, setup['lr'], beta1=setup['beta1'])
        hist['LD'].append(LD)
        hist['LG'].append(np.mean(softplus(-lf)))
        hist['Dr'].append(np.mean(sigmoid(lr_)))
        hist['Df'].append(np.mean(sigmoid(lf)))
        if evalFn is not None and (n + 1) % setup['every'] == 0:
            evalFn(G, n + 1)

    return G, D, {k: np.array(v) for k, v in hist.items()}


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    sl = setup['slope']

    # ==============================================================================
    # 1) Optimal discriminator on a 1D toy problem
    # ==============================================================================
    print('=' * 100)
    print('1) Optimal discriminator: p_data = N(1, 0.5²), p_g = N(0, 1), D trained by logistic regression')
    print('=' * 100)
    pdf = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    Dt = initNet([1, 32, 32, 1], rng)
    st = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in Dt.items()}, 'v': {k: np.zeros_like(v) for k, v in Dt.items()}}
    for n in range(3000):
        xr, xf = 1.0 + 0.5 * rng.standard_normal((256, 1)), rng.standard_normal((256, 1))
        lr_, cr = netForward(xr, Dt, sl)
        lf, cf = netForward(xf, Dt, sl)
        gr, _ = netBackward(-sigmoid(-lr_) / 256, cr, Dt, sl)
        gf, _ = netBackward(sigmoid(lf) / 256, cf, Dt, sl)
        adamStep(Dt, {k: gr[k] + gf[k] for k in Dt}, st, 3e-3)
    for x in [-1.0, 0.0, 0.5, 1.0, 2.0]:
        pd, pg = pdf(x, 1.0, 0.5), pdf(x, 0.0, 1.0)
        print('x = %+.1f: D(x) trained %.3f, optimal p_d/(p_d + p_g) = %.3f' % (x, sigmoid(netForward(np.array([[x]]),
                                                                                                   Dt, sl)[0])[0, 0],
                                                                             pd / (pd + pg)))
    xs = np.linspace(-6, 6, 20001)
    pd, pg = pdf(xs, 1.0, 0.5), pdf(xs, 0.0, 1.0)
    pm = 0.5 * (pd + pg)
    js = 0.5 * np.trapezoid(pd * np.log(pd / pm), xs) + 0.5 * np.trapezoid(pg * np.log(pg / pm), xs)
    xr, xf = 1.0 + 0.5 * rng.standard_normal((200000, 1)), rng.standard_normal((200000, 1))
    V = np.mean(np.log(sigmoid(netForward(xr, Dt, sl)[0]))) + np.mean(np.log(1 - sigmoid(netForward(xf, Dt, sl)[0])))
    print('Value of the game with the trained D: V = %.4f;  −log 4 + 2 JS(p_d, p_g) = %.4f (JS = %.4f nat)'
          % (V, -np.log(4) + 2 * js, js))

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check of the leaky-ReLU MLP (sizes [5, 7, 7, 1]) vs. central finite differences')
    print('=' * 100)
    parC = initNet([5, 7, 7, 1], rng)
    for kk in parC:
        parC[kk] = parC[kk] + 0.1 * rng.standard_normal(parC[kk].shape)
    Xc = rng.standard_normal((6, 5))
    lossF = lambda p, X: np.mean(softplus(netForward(X, p, sl)[0]))
    l0, c0 = netForward(Xc, parC, sl)
    grad, dX = netBackward(sigmoid(l0) / l0.size, c0, parC, sl)
    worst = 0.0
    for kk in list(parC) + ['input']:
        if kk == 'input':
            idx = (2, 3)
            Xp, Xm = Xc.copy(), Xc.copy()
            Xp[idx] += 1e-6
            Xm[idx] -= 1e-6
            num, an = (lossF(parC, Xp) - lossF(parC, Xm)) / 2e-6, dX[idx]
        else:
            idx = tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(grad[kk])), grad[kk].shape))
            old = parC[kk][idx]
            parC[kk][idx] = old + 1e-6
            lp = lossF(parC, Xc)
            parC[kk][idx] = old - 1e-6
            lm = lossF(parC, Xc)
            parC[kk][idx] = old
            num, an = (lp - lm) / 2e-6, grad[kk][idx]
        rel = abs(num - an) / max(abs(num) + abs(an), 1e-12)
        worst = max(worst, rel)
        print('%-5s entry %-8s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (kk, str(idx), an, num, rel))
    print('Largest relative error: %.1e' % worst)

    # ==============================================================================
    # 3) Training on temperature profiles
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) GAN on %d steady-state profiles (one chip each), N = %d, z = %d, %d iterations'
          % (setup['nData'], setup['N'], setup['z'], setup['iter']))
    print('=' * 100)
    TH, info = genProfiles(setup['nData'], rng, setup)
    thRef = TH.max()
    scale = lambda T: 2.0 * T / thRef - 1.0                         # data in [-1, 1], ambient = -1
    unscale = lambda X: 0.5 * thRef * (X + 1.0)
    TE, _ = genProfiles(setup['nEval'], rng, setup)
    fTe = physics(TE, setup)
    print('Data: peak θ %.3f ... %.3f K, total loss %.1f ... %.1f W/m (per unit depth); energy balance h∫θ dx vs. '
          'chip loss: max. deviation %.1e W/m' % (TH.max(axis=1).min(), TH.max(axis=1).max(), info[:, 1].min(),
                                                  info[:, 1].max(),
                                                  np.abs(physics(TH, setup)['P'] - info[:, 1]).max()))
    evals = []
    keys = ['pos', 'peak', 'P']

    def evalFn(G, n):
        X, _ = genForward(rng.standard_normal((setup['nEval'], setup['z'])), G, sl)
        f = physics(unscale(X), setup)
        evals.append([n] + [wasserstein1(f[k], fTe[k]) for k in keys] + [np.mean(f['neg'])])
        print('iteration %5d: W1 position %5.1f mm, peak %.4f K, total loss %.2f W/m;  negative q\'\' share %.3f'
              % tuple(evals[-1]))

    t0 = time.time()
    G, D, hist = trainGan(scale(TH), setup, rng, evalFn)
    print('Training %.1f s; G and D have %d and %d weights; final mean D(real) %.2f, D(fake) %.2f (equilibrium 0.5)'
          % (time.time() - t0, nParam(G), nParam(D), hist['Dr'][-200:].mean(), hist['Df'][-200:].mean()))

    # ==============================================================================
    # 4) Physics check of the samples
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Physics check of %d samples vs. %d independent data profiles' % (setup['nEval'], setup['nEval']))
    print('=' * 100)
    Xg = unscale(genForward(rng.standard_normal((setup['nEval'], setup['z'])), G, sl)[0])
    fG = physics(Xg, setup)
    # ==============================================================================
    # 5) Gaussian model (classical reference)
    # ==============================================================================
    mu, cov = TH.mean(axis=0), np.cov(TH.T)
    Xn = rng.multivariate_normal(mu, cov, setup['nEval'])
    fN = physics(Xn, setup)
    fR = physics(TH[:setup['nEval']], setup)
    print('%-28s %-14s %-14s %-16s %-14s %s' % ('', 'W1 pos. (mm)', 'W1 peak (K)', 'W1 loss (W/m)', 'neg. q\'\'',
                                                 'min θ (K)'))
    for name, f, X in [('data (training set)', fR, TH[:setup['nEval']]), ('GAN', fG, Xg),
                       ('Gaussian (mean + covariance)', fN, Xn)]:
        print('%-28s %-14.2f %-14.4f %-16.2f %-14.3f %.3f' % (name, wasserstein1(f['pos'], fTe['pos']),
                                                             wasserstein1(f['peak'], fTe['peak']),
                                                             wasserstein1(f['P'], fTe['P']), np.mean(f['neg']),
                                                             X.min()))
    print('Gaussian model: %d parameters (mean + covariance); exact up to the second moments, but its samples are '
          'sums of modes, not chips.' % (setup['N'] + setup['N'] * (setup['N'] + 1) // 2))

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    x = (np.arange(setup['N']) + 0.5) * setup['L'] / setup['N'] * 1e3
    for i in range(4):
        ax[0].plot(x, TH[i], color='#7a9cc6', lw=1.5, label='data' if i == 0 else None)
        ax[1].plot(x, Xg[i], color='#1f3b73', lw=1.5, label='GAN' if i == 0 else None)
        ax[1].plot(x, Xn[i], ':', color='#b3261e', lw=1.2, label='Gaussian model' if i == 0 else None)
    ax[0].set_title('Training profiles (one chip each)')
    ax[1].set_title('Samples')
    for a in ax[:2]:
        a.set_xlabel('x (mm)')
        a.set_ylabel('θ (K)')
        a.legend(fontsize=8)
    ev = np.array(evals)
    ax[2].plot(np.convolve(hist['Dr'], np.ones(100) / 100, 'valid'), color='#7a9cc6', label='mean D(real)')
    ax[2].plot(np.convolve(hist['Df'], np.ones(100) / 100, 'valid'), color='#1f3b73', label='mean D(fake)')
    ax[2].axhline(0.5, color='k', lw=0.5, ls=':')
    ax2 = ax[2].twinx()
    ax2.plot(ev[:, 0], ev[:, 3], 'o-', color='#b3261e', ms=3, label='W1 total loss')
    ax2.set_ylabel('W1 of the total loss (W/m)')
    ax[2].set_xlabel('iteration (-)')
    ax[2].set_ylabel('discriminator output (-)')
    ax[2].set_title('Training')
    ax[2].legend(fontsize=8, loc='upper right')
    ax2.legend(fontsize=8, loc='center right')
    bins = np.linspace(0, max(fTe['P'].max(), fG['P'].max()) * 1.05, 30)
    ax[3].hist(fTe['P'], bins=bins, color='#c9d3dd', label='data (test)')
    ax[3].hist(fG['P'], bins=bins, histtype='step', color='#1f3b73', lw=2, label='GAN')
    ax[3].hist(fN['P'], bins=bins, histtype='step', color='#b3261e', lw=1.2, ls=':', label='Gaussian model')
    ax[3].set_xlabel("total loss h∫θ dx (W/m)")
    ax[3].set_ylabel('count (-)')
    ax[3].set_title('Energy balance of the samples')
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/ganBasics.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
