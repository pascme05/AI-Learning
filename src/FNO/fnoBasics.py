#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Fourier neural operator (FNO): loss profile -> temperature, independent of the grid
# File:         fnoBasics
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
Learning script for neural operators [1, 2] (level D of the learning log): a Fourier neural operator written from
scratch in NumPy learns the map from the loss profile q''(x) of the line cut of the reference plate (copper spreader
on a cold plate, 1D view, L = 256 mm) to its steady-state temperature θ(x). Because the ends are insulated, the
Fourier basis is the cosine basis (the FFT of the evenly mirrored profile); the transforms are written as matrices
for each grid, so the same weights can be evaluated on any grid. Five parts:

    1) The exact operator is diagonal in the cosine modes: transfer function 1/(h + k d (mπ/L)²) and its
       least-squares estimate from data (one spectral layer, no network)
    2) Gradient check of the FNO (backpropagation vs. central finite differences)
    3) Training of the FNO and of the CNN of cnnSpace1D.py on the 4 mm grid (N = 64)
    4) Zero-shot transfer to other grids: 8, 2 and 1 mm (N = 32, 128, 256), same weights
    5) Truncation: error of the exact solution projected on the first M modes
    6) Time stepping: FNO and CNN trained on the one-step map (θ_n, s_n) -> θ_n+1 of cnnSpace1D.py, rollout

FNO [1] (width w, M modes, cosine transform C_N and its inverse C_N^+ on a grid of N cells):

    v_0 = P [q; x]                                        (lifting, 2 -> w channels per cell)
    v_l+1 = relu( C_N^+ ( R_l ⊙ C_N v_l ) + W_l v_l + b_l ),  l = 0, 1   (R_l: w x w x M weights per mode)
    θ̂ = θ_ref (Q v_2 + q_0)                               (projection, w -> 1)

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py, dnnBasics.py and cnnSpace1D.py in the
            same folder
Outputs:    console report, figure fnoBasics.png next to this file

References:
[1] Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart and A. Anandkumar, "Fourier neural
    operator for parametric partial differential equations," Proc. International Conference on Learning
    Representations (ICLR), 2021.
[2] N. Kovachki, Z. Li, B. Liu, K. Azizzadenesheli, K. Bhattacharya, A. Stuart and A. Anandkumar, "Neural operator:
    Learning maps between function spaces with applications to PDEs," Journal of Machine Learning Research, vol. 24,
    no. 89, pp. 1-97, 2023.
[3] L. Lu, P. Jin, G. Pang, Z. Zhang and G. E. Karniadakis, "Learning nonlinear operators via DeepONet based on the
    universal approximation theorem of operators," Nature Machine Intelligence, vol. 3, no. 3, pp. 218-229, 2021.

V1.0: 09.12.2026, Pascal Schirmer
- Initial version

V1.1: 09.12.2026, Pascal Schirmer
- Part 6 (time stepping) and mission profile test (mission.py), unified result figure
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
from src.physics import genField, cosBasis, genChips, sample
from src.DNN.dnnBasics import nParam
import src.Profile.mission as ms
from src.CNN.cnnSpace1D import initCnn, cnnForward, cnnBackward, makePairs


#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['L'] = 0.256                  # length of the line cut (m)
setup['k'] = 401.0                  # thermal conductivity of copper (W/(m K))
setup['d'] = 1e-3                   # thickness of the spreader (m)
setup['h'] = 5000.0                 # heat transfer coefficient of the cold plate (W/(m²K))
setup['qMax'] = 5000.0              # largest loss density of a chip, sMax of the reference plate (W/m²)
setup['N'] = 64                     # training grid, Δx = 4 mm (-)
setup['Ntest'] = [32, 64, 128, 256] # test grids, Δx = 8, 4, 2, 1 mm (-)
setup['nTr'] = 1000                 # training profiles (-)
setup['nTe'] = 200                  # test profiles (-)
setup['width'] = 16                 # channels w of the FNO (-)
setup['modes'] = 16                 # cosine modes M kept per Fourier layer (-)
setup['C'] = 16                     # hidden channels of the CNN baseline (-)
setup['K'] = 7                      # kernel size of the CNN baseline (cells) (-)
setup['B'] = 32                     # batch size (-)
setup['iter'] = 3000                # training iterations (-)
setup['lr'] = 3e-3                  # learning rate of Adam (-)
setup['Fo'] = 0.25                  # transient part: Fourier number per step of the reference plate (-)
setup['beta'] = 0.05                # transient part: cooling per step, τ_c = 20 steps (-)
setup['sMax'] = 0.05                # transient part: max. heating per step of one hot spot (K)
setup['nTraj'] = 64                 # transient part: training trajectories as cnnSpace1D.py (-)
setup['Tstep'] = 200                # transient part: steps per training trajectory (-)
setup['thRef'] = 5.0                # transient part: input scale of θ as cnnSpace1D.py (K)
setup['dRef'] = 0.1                 # transient part: output scale of Δθ per step (K)


#######################################################################################################################
# FNO (NumPy)
#######################################################################################################################
def initFno(w, M, rng, nLay=2, cin=1):
    """
    This function initialises the FNO: lifting P, nLay Fourier layers (R, W, b), projection Q.
    Inputs:     1) w, M:    channels and modes (-)
                2) rng:     numpy random generator
                3) nLay:    number of Fourier layers (-)
                4) cin:     input channels without the coordinate (-)
    Outputs:    1) par:     dict of weights
    """
    par = {'P': rng.uniform(-1, 1, (w, cin + 1)), 'p0': np.zeros(w)}
    for l in range(nLay):
        par['R%d' % l] = rng.uniform(0, 1.0 / w, (w, w, M))
        s = np.sqrt(6.0 / (2 * w))
        par['W%d' % l] = rng.uniform(-s, s, (w, w))
        par['b%d' % l] = np.zeros(w)
    par['Q'] = rng.uniform(-np.sqrt(6.0 / (w + 1)), np.sqrt(6.0 / (w + 1)), (1, w))
    par['q0'] = np.zeros(1)

    return par


def fnoForward(X, par):
    """
    Forward pass of the FNO on any grid (the grid size is taken from X).
    Inputs:     1) X:       input channels, e.g. scaled loss density (B x C_in x N)
                2) par:     weights (initFno)
    Outputs:    1) Y:       scaled temperature (B x 1 x N)
                2) store:   caches for the backward pass
    """
    Bn, _, N = X.shape
    nLay = sum(1 for k in par if k.startswith('R'))
    M = par['R0'].shape[2]
    C, Ci = cosBasis(N, M)
    Xin = np.concatenate([X, np.broadcast_to((np.arange(N) + 0.5) / N, (Bn, 1, N))], axis=1)
    V = np.einsum('wc,bcn->bwn', par['P'], Xin) + par['p0'][None, :, None]
    store = [Xin]
    for l in range(nLay):
        Vh = V @ C.T                                                # (B x w x M) cosine coefficients
        Uh = np.einsum('oim,bim->bom', par['R%d' % l], Vh)          # mode-wise channel mixing
        Z = Uh @ Ci.T + np.einsum('oi,bin->bon', par['W%d' % l], V) + par['b%d' % l][None, :, None]
        store.append((V, Vh, Z))
        V = np.maximum(Z, 0.0)
    Y = np.einsum('ow,bwn->bon', par['Q'], V) + par['q0'][None, :, None]
    store.append(V)

    return Y, (store, C, Ci)


def fnoBackward(dY, cache, par):
    """
    Backward pass of the FNO.
    Inputs:     1) dY:      ∂L/∂Y (B x 1 x N)
                2) cache:   from fnoForward
                3) par:     weights
    Outputs:    1) grad:    dict of ∂L/∂(weights)
    """
    store, C, Ci = cache
    nLay = len(store) - 2
    V = store[-1]
    grad = {'Q': np.einsum('bon,bwn->ow', dY, V), 'q0': dY.sum(axis=(0, 2))}
    dV = np.einsum('ow,bon->bwn', par['Q'], dY)
    for l in range(nLay - 1, -1, -1):
        Vin, Vh, Z = store[l + 1]
        dZ = dV * (Z > 0)
        dUh = dZ @ Ci                                               # (B x w x M)
        grad['R%d' % l] = np.einsum('bom,bim->oim', dUh, Vh)
        grad['W%d' % l] = np.einsum('bon,bin->oi', dZ, Vin)
        grad['b%d' % l] = dZ.sum(axis=(0, 2))
        dVh = np.einsum('oim,bom->bim', par['R%d' % l], dUh)
        dV = dVh @ C + np.einsum('oi,bon->bin', par['W%d' % l], dZ)
    grad['P'] = np.einsum('bwn,bcn->wc', dV, store[0])
    grad['p0'] = dV.sum(axis=(0, 2))

    return grad


#######################################################################################################################
# Training
#######################################################################################################################
def train(model, X, Y, setup, rng):
    """
    This function trains the FNO ('fno') or the CNN ('cnn') with Adam, MSE and cosine decay.
    Inputs:     1) model:   'fno' or 'cnn'
                2) X, Y:    scaled losses and temperatures (n x 1 x N)
                3) setup:   settings
                4) rng:     numpy random generator
    Outputs:    1) par:     trained weights
                2) hist:    training RMSE per iteration (scaled)
    """
    if model == 'fno':
        par = initFno(setup['width'], setup['modes'], rng, cin=X.shape[1])
    else:
        par = initCnn(X.shape[1], setup['C'], setup['K'], rng)
    fwd = fnoForward if model == 'fno' else cnnForward
    bwd = fnoBackward if model == 'fno' else cnnBackward
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = []
    for n in range(setup['iter']):
        idx = rng.integers(0, X.shape[0], setup['B'])
        Yp, cache = fwd(X[idx], par)
        e = Yp - Y[idx]
        grad = bwd(2.0 * e / e.size, cache, par)
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        hist.append(np.sqrt(np.mean(e ** 2)))

    return par, np.array(hist)


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    L, k, d, h = setup['L'], setup['k'], setup['d'], setup['h']
    thRef = setup['qMax'] / h                                       # rise of an infinitely wide chip (K)
    chTr, chTe = genChips(setup['nTr'], rng, setup), genChips(setup['nTe'], rng, setup)
    Xtr, Ytr = sample(chTr, setup['N'], setup)
    Ytr = Ytr / thRef
    test = {N: sample(chTe, N, setup) for N in setup['Ntest']}

    # ==============================================================================
    # 1) The exact operator in cosine modes
    # ==============================================================================
    print('=' * 100)
    print('1) The exact operator is diagonal in the cosine modes: θ_m = G_m q_m,  G_m = 1/(h + k d (mπ/L)²)')
    print('=' * 100)
    lam = np.sqrt(k * d / h)
    print('Spreading length λ = sqrt(k d / h) = %.1f mm; G_0 = 1/h = %.2e K m²/W; G_m halves at m = L/(πλ) = %.1f'
          % (lam * 1e3, 1 / h, L / (np.pi * lam)))
    C, Ci = cosBasis(setup['N'], setup['N'])
    qh, th = Xtr[:, 0] @ C.T * setup['qMax'], Ytr[:, 0] @ C.T * thRef
    Gls = (qh * th).sum(axis=0) / (qh ** 2).sum(axis=0)             # least squares per mode
    mm = np.arange(setup['N'])
    Gex = 1.0 / (h + k * d * (mm * np.pi / L) ** 2)
    for m in [0, 1, 4, 8, 16, 32]:
        print('mode m = %2d (wavelength %5s mm): G exact %.3e, least squares from data %.3e K m²/W'
              % (m, '%.0f' % (2 * L / m * 1e3) if m > 0 else '-', Gex[m], Gls[m]))
    print('One spectral weight per mode already is the exact operator; the FNO learns such weights per channel.')

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check of the FNO (w = 4, M = 5, N = 12) vs. central finite differences')
    print('=' * 100)
    parC = initFno(4, 5, rng)
    for kk in parC:
        parC[kk] = parC[kk] + 0.1 * rng.standard_normal(parC[kk].shape)
    Xc, Yc = rng.uniform(0, 1, (3, 1, 12)), rng.uniform(0, 1, (3, 1, 12))
    lossF = lambda p: np.mean((fnoForward(Xc, p)[0] - Yc) ** 2)
    Yp, cache = fnoForward(Xc, parC)
    grad = fnoBackward(2.0 * (Yp - Yc) / Yc.size, cache, parC)
    worst = 0.0
    for kk in ['P', 'p0', 'R0', 'W0', 'b0', 'R1', 'W1', 'b1', 'Q', 'q0']:
        idx = tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(grad[kk])), grad[kk].shape))
        old = parC[kk][idx]
        parC[kk][idx] = old + 1e-6
        lp = lossF(parC)
        parC[kk][idx] = old - 1e-6
        lm = lossF(parC)
        parC[kk][idx] = old
        num = (lp - lm) / 2e-6
        rel = abs(num - grad[kk][idx]) / max(abs(num) + abs(grad[kk][idx]), 1e-12)
        worst = max(worst, rel)
        print('%-3s entry %-10s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (kk, str(idx), grad[kk][idx],
                                                                                   num, rel))
    print('Largest relative error: %.1e' % worst)

    # ==============================================================================
    # 3) Training on the 4 mm grid
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Training on N = %d cells (Δx = %.0f mm), %d profiles, %d iterations' % (setup['N'], L / setup['N'] * 1e3,
                                                                                  setup['nTr'], setup['iter']))
    print('=' * 100)
    res = {}
    for model in ['fno', 'cnn']:
        t0 = time.time()
        par, hist = train(model, Xtr, Ytr, setup, rng)
        res[model] = {'par': par, 'hist': hist, 'time': time.time() - t0}
        print('%-4s parameters %5d   train %5.1f s   final train RMSE %.4f K'
              % (model.upper(), nParam(par), res[model]['time'], thRef * hist[-50:].mean()))
    print('Receptive field of the CNN: 2 (K - 1) + 1 = %d cells = %.0f mm; of the FNO: the whole line (%.0f mm)'
          % (2 * (setup['K'] - 1) + 1, (2 * (setup['K'] - 1) + 1) * L / setup['N'] * 1e3, L * 1e3))

    # ==============================================================================
    # 4) Zero-shot transfer to other grids
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Test on other grids with the same weights (zero-shot resolution transfer), %d profiles' % setup['nTe'])
    print('=' * 100)
    print('%-6s %-8s %-18s %-18s %s' % ('N', 'Δx (mm)', 'FNO RMSE (K)', 'CNN RMSE (K)', 'max. θ (K)'))
    for N in setup['Ntest']:
        X, Y = test[N]
        for model, fwd in [('fno', fnoForward), ('cnn', cnnForward)]:
            res[model][N] = np.sqrt(np.mean((thRef * fwd(X, res[model]['par'])[0] - Y) ** 2))
        print('%-6d %-8.0f %-18.4f %-18.4f %.3f' % (N, L / N * 1e3, res['fno'][N], res['cnn'][N], Y.max()))

    # ==============================================================================
    # 5) Truncation error of M modes
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Error of the exact solution projected on the first M cosine modes (N = %d)' % setup['N'])
    print('=' * 100)
    X, Y = test[setup['N']]
    for M in [4, 8, 16, 32]:
        C, Ci = cosBasis(setup['N'], M)
        print('M = %2d: RMSE of the projection %.4f K' % (M, np.sqrt(np.mean((Y[:, 0] @ C.T @ Ci.T - Y[:, 0]) ** 2))))
    print('The FNO with M = %d keeps the high modes of the input through its local path W v.' % setup['modes'])

    # ==============================================================================
    # 6) Time stepping: one-step map and rollout
    # ==============================================================================
    print('\n' + '=' * 100)
    print('6) Time stepping: FNO and CNN on the one-step map (θ_n, s_n) -> θ_n+1 of cnnSpace1D.py (N = %d, Fo = %.2f, '
          'β = %.2f)' % (setup['N'], setup['Fo'], setup['beta']))
    print('=' * 100)
    St, THt = genField(setup['nTraj'], setup['Tstep'], setup['N'], setup, rng)
    Xs, Ys = makePairs(St, THt, setup)
    step = {}
    for model, fwd in [('fno', fnoForward), ('cnn', cnnForward)]:
        t0 = time.time()
        par, hist = train(model, Xs, Ys, setup, rng)
        step[model] = {'par': par, 'fwd': fwd}
        print('%-4s parameters %5d   train %5.1f s   one-step RMSE %.2e K'
              % (model.upper(), nParam(par), time.time() - t0, setup['dRef'] * hist[-50:].mean()))

    def rollout(model, S):
        TH = np.zeros((S.shape[0], S.shape[1] + 1, S.shape[2]))
        for t in range(S.shape[1]):
            X = np.stack([TH[:, t] / setup['thRef'], S[:, t] / setup['sMax']], axis=1)
            TH[:, t + 1] = TH[:, t] + setup['dRef'] * step[model]['fwd'](X, step[model]['par'])[0][:, 0]
        return TH

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps on the line cut, N = %d, two hot spots, rollout from θ_0 = 0'
          % (ms.T, setup['N']))
    print('=' * 100)
    Sm, THm = ms.field1D(setup['N'], setup['sMax'], setup['Fo'], setup['beta'])
    y0 = ms.mean0D(THm[0], Sm[0])
    preds, fields = {}, {}
    for model, lab in [('fno', 'FNO'), ('cnn', 'CNN')]:
        THp = rollout(model, Sm)[0]
        preds[lab], fields[lab] = ms.mean0D(THp, Sm[0]), THp - THm[0]
        print('%-4s field RMSE %.4f K, max. error %.4f K (max. θ %.3f K)' % (lab, np.sqrt(np.mean((THp - THm[0]) ** 2)),
                                                                           np.abs(THp - THm[0]).max(), THm.max()))
    ms.report(y0, preds)
    ms.save('fnoBasics', y0=y0, P=ms.profile(), y0D=preds, err1D=fields, th1D=THm[0])
    ms.figure('fnoBasics', ms.profile(), y0, preds, fields=fields, kind='1D', extent=setup['N'] * ms.DX)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    ax[0].semilogy(mm, Gex * h, color='#7a9cc6', lw=2.5, label='exact $h\\,G_m$')
    ax[0].semilogy(mm, np.abs(Gls) * h, 'o', ms=3, color='#1f3b73', label='least squares from data')
    ax[0].axvline(setup['modes'], color='k', lw=0.5, ls=':')
    ax[0].set_xlabel('cosine mode m (-), dotted: modes M of the FNO')
    ax[0].set_ylabel('transfer function (-)')
    ax[0].set_title('Operator in modal coordinates')
    ax[0].legend(fontsize=8)
    j = int(np.argmax([len(c) * 10 + max(q for _, _, q in c) / setup['qMax'] for c in chTe]))   # a 3-chip profile
    for i, N in [(1, 64), (2, 256)]:
        X, Y = test[N]
        X, Y = X[j:j + 1], Y[j:j + 1]
        x = (np.arange(N) + 0.5) * L / N * 1e3
        ax2 = ax[i].twinx()
        ax2.fill_between(x, X[0, 0] * setup['qMax'] / 1e3, step='mid', color='grey', alpha=0.2)
        ax2.set_ylabel("q'' (kW/m²)")
        ax[i].plot(x, Y[0, 0], color='#7a9cc6', lw=2.5, label='exact')
        ax[i].plot(x, thRef * fnoForward(X, res['fno']['par'])[0][0, 0], '--', color='#1f3b73', label='FNO')
        ax[i].plot(x, thRef * cnnForward(X, res['cnn']['par'])[0][0, 0], ':', color='#b3261e', lw=1.5,
                   label='CNN')
        ax[i].set_xlabel('x (mm)')
        ax[i].set_ylabel('θ (K)')
        ax[i].set_title('Test profile, N = %d (Δx = %.0f mm)%s' % (N, L / N * 1e3, ', training grid' if N == 64
                                                                   else ', zero-shot'))
        ax[i].legend(fontsize=8, loc='upper right')
    dxs = [L / N * 1e3 for N in setup['Ntest']]
    ax[3].loglog(dxs, [res['fno'][N] for N in setup['Ntest']], 'o-', color='#1f3b73', label='FNO')
    ax[3].loglog(dxs, [res['cnn'][N] for N in setup['Ntest']], 's--', color='#b3261e', label='CNN')
    ax[3].axvline(L / setup['N'] * 1e3, color='k', lw=0.5, ls=':')
    ax[3].set_xticks(dxs)
    ax[3].set_xticklabels(['%.0f' % v for v in dxs])
    ax[3].minorticks_off()
    ax[3].set_xlabel('cell size Δx (mm), dotted: training grid')
    ax[3].set_ylabel('test RMSE (K)')
    ax[3].set_title('Resolution transfer')
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/fnoBasics.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
