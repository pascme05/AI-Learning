#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Convolutional LSTM (ConvLSTM) on a 2D temperature field (top view of a plate with chips)
# File:         convLstm2D
# Date:         08.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.1
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Learning script for the convolutional LSTM (ConvLSTM) [1] on the 2D plate with chips of cnnSpace2D.py (level D of
the learning log). As in convLstm1D.py, the network does NOT see the temperature: it receives only the chip losses
s(x, y, t) and must predict the field θ(x, y, t) over the whole sequence. The cell code is the generic ConvLSTM of
convLstm1D.py (forward, BPTT, Adam), called with the 2D convolution of cnnSpace2D.py. Five parts:

    1) Cell: shapes and parameters of the ConvLSTM (3x3), pointwise LSTM (1x1) and memoryless CNN
    2) Gradient check of the 2D ConvLSTM (BPTT through 2D convolutions vs. central finite differences)
    3) Training of the three models on s(x, y, t) -> θ(x, y, t), test on sequences of twice the training length
    4) What the state holds: correlation of the cell-state channels with the temperature field
    5) Transfer: the trained ConvLSTM on a plate with twice the side length (four times the cells)
    M) Mission profile (mission.py): the trained models on the common loss profile, 0D mean over time and error field at t*

ConvLSTM cell (gate order i, f, g, o; * = 2D convolution with symmetric padding; x_t = s_t/s_ref, H channels):

    Z_t = W * [x_t; h_{t-1}] + b                         (4H channels, Ny x Nx)
    i, f, o = σ(Z_i), σ(Z_f), σ(Z_o),   g = tanh(Z_g)
    c_t = f ⊙ c_{t-1} + i ⊙ g,          h_t = o ⊙ tanh(c_t)
    θ̂_t = θ_ref · (w_y * h_t + b_y)                     (1x1 convolution)

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py, dnnBasics.py, cnnSpace1D.py,
            cnnSpace2D.py and convLstm1D.py in the folder
Outputs:    console report, figure convLstm2D.png next to this file

References:
[1] X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong and W.-C. Woo, "Convolutional LSTM network: A machine learning
    approach for precipitation nowcasting," Advances in Neural Information Processing Systems (NIPS), vol. 28,
    pp. 802-810, 2015.
[2] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.
[3] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," Proc. ICLR, 2015.

V1.0: 08.12.2026, Pascal Schirmer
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
from src.auxilary import rmse
from src.physics import genPlate
from src.DNN.dnnBasics import nParam
from src.CNN.cnnSpace2D import conv2Forward, conv2Backward, initCnn, cnnForward, cnnBackward
from convLstm1D import initClstm, clstmForward, clstmBackward, adamTrain

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['N'] = 24                     # cells per side of the training plate (-)
setup['Fo'] = 0.25                  # Fourier number per step κΔt/Δx² (-)
setup['beta'] = 0.05                # cooling per step (heat sink), τ_cool = 20 steps (-)
setup['sMax'] = 0.05                # max. heating per step of one chip (K)
setup['thRef'] = 1.0                # output scale of θ (K)
setup['nPool'] = 64                 # training trajectories in the pool (-)
setup['T'] = 60                     # steps per training sequence (-)
setup['Tte'] = 120                  # steps per test sequence (twice the training length)
setup['H'] = 8                      # hidden channels of the ConvLSTM (-)
setup['K'] = 3                      # kernel size K x K of the ConvLSTM (cells)
setup['B'] = 4                      # batch size (sequences)
setup['iter'] = 600                 # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-)


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    N, H, K = setup['N'], setup['H'], setup['K']
    toX = lambda S: (S / setup['sMax'])[:, :, None]                 # (B x T x Ny x Nx) -> (B x T x 1 x Ny x Nx)

    # ==============================================================================
    # 1) Cell and parameters
    # ==============================================================================
    print('=' * 100)
    print('1) 2D ConvLSTM cell: input s_t/s_ref (1 channel), H = %d hidden channels, kernel %d x %d' % (H, K, K))
    print('=' * 100)
    par = initClstm(1, H, K, rng, dim=2)
    print('Shapes: W %s (4H x (1+H) x K x K), b %s, Wy %s (1x1 read-out)' % (par['W'].shape, par['b'].shape,
                                                                           par['Wy'].shape))
    print('Parameters: ConvLSTM (%dx%d) %d, pointwise LSTM (1x1) %d, memoryless CNN (1 -> 8 -> 1, 5x5) %d'
          % (K, K, nParam(par), nParam(initClstm(1, H, 1, rng, dim=2)), nParam(initCnn(1, 8, 5, rng))))
    print('The state h_t, c_t is a stack of H maps of %d x %d cells (%d numbers); the weights do not grow with it.'
          % (N, N, 2 * H * N * N))

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check: BPTT through 2D convolutions vs. central finite differences (B = 2, T = 3, 5 x 5, H = 2)')
    print('=' * 100)
    parC = initClstm(1, 2, 3, rng, dim=2)
    Xc, Yc = rng.normal(size=(2, 3, 1, 5, 5)), rng.normal(size=(2, 3, 1, 5, 5))
    Yp, store = clstmForward(Xc, parC, conv2Forward)
    grad = clstmBackward(2.0 * (Yp - Yc) / Yc.size, store, parC, conv2Backward)
    eps = 1e-6
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp = np.mean((clstmForward(Xc, parC, conv2Forward)[0] - Yc) ** 2)
        parC[k][idx] = old - eps
        Lm = np.mean((clstmForward(Xc, parC, conv2Forward)[0] - Yc) ** 2)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        print('%-3s entry %-14s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                      num, rel))

    # ==============================================================================
    # 3) Training: ConvLSTM vs. pointwise LSTM vs. memoryless CNN
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Training on s(x, y, t) -> θ(x, y, t) (θ not given), %d x %d plate, Fo = %.2f, β = %.2f, %d iterations, '
          'test T = %d' % (N, N, setup['Fo'], setup['beta'], setup['iter'], setup['Tte']))
    print('=' * 100)
    S, TH = genPlate(setup['nPool'], setup['T'], N, N, setup, rng)
    TH = TH[:, 1:]                                                  # θ_{t+1} is the response to s_t
    Ste, THte = genPlate(4, setup['Tte'], N, N, setup, rng)
    THte = THte[:, 1:]
    res = {}
    for name, Kc in [('ConvLSTM', K), ('LSTM (1x1)', 1)]:
        p = initClstm(1, H, Kc, rng, dim=2)

        def lossGrad(r, p=p):
            idx = r.integers(0, setup['nPool'], setup['B'])
            Yp, st = clstmForward(toX(S[idx]), p, conv2Forward)
            e = Yp - (TH[idx] / setup['thRef'])[:, :, None]
            return np.mean(e ** 2), clstmBackward(2.0 * e / e.size, st, p, conv2Backward)
        t0 = time.time()
        p, hist = adamTrain(p, lossGrad, setup, rng)
        Yte = setup['thRef'] * clstmForward(toX(Ste), p, conv2Forward)[0][:, :, 0]
        res[name] = {'par': p, 'hist': hist, 'Y': Yte, 'time': time.time() - t0}
        print('%-16s trained in %.1f s' % (name, res[name]['time']))
    pC = initCnn(1, 8, 5, rng)                                      # memoryless: θ_t from s_t only

    def lossGradCnn(r):
        idx = r.integers(0, setup['nPool'], 4 * setup['B'])
        t = r.integers(0, setup['T'], 4 * setup['B'])
        Yp, st = cnnForward((S[idx, t] / setup['sMax'])[:, None], pC)
        e = Yp - (TH[idx, t] / setup['thRef'])[:, None]
        return np.mean(e ** 2), cnnBackward(2.0 * e / e.size, st, pC)
    t0 = time.time()
    pC, histC = adamTrain(pC, lossGradCnn, setup, rng)
    Ycnn = setup['thRef'] * np.stack([cnnForward((Ste[:, t] / setup['sMax'])[:, None], pC)[0][:, 0]
                                      for t in range(setup['Tte'])], axis=1)
    res['CNN (no memory)'] = {'par': pC, 'hist': histC, 'Y': Ycnn, 'time': time.time() - t0}
    for name, r in res.items():
        print('%-16s parameters %5d   train %6.1f s   test RMSE %.4f K   max. error %.3f K'
              % (name, nParam(r['par']), r['time'], rmse(r['Y'], THte), np.abs(r['Y'] - THte).max()))
    print('Max. temperature rise of the test fields: %.2f K' % THte.max())

    # ==============================================================================
    # 4) What the state holds
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Correlation of the cell-state channels c_k(x, y, t) of the ConvLSTM with θ(x, y, t) (test data)')
    print('=' * 100)
    _, st = clstmForward(toX(Ste), res['ConvLSTM']['par'], conv2Forward)
    C = np.stack([s[7] for s in st], axis=1)                        # (B x T x H x Ny x Nx)
    corr = np.array([np.corrcoef(C[:, :, k].ravel(), THte.ravel())[0, 1] for k in range(H)])
    kBest = int(np.argmax(np.abs(corr)))
    print('corr(c_k, θ) = %s' % np.array2string(corr, precision=3))
    print('Channel %d: |corr| = %.3f. The cell state stores the temperature map; the 3x3 gates move heat to the'
          % (kBest, abs(corr[kBest])))
    print('neighbours, one ring of cells per step.')

    # ==============================================================================
    # 5) Transfer
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Transfer: the trained ConvLSTM on a plate of %d x %d cells' % (2 * N, 2 * N))
    print('=' * 100)
    S2, TH2 = genPlate(2, setup['Tte'], 2 * N, 2 * N, setup, rng)
    Y2 = setup['thRef'] * clstmForward(toX(S2), res['ConvLSTM']['par'], conv2Forward)[0][:, :, 0]
    print('ConvLSTM test RMSE on %d x %d: %.4f K (%d x %d: %.4f K), max. rise %.2f K'
          % (2 * N, 2 * N, rmse(Y2, TH2[:, 1:]), N, N, rmse(res['ConvLSTM']['Y'], THte), TH2.max()))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps on the %d x %d plate, two chips, θ not given; error field at '
          't* = %d steps' % (ms.T, N, N, ms.TSTAR))
    print('=' * 100)
    Sm, THm = ms.field2D(N, N, setup['sMax'], setup['Fo'], setup['beta'])
    y0 = ms.mean0D(THm[0], Sm[0])
    preds, fields = {}, {'reference': THm[0, ms.TSTAR]}
    z = np.zeros((1, N, N))
    full = {}
    for name in ['ConvLSTM', 'LSTM (1x1)']:
        full[name] = np.vstack([z, setup['thRef'] * clstmForward(toX(Sm), res[name]['par'], conv2Forward)[0][0, :, 0]])
    full['CNN (no memory)'] = np.vstack([z, setup['thRef'] * np.stack(
        [cnnForward((Sm[:, t] / setup['sMax'])[:, None], pC)[0][0, 0] for t in range(ms.T)])])
    for name, THp in full.items():
        preds[name], fields[name] = ms.mean0D(THp, Sm[0]), THp[ms.TSTAR] - THm[0, ms.TSTAR]
        print('%-16s field RMSE %.4f K (all steps), at t*: RMSE %.4f K, max. error %.4f K (max. θ %.3f K)'
              % (name, rmse(THp, THm[0]), np.sqrt(np.mean(fields[name] ** 2)), np.abs(fields[name]).max(),
                 THm[0, ms.TSTAR].max()))
    ms.report(y0, preds)
    ms.save('convLstm2D', y0=y0, P=ms.profile(), y0D=preds, err2D=fields)
    ms.figure('convLstm2D', ms.profile(), y0, preds, fields=fields, kind='2D', extent=(N * ms.DX, N * ms.DX))

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 4, figsize=(17, 8))
    cols = {'ConvLSTM': '#1f3b73', 'LSTM (1x1)': '#7a9cc6', 'CNN (no memory)': '#c9d3dd'}
    for name, r in res.items():
        ax[0, 0].semilogy(r['hist'], color=cols[name], label=name)
        ax[1, 0].plot(np.sqrt(np.mean((r['Y'] - THte) ** 2, axis=(0, 2, 3))), color=cols[name], label=name)
    ax[0, 0].set_xlabel('iteration (-)')
    ax[0, 0].set_ylabel('train RMSE (scaled, -)')
    ax[0, 0].set_title('Training')
    ax[0, 0].legend(fontsize=8)
    ax[1, 0].set_yscale('log')
    ax[1, 0].axvline(setup['T'], color='k', lw=0.5, ls=':')
    ax[1, 0].set_xlabel('step t (-), dotted: training length')
    ax[1, 0].set_ylabel('RMSE over the plate (K)')
    ax[1, 0].set_title('Error over time (test)')
    ax[1, 0].legend(fontsize=8)
    tS = int(np.argmax(THte[0].max(axis=(1, 2))))                  # snapshot at the hottest step
    vm = THte[0, tS].max()
    Cs = C[0, tS, kBest] * np.sign(corr[kBest])
    panels = [(ax[0, 1], Ste[0, tS], 'Chip losses s (step %d)' % tS, 'Greys', 's (K/step)', None),
              (ax[0, 2], THte[0, tS], 'Reference θ', 'Blues', 'θ (K)', (0, vm)),
              (ax[0, 3], res['ConvLSTM']['Y'][0, tS], 'ConvLSTM (3x3)', 'Blues', 'θ (K)', (0, vm)),
              (ax[1, 1], res['LSTM (1x1)']['Y'][0, tS], 'Pointwise LSTM (1x1)', 'Blues', 'θ (K)', (0, vm)),
              (ax[1, 2], res['ConvLSTM']['Y'][0, tS] - THte[0, tS], 'Error ConvLSTM', 'RdBu_r', 'Δθ (K)',
               (-0.1 * vm, 0.1 * vm)),
              (ax[1, 3], Cs, 'Cell-state channel %d (corr %.2f)' % (kBest, abs(corr[kBest])), 'Blues', 'c (-)',
               None)]
    for a, F, title, cm, lab, lim in panels:
        im = a.imshow(F, origin='lower', cmap=cm, vmin=None if lim is None else lim[0],
                      vmax=None if lim is None else lim[1])
        a.set_title(title)
        a.set_xlabel('cell x (-)')
        a.set_ylabel('cell y (-)')
        fig.colorbar(im, ax=a, label=lab, fraction=0.046)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/convLstm2D.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
