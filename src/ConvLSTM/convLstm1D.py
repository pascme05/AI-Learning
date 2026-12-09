#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Convolutional LSTM (ConvLSTM) on a 1D temperature field
# File:         convLstm1D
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
Learning script for the convolutional LSTM (ConvLSTM) [1] on the 1D conductor of cnnSpace1D.py (level D of the
learning log). In contrast to the CNN, the network does NOT see the temperature: it receives only the heating field
s(x, t) and must predict θ(x, t) over the whole sequence, i.e. it must store the temperature field in its own state.
The ConvLSTM is the LSTM of lstmBasics.py [2, 3] with every matrix product replaced by a convolution, so that the
state is a field and the update is local. Written from scratch in NumPy (forward, BPTT, Adam). Five parts:

    1) Cell: shapes and parameters of the ConvLSTM, pointwise LSTM (K = 1) and memoryless CNN
    2) Gradient check of the ConvLSTM (BPTT through convolutions vs. central finite differences)
    3) Training of the three models on s(x, t) -> θ(x, t), test on sequences of twice the training length
    4) What the state holds: correlation of the cell-state channels with the temperature field
    5) Transfer: the trained ConvLSTM on a conductor of twice the length
    M) Mission profile (mission.py): the trained models on the common loss profile, 0D mean over time and error map x × t

ConvLSTM cell (gate order i, f, g, o; * = convolution with symmetric padding; x_t = s_t/s_ref, H channels):

    Z_t = W * [x_t; h_{t-1}] + b                         (4H channels)
    i, f, o = σ(Z_i), σ(Z_f), σ(Z_o),   g = tanh(Z_g)
    c_t = f ⊙ c_{t-1} + i ⊙ g,          h_t = o ⊙ tanh(c_t)
    θ̂_t = θ_ref · (w_y * h_t + b_y)                     (1x1 convolution)

Inputs:     none (all settings in the section 'Settings'); lstmBasics.py, dnnBasics.py, cnnSpace1D.py in the folder
Outputs:    console report, figure convLstm1D.png next to this file

References:
[1] X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong and W.-C. Woo, "Convolutional LSTM network: A machine learning
    approach for precipitation nowcasting," Advances in Neural Information Processing Systems (NIPS), vol. 28,
    pp. 802-810, 2015.
[2] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.
[3] F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to forget: Continual prediction with LSTM," Neural
    Computation, vol. 12, no. 10, pp. 2451-2471, 2000.
[4] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," Proc. ICLR, 2015.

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
from src.auxilary import adamStep, sigmoid, rmse
from src.physics import genField
from src.DNN.dnnBasics import nParam
from src.CNN.cnnSpace1D import convForward, convBackward, initCnn, cnnForward, cnnBackward

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['N'] = 64                     # cells of the training conductor (-)
setup['Fo'] = 0.25                  # Fourier number per step κΔt/Δx² (-)
setup['beta'] = 0.05                # cooling per step, τ_c = 20 steps as the RC task (-)
setup['sMax'] = 0.05                # max. heating per step of one hot spot (K)
setup['thRef'] = 1.0                # output scale of θ (K)
setup['nPool'] = 128                # training trajectories in the pool (-)
setup['T'] = 80                     # steps per training sequence (-)
setup['Tte'] = 160                  # steps per test sequence (twice the training length)
setup['H'] = 8                      # hidden channels of the ConvLSTM (-)
setup['K'] = 3                      # kernel size of the ConvLSTM (cells)
setup['B'] = 8                      # batch size (sequences)
setup['iter'] = 1000                # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-)


#######################################################################################################################
# ConvLSTM (generic: the convolution is passed in, so the same code serves 1D and 2D)
#######################################################################################################################
def initClstm(Cin, H, K, rng, dim=1, fBias=1.0):
    """
    This function initialises a ConvLSTM layer and its 1x1 read-out (uniform ±1/sqrt(H·K^dim) as torch, forget bias).
    Inputs:     1) Cin:     input channels (-)
                2) H:       hidden channels (-)
                3) K:       kernel size (cells)
                4) rng:     numpy random generator
                5) dim:     spatial dimensions (1 or 2)
                6) fBias:   initial bias of the forget gate (-)
    Outputs:    1) par:     dict with W (4H x (Cin+H) x K^dim), b (4H), Wy (1 x H x 1^dim), by (1)
    """
    s = 1.0 / np.sqrt(H * K ** dim)
    par = {'W': rng.uniform(-s, s, (4 * H, Cin + H) + (K,) * dim), 'b': np.zeros(4 * H),
           'Wy': rng.uniform(-1.0 / np.sqrt(H), 1.0 / np.sqrt(H), (1, H) + (1,) * dim), 'by': np.zeros(1)}
    par['b'][H:2 * H] = fBias                                       # forget gate open at the start

    return par


def clstmForward(X, par, conv):
    """
    This function runs the ConvLSTM over a sequence of fields (h_0 = c_0 = 0) with a 1x1 convolutional read-out.
    Inputs:     1) X:       input fields (B x T x Cin x space)
                2) par:     weights (initClstm)
                3) conv:    convolution forward function, conv(X, W, b) -> (Z, cache)
    Outputs:    1) Y:       output fields (B x T x 1 x space)
                2) store:   caches for BPTT
    """
    Bn, T = X.shape[:2]
    H = par['Wy'].shape[1]
    h = np.zeros((Bn, H) + X.shape[3:])
    c = np.zeros_like(h)
    Y, store = np.zeros((Bn, T, 1) + X.shape[3:]), []
    for t in range(T):
        Z, cz = conv(np.concatenate([X[:, t], h], axis=1), par['W'], par['b'])
        i, f = sigmoid(Z[:, :H]), sigmoid(Z[:, H:2 * H])
        g, o = np.tanh(Z[:, 2 * H:3 * H]), sigmoid(Z[:, 3 * H:])
        cPrev = c
        c = f * c + i * g                                           # cell state: a field, additive update
        tc = np.tanh(c)
        h = o * tc
        Y[:, t], cy = conv(h, par['Wy'], par['by'])
        store.append((cz, cy, cPrev, i, f, g, o, c, tc))

    return Y, store


def clstmBackward(dY, store, par, convB):
    """
    This function computes the gradients of the ConvLSTM by backpropagation through time.
    Inputs:     1) dY:      ∂L/∂Y (B x T x 1 x space)
                2) store:   caches of clstmForward
                3) par:     weights (initClstm)
                4) convB:   convolution backward function, convB(dZ, W, cache) -> (dX, dW, db)
    Outputs:    1) grad:    dict of ∂L/∂(weights), same keys as par
    """
    H = par['Wy'].shape[1]
    Cin = par['W'].shape[1] - H
    grad = {k: np.zeros_like(v) for k, v in par.items()}
    dhNext, dcNext = 0.0, 0.0
    for t in reversed(range(len(store))):
        cz, cy, cPrev, i, f, g, o, c, tc = store[t]
        dh, dWy, dby = convB(dY[:, t], par['Wy'], cy)
        grad['Wy'] += dWy
        grad['by'] += dby
        dh = dh + dhNext
        do = dh * tc
        dc = dcNext + dh * o * (1.0 - tc ** 2)
        dcNext = dc * f                                             # direct path of the cell state (CEC)
        dZ = np.concatenate([dc * g * i * (1 - i), dc * cPrev * f * (1 - f), dc * i * (1 - g ** 2),
                             do * o * (1 - o)], axis=1)
        dXh, dW, db = convB(dZ, par['W'], cz)
        grad['W'] += dW
        grad['b'] += db
        dhNext = dXh[:, Cin:]                                       # gradient into h_{t-1}

    return grad


def adamTrain(par, lossGrad, setup, rng):
    """
    This function trains a model with Adam, gradient clipping (norm 1) and a cosine decay of the step size.
    Inputs:     1) par:         initial weights
                2) lossGrad:    function(rng) -> (loss, grad) on a new mini-batch
                3) setup:       settings
                4) rng:         numpy random generator
    Outputs:    1) par:         trained weights
                2) hist:        training RMSE per iteration (scaled units)
    """
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = []
    for n in range(setup['iter']):
        L, grad = lossGrad(rng)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        adamStep(par, grad, state, setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter'])))
        hist.append(np.sqrt(L))

    return par, np.array(hist)


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    N, H, K = setup['N'], setup['H'], setup['K']
    toX = lambda S: (S / setup['sMax'])[:, :, None]                 # (B x T x N) -> (B x T x 1 x N)

    # ==============================================================================
    # 1) Cell and parameters
    # ==============================================================================
    print('=' * 100)
    print('1) ConvLSTM cell: input s_t/s_ref (1 channel), H = %d hidden channels, kernel K = %d' % (H, K))
    print('=' * 100)
    par = initClstm(1, H, K, rng)
    print('Shapes: W %s (4H x (1+H) x K), b %s, Wy %s (1x1 read-out)' % (par['W'].shape, par['b'].shape,
                                                                       par['Wy'].shape))
    print('Parameters: ConvLSTM (K = %d) %d, pointwise LSTM (K = 1) %d, memoryless CNN (1 -> 8 -> 1, K = 5) %d'
          % (K, nParam(par), nParam(initClstm(1, H, 1, rng)), nParam(initCnn(1, 8, 5, rng))))
    print('The state h_t, c_t is a field of H channels x N cells; its size grows with N, the weights do not.')

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check: BPTT through convolutions vs. central finite differences (B = 2, T = 4, N = 6, H = 2)')
    print('=' * 100)
    parC = initClstm(1, 2, 3, rng)
    Xc, Yc = rng.normal(size=(2, 4, 1, 6)), rng.normal(size=(2, 4, 1, 6))
    Yp, store = clstmForward(Xc, parC, convForward)
    grad = clstmBackward(2.0 * (Yp - Yc) / Yc.size, store, parC, convBackward)
    eps = 1e-6
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp = np.mean((clstmForward(Xc, parC, convForward)[0] - Yc) ** 2)
        parC[k][idx] = old - eps
        Lm = np.mean((clstmForward(Xc, parC, convForward)[0] - Yc) ** 2)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        print('%-3s entry %-10s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                      num, rel))

    # ==============================================================================
    # 3) Training: ConvLSTM vs. pointwise LSTM vs. memoryless CNN
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Training on s(x, t) -> θ(x, t) (θ not given), Fo = %.2f, β = %.2f, %d iterations, test T = %d'
          % (setup['Fo'], setup['beta'], setup['iter'], setup['Tte']))
    print('=' * 100)
    S, TH = genField(setup['nPool'], setup['T'], N, setup, rng)
    TH = TH[:, 1:]                                                  # θ_{t+1} is the response to s_t
    Ste, THte = genField(8, setup['Tte'], N, setup, rng)
    THte = THte[:, 1:]
    res = {}
    for name, Kc in [('ConvLSTM', K), ('LSTM (K=1)', 1)]:
        p = initClstm(1, H, Kc, rng)

        def lossGrad(r, p=p):
            idx = r.integers(0, setup['nPool'], setup['B'])
            Yp, st = clstmForward(toX(S[idx]), p, convForward)
            e = Yp - (TH[idx] / setup['thRef'])[:, :, None]
            return np.mean(e ** 2), clstmBackward(2.0 * e / e.size, st, p, convBackward)
        t0 = time.time()
        p, hist = adamTrain(p, lossGrad, setup, rng)
        Yte = setup['thRef'] * clstmForward(toX(Ste), p, convForward)[0][:, :, 0]
        res[name] = {'par': p, 'hist': hist, 'Y': Yte, 'time': time.time() - t0}
    pC = initCnn(1, 8, 5, rng)                                      # memoryless: θ_t from s_t only

    def lossGradCnn(r):
        idx = r.integers(0, setup['nPool'], setup['B'])
        t = r.integers(0, setup['T'], setup['B'])
        Yp, st = cnnForward((S[idx, t] / setup['sMax'])[:, None], pC)
        e = Yp - (TH[idx, t] / setup['thRef'])[:, None]
        return np.mean(e ** 2), cnnBackward(2.0 * e / e.size, st, pC)
    t0 = time.time()
    pC, histC = adamTrain(pC, lossGradCnn, setup, rng)
    Ycnn = setup['thRef'] * np.stack([cnnForward((Ste[:, t] / setup['sMax'])[:, None], pC)[0][:, 0]
                                      for t in range(setup['Tte'])], axis=1)
    res['CNN (no memory)'] = {'par': pC, 'hist': histC, 'Y': Ycnn, 'time': time.time() - t0}
    for name, r in res.items():
        print('%-16s parameters %5d   train %5.1f s   test RMSE %.4f K   max. error %.3f K'
              % (name, nParam(r['par']), r['time'], rmse(r['Y'], THte), np.abs(r['Y'] - THte).max()))
    print('Max. temperature rise of the test fields: %.2f K' % THte.max())

    # ==============================================================================
    # 4) What the state holds
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Correlation of the cell-state channels c_k(x, t) of the ConvLSTM with θ(x, t) (test data)')
    print('=' * 100)
    _, st = clstmForward(toX(Ste), res['ConvLSTM']['par'], convForward)
    C = np.stack([s[7] for s in st], axis=1)                        # (B x T x H x N)
    corr = [np.corrcoef(C[:, :, k].ravel(), THte.ravel())[0, 1] for k in range(H)]
    print('corr(c_k, θ) = %s' % np.array2string(np.array(corr), precision=3))
    print('At least one channel is almost a copy of the temperature field: the cell state has become the thermal')
    print('capacity of every cell, and the convolution of the gates the heat exchange with the neighbours.')

    # ==============================================================================
    # 5) Transfer
    # ==============================================================================
    print('\n' + '=' * 100)
    print('5) Transfer: the trained ConvLSTM on a conductor of N = %d cells' % (2 * N))
    print('=' * 100)
    S2, TH2 = genField(8, setup['Tte'], 2 * N, setup, rng)
    Y2 = setup['thRef'] * clstmForward(toX(S2), res['ConvLSTM']['par'], convForward)[0][:, :, 0]
    print('ConvLSTM test RMSE on N = %d: %.4f K (N = %d: %.4f K), max. rise %.2f K'
          % (2 * N, rmse(Y2, TH2[:, 1:]), N, rmse(res['ConvLSTM']['Y'], THte), TH2.max()))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps on the line cut, N = %d, two hot spots, θ not given' % (ms.T, N))
    print('=' * 100)
    Sm, THm = ms.field1D(N, setup['sMax'], setup['Fo'], setup['beta'])
    y0 = ms.mean0D(THm[0], Sm[0])
    preds, fields = {}, {}
    z = np.zeros((1, N))
    for name in ['ConvLSTM', 'LSTM (K=1)']:
        THp = np.vstack([z, setup['thRef'] * clstmForward(toX(Sm), res[name]['par'], convForward)[0][0, :, 0]])
        preds[name], fields[name] = ms.mean0D(THp, Sm[0]), THp - THm[0]
    THp = np.vstack([z, setup['thRef'] * np.stack([cnnForward((Sm[:, t] / setup['sMax'])[:, None], pC)[0][0, 0]
                                                   for t in range(ms.T)])])
    preds['CNN (no memory)'], fields['CNN (no memory)'] = ms.mean0D(THp, Sm[0]), THp - THm[0]
    for name, F in fields.items():
        print('%-16s field RMSE %.4f K, max. error %.4f K (max. θ %.3f K)' % (name, np.sqrt(np.mean(F ** 2)),
                                                                            np.abs(F).max(), THm.max()))
    ms.report(y0, preds)
    ms.save('convLstm1D', y0=y0, P=ms.profile(), y0D=preds, err1D=fields, th1D=THm[0])
    ms.figure('convLstm1D', ms.profile(), y0, preds, fields=fields, kind='1D', extent=N * ms.DX)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 5, figsize=(20, 4))
    cols = {'ConvLSTM': '#1f3b73', 'LSTM (K=1)': '#7a9cc6', 'CNN (no memory)': '#c9d3dd'}
    for name, r in res.items():
        ax[0].semilogy(r['hist'], color=cols[name], label=name)
        ax[4].plot(np.sqrt(np.mean((r['Y'] - THte) ** 2, axis=(0, 2))), color=cols[name], label=name)
    ax[0].set_xlabel('iteration (-)')
    ax[0].set_ylabel('train RMSE (scaled, -)')
    ax[0].set_title('Training')
    ax[0].legend(fontsize=8)
    vm = THte[0].max()
    for k, (F, title) in enumerate([(THte[0], 'Reference θ(x, t)'), (res['ConvLSTM']['Y'][0], 'ConvLSTM'),
                                    (res['LSTM (K=1)']['Y'][0], 'Pointwise LSTM (K = 1)')]):
        im = ax[1 + k].imshow(F.T, aspect='auto', origin='lower', cmap='Blues', vmin=0, vmax=vm)
        ax[1 + k].set_xlabel('step t (-)')
        ax[1 + k].set_ylabel('cell i (-)')
        ax[1 + k].set_title(title)
    fig.colorbar(im, ax=ax[3], label='θ (K)')
    ax[4].set_yscale('log')
    ax[4].axvline(setup['T'], color='k', lw=0.5, ls=':')
    ax[4].set_xlabel('step t (-), dotted: training length')
    ax[4].set_ylabel('RMSE over the field (K)')
    ax[4].set_title('Error over time (test)')
    ax[4].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/convLstm1D.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
