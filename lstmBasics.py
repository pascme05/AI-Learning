#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Recurrent Neural Networks, Long Short-Term Memory (LSTM)
# File:         lstmBasics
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
Learning script for the LSTM [1, 2]. A single LSTM layer is written from scratch in NumPy (forward pass, backward
pass through time, Adam), so that every equation of the cell can be read and printed. The script has four parts:

    1) Forward pass of one cell with printed gates (shapes and values)
    2) Gradient check: analytic BPTT gradient vs. central finite differences
    3) Gradient flow: why the cell state mitigates vanishing gradients (LSTM vs. vanilla RNN)
    4) Toy task: learn a first-order thermal lag (one Foster RC element) from a power profile
    5) Comparison with the MLP of dnnBasics.py (window W) on the same test data
    6) Optional: same weights in torch.nn.LSTM give the same output (only if PyTorch is installed)

Cell equations (gate order i, f, g, o as in torch.nn.LSTM), x_t ∈ R^D input, h_t ∈ R^H hidden, c_t ∈ R^H cell state:

    z_t = W_x x_t + W_h h_{t-1} + b                      (4H pre-activations, stacked)
    i_t = σ(z_i),  f_t = σ(z_f),  g_t = tanh(z_g),  o_t = σ(z_o)
    c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t                      (cell state, additive update)
    h_t = o_t ⊙ tanh(c_t)                                (hidden state, output of the cell)
    ŷ_t = W_y h_t + b_y                                  (linear read-out, regression)

Inputs:     none (all settings in the section 'Settings'); dnnBasics.py in the same folder (part 5)
Outputs:    console report, figure lstmBasics.png next to this file

References:
[1] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.
[2] F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to forget: Continual prediction with LSTM," Neural
    Computation, vol. 12, no. 10, pp. 2451-2471, 2000.
[3] Y. Bengio, P. Simard and P. Frasconi, "Learning long-term dependencies with gradient descent is difficult," IEEE
    Trans. Neural Networks, vol. 5, no. 2, pp. 157-166, 1994.
[4] R. Jozefowicz, W. Zaremba and I. Sutskever, "An empirical exploration of recurrent network architectures," Proc.
    ICML, pp. 2342-2350, 2015.
[5] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," Proc. ICLR, 2015.

V1.0: 08.12.2026, Pascal Schirmer
- Initial version
V1.1: 08.12.2026, Pascal Schirmer
- Comparison with the MLP of dnnBasics.py (part 5); trainLstm moved here from dnnBasics.py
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

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seed'] = 0                   # random seed (-)
setup['H'] = 16                     # hidden units of the LSTM (-)
setup['T'] = 100                    # sequence length (samples)
setup['B'] = 32                     # batch size (sequences)
setup['iter'] = 1500                # training iterations (-)
setup['lr'] = 1e-2                  # learning rate of Adam (-)
setup['tau'] = 20.0                 # thermal time constant of the toy task (samples)
setup['Rth'] = 1.0                  # thermal resistance of the toy task (K/W)
setup['fBias'] = 1.0                # initial forget-gate bias, f ≈ σ(1) = 0.73 at start [4] (-)
setup['W'] = 40                     # input window of the MLP reference (samples), as dnnBasics.py
setup['hidden'] = [32, 32]          # hidden layers of the MLP reference (-), as dnnBasics.py


#######################################################################################################################
# Activations
#######################################################################################################################
def sigmoid(z):
    """
    Logistic function σ(z) = 1/(1 + e^{-z}), values in (0, 1): a 'soft switch' for the gates.
    Inputs:     1) z:   pre-activation (any shape)
    Outputs:    1) σ(z) (same shape)
    """
    return 1.0 / (1.0 + np.exp(-z))


#######################################################################################################################
# LSTM Layer (NumPy)
#######################################################################################################################
def initLstm(D, H, rng, fBias=1.0):
    """
    This function initialises the weights of one LSTM layer and a linear read-out.
    Inputs:     1) D:       input size (-)
                2) H:       hidden size (-)
                3) rng:     numpy random generator
                4) fBias:   initial bias of the forget gate (-)
    Outputs:    1) par:     dict with Wx (4H x D), Wh (4H x H), b (4H), Wy (1 x H), by (1)
    """
    s = 1.0 / np.sqrt(H)                                            # same uniform range as torch.nn.LSTM
    par = {'Wx': rng.uniform(-s, s, (4 * H, D)),
           'Wh': rng.uniform(-s, s, (4 * H, H)),
           'b': rng.uniform(-s, s, 4 * H),
           'Wy': rng.uniform(-s, s, (1, H)),
           'by': np.zeros(1)}
    par['b'][H:2 * H] = fBias                                       # forget gate open at start [2, 4]

    return par


def lstmStep(x, hPrev, cPrev, par):
    """
    This function computes one time step of the LSTM cell for a batch.
    Inputs:     1) x:       input x_t (B x D)
                2) hPrev:   hidden state h_{t-1} (B x H)
                3) cPrev:   cell state c_{t-1} (B x H)
                4) par:     weights (initLstm)
    Outputs:    1) h:       hidden state h_t (B x H)
                2) c:       cell state c_t (B x H)
                3) cache:   intermediate values for the backward pass
    """
    H = hPrev.shape[1]
    z = x @ par['Wx'].T + hPrev @ par['Wh'].T + par['b']            # (B x 4H)
    i = sigmoid(z[:, 0 * H:1 * H])                                  # input gate: how much new content is written
    f = sigmoid(z[:, 1 * H:2 * H])                                  # forget gate: how much old memory is kept
    g = np.tanh(z[:, 2 * H:3 * H])                                  # candidate content in (-1, 1)
    o = sigmoid(z[:, 3 * H:4 * H])                                  # output gate: how much memory is shown
    c = f * cPrev + i * g                                           # additive memory update (the key idea)
    tc = np.tanh(c)
    h = o * tc

    return h, c, (x, hPrev, cPrev, i, f, g, o, c, tc)


def lstmForward(X, par):
    """
    This function runs the LSTM over a sequence (h_0 = c_0 = 0) and applies the linear read-out.
    Inputs:     1) X:       input sequence (T x B x D)
                2) par:     weights (initLstm)
    Outputs:    1) Y:       prediction ŷ (T x B x 1)
                2) caches:  list of the step caches and hidden states for the backward pass
    """
    T, B, _ = X.shape
    H = par['Wh'].shape[1]
    h, c = np.zeros((B, H)), np.zeros((B, H))
    Y, caches, Hs = np.zeros((T, B, 1)), [], np.zeros((T, B, H))
    for t in range(T):
        h, c, cache = lstmStep(X[t], h, c, par)
        Y[t] = h @ par['Wy'].T + par['by']
        caches.append(cache)
        Hs[t] = h

    return Y, (caches, Hs)


def lstmBackward(dY, store, par):
    """
    This function computes the gradients by backpropagation through time (BPTT).
    Inputs:     1) dY:      ∂L/∂ŷ (T x B x 1)
                2) store:   caches of lstmForward
                3) par:     weights (initLstm)
    Outputs:    1) grad:    dict of ∂L/∂(weights), same keys and shapes as par
    """
    caches, Hs = store
    T, B, _ = dY.shape
    H = par['Wh'].shape[1]
    grad = {k: np.zeros_like(v) for k, v in par.items()}
    dhNext, dcNext = np.zeros((B, H)), np.zeros((B, H))

    for t in reversed(range(T)):
        x, hPrev, cPrev, i, f, g, o, c, tc = caches[t]

        # ==============================================================================
        # Read-out ŷ_t = W_y h_t + b_y
        # ==============================================================================
        grad['Wy'] += dY[t].T @ Hs[t]
        grad['by'] += dY[t].sum(axis=0)
        dh = dY[t] @ par['Wy'] + dhNext                             # from the output and from step t+1

        # ==============================================================================
        # Cell: h = o tanh(c), c = f c_prev + i g
        # ==============================================================================
        do = dh * tc
        dc = dcNext + dh * o * (1.0 - tc ** 2)                      # two paths into c_t
        di, df, dg = dc * g, dc * cPrev, dc * i
        dcNext = dc * f                                             # ∂c_t/∂c_{t-1} = f_t (direct path)

        # ==============================================================================
        # Pre-activations and weights
        # ==============================================================================
        dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2), do * o * (1 - o)], axis=1)
        grad['Wx'] += dz.T @ x
        grad['Wh'] += dz.T @ hPrev
        grad['b'] += dz.sum(axis=0)
        dhNext = dz @ par['Wh']

    return grad


def mseLoss(Y, Yt):
    """
    Mean squared error L = mean((ŷ − y)²) and its derivative ∂L/∂ŷ.
    Inputs:     1) Y:   prediction (T x B x 1)
                2) Yt:  target (T x B x 1)
    Outputs:    1) L:   loss (-)
                2) dY:  ∂L/∂ŷ (T x B x 1)
    """
    e = Y - Yt

    return np.mean(e ** 2), 2.0 * e / e.size


def adamStep(par, grad, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """
    One Adam update [5] in place.
    Inputs:     1) par, grad:   weights and gradients (dicts)
                2) state:       moments m, v and step counter n (dict)
                3) lr:          learning rate (-)
    Outputs:    none (par and state are updated)
    """
    state['n'] += 1
    for k in par:
        state['m'][k] = beta1 * state['m'][k] + (1 - beta1) * grad[k]
        state['v'][k] = beta2 * state['v'][k] + (1 - beta2) * grad[k] ** 2
        mHat = state['m'][k] / (1 - beta1 ** state['n'])
        vHat = state['v'][k] / (1 - beta2 ** state['n'])
        par[k] -= lr * mHat / (np.sqrt(vHat) + eps)


#######################################################################################################################
# Toy Data: first-order thermal lag (one Foster RC element)
#######################################################################################################################
def genThermal(B, T, tau, Rth, rng):
    """
    This function generates random piecewise-constant power profiles P (W) and the temperature rise θ (K) of one RC
    element, integrated exactly with zero-order hold:  θ_{n+1} = a θ_n + (1 − a) R_th P_n,  a = exp(−1/τ).
    The LSTM must learn a memory with time constant τ: exactly what the cell state c_t can hold.
    Inputs:     1) B, T:    batch size and sequence length (-)
                2) tau:     time constant (samples)
                3) Rth:     thermal resistance (K/W)
                4) rng:     numpy random generator
    Outputs:    1) P:       power (T x B x 1, W)
                2) theta:   temperature rise (T x B x 1, K)
    """
    a = np.exp(-1.0 / tau)
    P = np.zeros((T, B, 1))
    for b in range(B):
        t = 0
        while t < T:
            n = rng.integers(5, 30)                                 # step length (samples)
            P[t:t + n, b, 0] = rng.uniform(0.0, 1.0)
            t += n
    theta = np.zeros((T, B, 1))
    for t in range(1, T):
        theta[t] = a * theta[t - 1] + (1 - a) * Rth * P[t - 1]

    return P, theta


def trainLstm(setup, rng, Pte):
    """
    This function trains an LSTM with H = setup['Hlstm'] on random RC sequences (Adam, clipping, cosine decay).
    Inputs:     1) setup:   settings
                2) rng:     numpy random generator
                3) Pte:     test power (T x B x 1, W)
    Outputs:    1) par:     trained weights
                2) hist:    training RMSE per iteration (K)
                3) yTe:     test prediction (T x B x 1, K)
    """
    par = initLstm(1, setup['Hlstm'], rng, 1.0)
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    hist = []
    for n in range(setup['iter']):
        P, theta = genThermal(setup['B'], setup['T'], setup['tau'], setup['Rth'], rng)
        Y, store = lstmForward(P, par)
        L, dY = mseLoss(Y, theta)
        grad = lstmBackward(dY, store, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:
            grad = {k: v / gn for k, v in grad.items()}
        lr = setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter']))
        adamStep(par, grad, state, lr)
        hist.append(np.sqrt(L))

    return par, np.array(hist), lstmForward(Pte, par)[0]


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    rng = np.random.default_rng(setup['seed'])
    H = setup['H']

    # ==============================================================================
    # 1) Forward pass of one cell
    # ==============================================================================
    print('=' * 100)
    print('1) Forward pass of one LSTM cell (D = 1 input, H = 4 hidden units, batch B = 1)')
    print('=' * 100)
    par = initLstm(1, 4, rng, setup['fBias'])
    x, h0, c0 = np.array([[0.5]]), np.zeros((1, 4)), np.zeros((1, 4))
    h1, c1, (_, _, _, i, f, g, o, _, _) = lstmStep(x, h0, c0, par)
    print('Shapes: W_x %s, W_h %s, b %s (rows stacked as i, f, g, o)' % (par['Wx'].shape, par['Wh'].shape,
                                                                       par['b'].shape))
    for name, v in [('i (input gate, 0..1)', i), ('f (forget gate, 0..1)', f), ('g (candidate, -1..1)', g),
                    ('o (output gate, 0..1)', o), ('c_1 = f c_0 + i g', c1), ('h_1 = o tanh(c_1)', h1)]:
        print('%-24s %s' % (name, np.array2string(v[0], precision=3)))
    print('Note: f is about σ(1) = 0.73 because the forget bias starts at %.1f [4].' % setup['fBias'])

    # ==============================================================================
    # 2) Gradient check
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Gradient check: BPTT vs. central finite differences (T = 6, B = 3, H = 4)')
    print('=' * 100)
    parC = initLstm(2, 4, rng, setup['fBias'])
    Xc, Yc = rng.normal(size=(6, 3, 2)), rng.normal(size=(6, 3, 1))
    Yp, store = lstmForward(Xc, parC)
    _, dY = mseLoss(Yp, Yc)
    grad = lstmBackward(dY, store, parC)
    eps = 1e-6
    for k in parC:
        idx = tuple(int(rng.integers(0, s)) for s in parC[k].shape)      # one random entry per weight
        old = parC[k][idx]
        parC[k][idx] = old + eps
        Lp, _ = mseLoss(lstmForward(Xc, parC)[0], Yc)
        parC[k][idx] = old - eps
        Lm, _ = mseLoss(lstmForward(Xc, parC)[0], Yc)
        parC[k][idx] = old
        num = (Lp - Lm) / (2 * eps)
        rel = abs(num - grad[k][idx]) / max(abs(num) + abs(grad[k][idx]), 1e-12)
        print('%-3s entry %-8s analytic %+.6e   numeric %+.6e   rel. error %.1e' % (k, str(idx), grad[k][idx],
                                                                                    num, rel))
    print('A relative error below about 1e-6 confirms the backward pass.')

    # ==============================================================================
    # 3) Gradient flow: LSTM cell state vs. vanilla RNN
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Gradient flow over k steps back in time')
    print('=' * 100)
    Hr, K = 16, 100
    Wr = rng.normal(0, 1, (Hr, Hr))
    Wr *= 0.9 / np.max(np.abs(np.linalg.eigvals(Wr)))               # spectral radius 0.9 (stable RNN)
    hR, J, gainRnn = np.zeros(Hr), np.eye(Hr), []
    for _ in range(K):
        hR = np.tanh(Wr @ hR + rng.normal(0, 1, Hr))                # vanilla RNN h_t = tanh(W h_{t-1} + u_t)
        J = np.diag(1 - hR ** 2) @ Wr @ J                           # ∂h_t/∂h_0 = Π diag(1 − h²) W
        gainRnn.append(np.linalg.norm(J, 2))
    fGate = sigmoid(rng.normal(3.0, 0.5, (K, Hr)))                  # forget gates near 0.95 (learned 'remember')
    gainLstm = np.cumprod(fGate, axis=0).mean(axis=1)               # ∂c_t/∂c_0 (direct path) = Π f
    for k in [1, 10, 25, 50, 100]:
        print('k = %3d:  RNN ||∂h_k/∂h_0|| = %.2e    LSTM ∂c_k/∂c_0 (mean) = %.2e' % (k, gainRnn[k - 1],
                                                                                     gainLstm[k - 1]))
    print('The RNN gain shrinks geometrically (factor < 1 per step) [3]; the LSTM gain is a product of forget gates')
    print('that the network itself can hold near 1, so the error signal survives long delays [1, 2].')

    # ==============================================================================
    # 4) Toy task: thermal RC element
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Training: P (W) -> θ (K) of one RC element, τ = %.0f samples, R_th = %.1f K/W, H = %d'
          % (setup['tau'], setup['Rth'], H))
    print('=' * 100)
    par = initLstm(1, H, rng, setup['fBias'])
    state = {'n': 0, 'm': {k: np.zeros_like(v) for k, v in par.items()},
             'v': {k: np.zeros_like(v) for k, v in par.items()}}
    Pte, Tte = genThermal(8, 2 * setup['T'], setup['tau'], setup['Rth'], rng)   # test: twice as long
    hist, t0 = [], time.time()
    for n in range(setup['iter']):
        P, theta = genThermal(setup['B'], setup['T'], setup['tau'], setup['Rth'], rng)
        Y, store = lstmForward(P, par)
        L, dY = mseLoss(Y, theta)
        grad = lstmBackward(dY, store, par)
        gn = np.sqrt(sum(np.sum(v ** 2) for v in grad.values()))
        if gn > 1.0:                                                # gradient clipping (norm 1)
            grad = {k: v / gn for k, v in grad.items()}
        lr = setup['lr'] * 0.5 * (1 + np.cos(np.pi * n / setup['iter']))   # cosine decay of the step size
        adamStep(par, grad, state, lr)
        hist.append(L)
        if n % 250 == 0 or n == setup['iter'] - 1:
            Lte, _ = mseLoss(lstmForward(Pte, par)[0], Tte)
            print('iter %5d   train RMSE %.4f K   test RMSE %.4f K' % (n, np.sqrt(L), np.sqrt(Lte)))
    print('Training time: %.1f s' % (time.time() - t0))
    Yte, _ = lstmForward(Pte, par)
    print('Test (T = %d, twice the training length): RMSE %.4f K, max error %.4f K'
          % (2 * setup['T'], np.sqrt(np.mean((Yte - Tte) ** 2)), np.max(np.abs(Yte - Tte))))

    # ==============================================================================
    # 5) Comparison with the MLP of dnnBasics.py
    # ==============================================================================
    from dnnBasics import trainMlp, nParam, rmse                    # imported here: dnnBasics imports this file
    print('\n' + '=' * 100)
    print('5) Comparison with the MLP of dnnBasics.py (window W = %d, hidden %s, same iterations and test data)'
          % (setup['W'], setup['hidden']))
    print('=' * 100)
    t0 = time.time()
    parM, histM, yM = trainMlp(setup['W'], setup, rng, Pte, Tte)
    print('MLP training time: %.1f s' % (time.time() - t0))
    print('%-22s %10s %14s %14s %18s' % ('model', 'parameters', 'test RMSE (K)', 'max error (K)', 'memory'))
    print('%-22s %10d %14.4f %14.4f %18s' % ('MLP, W = %d' % setup['W'], nParam(parM), rmse(yM, Tte),
                                              np.max(np.abs(yM - Tte)), '%d samples' % setup['W']))
    print('%-22s %10d %14.4f %14.4f %18s' % ('LSTM, H = %d' % H, nParam(par), rmse(Yte, Tte),
                                              np.max(np.abs(Yte - Tte)), 'unbounded (state)'))
    print('The MLP needs the window as input and has no state; the LSTM summarises the whole past in c_t.')

    # ==============================================================================
    # 6) Optional: comparison with torch.nn.LSTM
    # ==============================================================================
    print('\n' + '=' * 100)
    print('6) Comparison with torch.nn.LSTM (same weights)')
    print('=' * 100)
    try:
        import torch
        net = torch.nn.LSTM(1, H)                                   # gate order i, f, g, o (as here)
        with torch.no_grad():
            net.weight_ih_l0.copy_(torch.tensor(par['Wx']))
            net.weight_hh_l0.copy_(torch.tensor(par['Wh']))
            net.bias_ih_l0.copy_(torch.tensor(par['b']))
            net.bias_hh_l0.zero_()                                  # torch has two biases: b = b_ih + b_hh
            hT, _ = net(torch.tensor(Pte, dtype=torch.float32))
            yT = hT.numpy() @ par['Wy'].T + par['by']
        print('max |ŷ_numpy − ŷ_torch| = %.2e K (float32 precision): the equations are identical.'
              % np.max(np.abs(yT - Yte)))
    except ImportError:
        print('PyTorch is not installed: skipped (pip install torch).')

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(np.sqrt(hist), color='#1f3b73', label='LSTM, H = %d' % H)
    ax[0].semilogy(histM, color='#7a9cc6', label='MLP, W = %d' % setup['W'])
    ax[0].set_xlabel('iteration (-)')
    ax[0].set_ylabel('train RMSE (K)')
    ax[0].set_title('Training')
    ax[0].legend()
    ax[1].semilogy(range(1, K + 1), gainRnn, color='#7a9cc6', label='vanilla RNN  ||∂h_k/∂h_0||')
    ax[1].semilogy(range(1, K + 1), gainLstm, color='#1f3b73', label='LSTM  ∂c_k/∂c_0 = Π f')
    ax[1].set_xlabel('steps back in time k (-)')
    ax[1].set_ylabel('gradient gain (-)')
    ax[1].set_title('Gradient flow')
    ax[1].legend()
    ax2 = ax[2].twinx()
    ax2.step(range(2 * setup['T']), Pte[:, 0, 0], where='post', color='grey', alpha=0.5)
    ax2.set_ylabel('P (W)')
    ax[2].plot(Tte[:, 0, 0], color='#7a9cc6', lw=2, label='RC reference θ')
    ax[2].plot(Yte[:, 0, 0], '--', color='#1f3b73', label='LSTM prediction')
    ax[2].plot(yM[:, 0, 0], ':', color='#b3261e', label='MLP, W = %d' % setup['W'])
    ax[2].axvline(setup['T'], color='k', lw=0.5, ls=':')
    ax[2].set_xlabel('time (samples)')
    ax[2].set_ylabel('θ (K)')
    ax[2].set_title('Test sequence (dotted: training length)')
    ax[2].legend(loc='upper right')
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lstmBasics.png')
    fig.savefig(out, dpi=150)
    print('\nFigure saved: %s' % out)
    plt.show()


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
