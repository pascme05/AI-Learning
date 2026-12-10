#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Benchmark: Joule heating with temperature-dependent losses and two time constants
# File:         jouleBenchmark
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
Benchmark of the model families of this log on one problem: the temperature of a chip fed with a current i(t) at
ambient temperature T_a. The resistance of the chip rises with its temperature (α as for copper [1]), so the losses
depend on the state, and the heat leaves through two thermal paths with a fast (chip, τ_a) and a slow (heat sink,
τ_b) time constant (Foster network [2]). Discrete, exact for a current held during one step dt:

    P_k       = R_0 (1 + α (T_a + θ_k − T_0)) i_k²                          losses (W)
    x_a,k+1   = a_a x_a,k + R_a (1 − a_a) P_k,   a_a = exp(−dt / τ_a)        fast Foster element (K)
    x_b,k+1   = a_b x_b,k + R_b (1 − a_b) P_k,   a_b = exp(−dt / τ_b)        slow Foster element (K)
    θ_k       = x_a,k + x_b,k                                               rise of the chip over T_a (K)

Steady state: θ_ss = R_th R_0 (1 + α (T_a − T_0)) i² / (1 − α R_th R_0 i²), R_th = R_a + R_b; thermal runaway for
i ≥ i_run = 1 / sqrt(α R_th R_0). The models see i(t) and T_a (no measured temperature) and predict θ(t) over the
whole sequence (simulation, virtual sensor). Training and validation targets carry measurement noise; the test sets
are compared with the noise-free truth.

Models (all trained on the same data; the networks with the same Optuna budget [3]):

    grey box            the equations above, 5 unknown parameters (R_0 R_a, τ_a, R_0 R_b, τ_b, α), Levenberg-
                        Marquardt [4, 5]; the physics-informed end of the scale (inverse problem of pinnBasics.py)
    grey box, R const.  the same with α = 0 (4 parameters): linear model
    linear filter       ridge regression on L = 1024 past samples of i² and i² (T_a − T_0) (DLinear-like [6])
    MLP, W = 80         window of 80 samples of (i, T_a), as chapter 6; sees less than one slow time constant
    TCN                 dilated causal convolutions [7], receptive field 1024 samples
    LSTM                one layer, whole sequence [8]
    Transformer         encoder on 64 patches of 16 samples (1024 samples) [9, 10]
    hybrid              grey box, R const. + MLP (W = 80) on (i, T_a, θ_lin) that learns the residual

The script has five parts:

    1) Physics: steady state, gain of the resistance feedback, runaway current, step responses, memory
    2) Fit: grey boxes (Levenberg-Marquardt), linear filter (ridge, λ on validation), Optuna search for every
       network (TPE, same trials and iterations)
    3) Final models (2 seeds): test RMSE and max. error at the training currents (≤ 8 A) and beyond (10 A, 12 A),
       parameters, training time, inference time; the LSTM once more with 4 times the iterations
    4) Data efficiency: test RMSE over the number of training sequences
    M) Mission profile (mission.py) stretched to 2000 s as a current profile

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.BEN.jouleBenchmark   (needs torch and optuna, e.g. pip install torch optuna)
Outputs:    console report, figures results/figures/jouleBenchmark.png and jouleBenchmark_mission.png

References:
[1] International Electrotechnical Commission, "IEC 60028: International standard of resistance for copper," 1925.
[2] JEDEC, "Transient dual interface test method for the measurement of the thermal resistance junction-to-case of
    semiconductor devices with heat flow through a single path," JESD51-14, 2010.
[3] T. Akiba, S. Sano, T. Yanase, T. Ohta and M. Koyama, "Optuna: a next-generation hyperparameter optimization
    framework," Proc. KDD, 2019.
[4] K. Levenberg, "A method for the solution of certain non-linear problems in least squares," Quarterly of Applied
    Mathematics, vol. 2, no. 2, pp. 164-168, 1944.
[5] D. W. Marquardt, "An algorithm for least-squares estimation of nonlinear parameters," Journal of the SIAM,
    vol. 11, no. 2, pp. 431-441, 1963.
[6] A. Zeng, M. Chen, L. Zhang and Q. Xu, "Are transformers effective for time series forecasting?," Proc. AAAI, 2023.
[7] F. Yu and V. Koltun, "Multi-scale context aggregation by dilated convolutions," Proc. ICLR, 2016.
[8] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, 1997.
[9] A. Vaswani et al., "Attention is all you need," Proc. NeurIPS, 2017.
[10] Y. Nie, N. H. Nguyen, P. Sinthong and J. Kalagnanam, "A time series is worth 64 words: long-term forecasting
     with transformers," Proc. ICLR, 2023.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# External
# ==============================================================================
import time
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna

# ==============================================================================
# Internal
# ==============================================================================
from src.Profile import mission as ms

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['dt'] = 1.0                   # time step (s)
setup['T0'] = 20.0                  # reference temperature of R_0 (°C)
setup['R0'] = 1.0                   # resistance at T_0 (Ω)
setup['alpha'] = 0.0039             # temperature coefficient of the chip resistance (1/K) [1]
setup['Ra'] = 0.4                   # thermal resistance of the fast element (K/W)
setup['tauA'] = 20.0                # fast time constant, chip (s)
setup['Rb'] = 0.6                   # thermal resistance of the slow element (K/W)
setup['tauB'] = 200.0               # slow time constant, heat sink (s)
setup['iMax'] = 8.0                 # largest current of the training data (A)
setup['iEx'] = [10.0, 12.0]         # largest currents of the extrapolation tests (A)
setup['TaRange'] = [10.0, 40.0]     # ambient temperature, constant per sequence (°C)
setup['hold'] = [20, 300]           # duration of one current level (samples)
setup['pZero'] = 0.2                # probability of a level with i = 0 (-)
setup['noise'] = 0.2                # measurement noise of the training and validation targets (K)
setup['T'] = 1200                   # training and validation sequence length (samples), test: 2T
setup['nTr'] = 64                   # training sequences (-)
setup['nVa'] = 16                   # validation sequences (-)
setup['nTe'] = 64                   # test sequences (-)
setup['nEx'] = 32                   # sequences per extrapolation test (-)
setup['seedTr'] = 1                 # random seed of the training data (-)
setup['seedVa'] = 2                 # random seed of the validation data (-)
setup['seedTe'] = 0                 # random seed of the test data (-)
setup['seedEx'] = 3                 # random seed of the extrapolation data (-)
setup['W'] = 80                     # input window of the MLP and the hybrid (samples)
setup['Lrec'] = 1024                # receptive field of the TCN, window of the linear filter and the Transformer (-)
setup['patch'] = 16                 # samples per patch (token) of the Transformer (-)
setup['B'] = 16                     # sequences per batch (-)
setup['nWin'] = 32                  # windows per sequence and batch of the window models (-)
setup['nTrials'] = 10               # Optuna trials per network (-)
setup['nStartup'] = 4               # random trials before TPE (-)
setup['iterTrial'] = 250            # training iterations per trial (-)
setup['iterFinal'] = 1200           # training iterations of the final models (-)
setup['seeds'] = [1, 2]             # seeds of the final models (-)
setup['iterLong'] = 4800            # iterations of the long LSTM run of part 3 (-)
setup['nData'] = [4, 16, 64]        # training sequences of part 4 (-)
setup['lmIter'] = 40                # iterations of Levenberg-Marquardt (-)
setup['lambdas'] = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]  # ridge penalties of the linear filter (-)
setup['stretch'] = 10               # mission: samples per step of mission.py (-)
setup['TaMis'] = 25.0               # ambient temperature of the mission (°C)
setup['thScale'] = 100.0            # scale of θ for the networks (K)
setup['threads'] = 4                # CPU threads of PyTorch (-)

#######################################################################################################################
# Internal
#######################################################################################################################
NETS = ['MLP, W = 80', 'TCN', 'LSTM', 'Transformer', 'hybrid']
MODELS = ['grey box', 'grey box, R const.', 'linear filter'] + NETS
COLS = {'grey box': '#1f3b73', 'grey box, R const.': '#7a9cc6', 'linear filter': '#9e9e9e',
        'MLP, W = 80': '#e08a00', 'TCN': '#2e7d32', 'LSTM': '#b3261e', 'Transformer': '#7e2f8e', 'hybrid': '#4dbeee'}
SEQ = ['TCN', 'LSTM']               # models that map the whole sequence at once
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(setup['threads'])


#######################################################################################################################
# Physics and data
#######################################################################################################################
def pTrue(setup):
    """
    True parameters of the grey box.
    Inputs:     1) setup:   settings
    Outputs:    1) p:       (k_a = R_0 R_a (K/A²), τ_a (s), k_b = R_0 R_b (K/A²), τ_b (s), α (1/K))
    """
    return (setup['R0'] * setup['Ra'], setup['tauA'], setup['R0'] * setup['Rb'], setup['tauB'], setup['alpha'])


def simulate(I, Ta, p, setup):
    """
    Two Foster elements with the losses P_k = R_0 (1 + α (T_a + θ_k − T_0)) i_k², zero-order hold, start at rest.
    Inputs:     1) I:       currents (n x T) (A)
                2) Ta:      ambient temperature per sequence (n) (°C)
                3) p:       (k_a, τ_a, k_b, τ_b, α), k = R_0 R_th of the element (K/A²)
                4) setup:   settings
    Outputs:    1) th:      rise of the chip θ_k over T_a (n x T) (K)
    """
    ka, ta, kb, tb, al = p
    aA, aB = np.exp(-setup['dt'] / ta), np.exp(-setup['dt'] / tb)
    xa, xb = np.zeros(I.shape[0]), np.zeros(I.shape[0])
    th = np.empty(I.shape)
    for k in range(I.shape[1]):
        th[:, k] = xa + xb
        q = (1.0 + al * (Ta + th[:, k] - setup['T0'])) * I[:, k] ** 2
        xa = aA * xa + ka * (1.0 - aA) * q
        xb = aB * xb + kb * (1.0 - aB) * q

    return th


def genData(n, T, iMax, setup, rng):
    """
    Random current profiles: levels held for a random time, i = iMax sqrt(u) (uniform in i²), some levels zero.
    Inputs:     1) n, T:    sequences and samples (-)
                2) iMax:    largest current (A)
                3) setup:   settings
                4) rng:     numpy random generator
    Outputs:    1) I:       currents (n x T) (A)
                2) Ta:      ambient temperatures (n) (°C)
                3) th:      exact rise (n x T) (K)
                4) thM:     measured rise, th + noise (n x T) (K)
    """
    I = np.zeros((n, T))
    for b in range(n):
        k = 0
        while k < T:
            d = int(rng.integers(setup['hold'][0], setup['hold'][1]))
            I[b, k:k + d] = 0.0 if rng.random() < setup['pZero'] else iMax * np.sqrt(rng.random())
            k += d
    Ta = rng.uniform(setup['TaRange'][0], setup['TaRange'][1], n)
    th = simulate(I, Ta, pTrue(setup), setup)
    thM = th + setup['noise'] * rng.standard_normal(th.shape)

    return I, Ta, th, thM


def steady(i, Ta, setup, alpha=None):
    """
    Steady rise of the chip for a constant current.
    Inputs:     1) i:       current (A)
                2) Ta:      ambient temperature (°C)
                3) setup:   settings
                4) alpha:   temperature coefficient (1/K), default setup['alpha']
    Outputs:    1) th:      θ_ss (K), inf beyond the runaway current
    """
    al = setup['alpha'] if alpha is None else alpha
    k = setup['R0'] * (setup['Ra'] + setup['Rb'])
    den = 1.0 - al * k * i ** 2

    return np.where(den > 0, k * (1.0 + al * (Ta - setup['T0'])) * i ** 2 / np.maximum(den, 1e-12), np.inf)


#######################################################################################################################
# Grey box and linear filter
#######################################################################################################################
def fitGrey(I, Ta, th, setup, linear=False):
    """
    Levenberg-Marquardt fit of the grey box [4, 5] in log parameters (positive k and τ), finite-difference Jacobian.
    Inputs:     1) I, Ta:   training currents (n x T) and ambient temperatures (n)
                2) th:      measured rise (n x T) (K)
                3) setup:   settings
                4) linear:  True: α = 0 (4 parameters)
    Outputs:    1) p:       (k_a, τ_a, k_b, τ_b, α)
                2) nIt:     iterations used (-)
    """
    q = np.array([np.log(0.3), np.log(5.0), np.log(0.3), np.log(50.0)] + ([] if linear else [0.0]))

    def unpack(q):
        return (np.exp(q[0]), np.exp(q[1]), np.exp(q[2]), np.exp(q[3]), 0.0 if linear else q[4])

    def res(q):
        return (simulate(I, Ta, unpack(q), setup) - th).ravel()

    r = res(q)
    cost, mu, nIt = r @ r, 1e-3, 0
    for nIt in range(1, setup['lmIter'] + 1):
        J = np.stack([(res(q + 1e-6 * e) - r) / 1e-6 for e in np.eye(len(q))], axis=1)
        H, g = J.T @ J, J.T @ r
        step = np.zeros_like(q)
        while mu < 1e10:
            step = -np.linalg.solve(H + mu * np.diag(np.diag(H)), g)
            r2 = res(q + step)
            if r2 @ r2 < cost:
                q, r, cost, mu = q + step, r2, r2 @ r2, max(mu / 10.0, 1e-12)
                break
            mu *= 10.0
        if np.abs(step).max() < 1e-9 or mu >= 1e10:
            break

    return unpack(q), nIt


def linFeat(I, Ta, setup):
    """
    Features of the linear filter: i² and i² (T_a − T_0), scaled to about one.
    Inputs:     1) I, Ta:   currents (n x T) and ambient temperatures (n)
                2) setup:   settings
    Outputs:    1) Fs:      features (2 x n x T)
    """
    q = I ** 2 / setup['iMax'] ** 2

    return np.stack([q, q * (Ta[:, None] - setup['T0']) / 20.0])


def fitLin(I, Ta, th, setup, lam, stride=8):
    """
    Ridge regression θ_k = b + Σ_c Σ_m h_c,m f_c,k−m, m = 0 ... L − 1, on every stride-th sample.
    Inputs:     1) I, Ta, th: training data
                2) setup:   settings
                3) lam:     ridge penalty (-), relative to the mean diagonal of X^T X
                4) stride:  subsampling of the rows (-)
    Outputs:    1) h:       filters (2 x L), h[:, m] weighs the sample m steps back
                2) b:       bias (K)
    """
    L = setup['Lrec']
    Fs = np.pad(linFeat(I, Ta, setup), ((0, 0), (0, 0), (L - 1, 0)))
    win = np.lib.stride_tricks.sliding_window_view(Fs, L, axis=2)[:, :, ::stride]     # 2 x n x T' x L
    X = np.concatenate([win[0], win[1]], axis=2).reshape(-1, 2 * L)
    Y = th[:, ::stride].ravel()
    Xm, Ym = X.mean(0), Y.mean()
    A = (X - Xm).T @ (X - Xm)
    w = np.linalg.solve(A + lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0]), (X - Xm).T @ (Y - Ym))
    h = w.reshape(2, L)[:, ::-1]

    return h, Ym - Xm @ w


def predLin(h, b, I, Ta, setup):
    """
    Prediction of the linear filter by causal FFT convolution.
    Inputs:     1) h, b:    filters (2 x L) and bias
                2) I, Ta:   currents (n x T) and ambient temperatures (n)
                3) setup:   settings
    Outputs:    1) th:      predicted rise (n x T) (K)
    """
    Fs, T = linFeat(I, Ta, setup), I.shape[1]
    nF = int(2 ** np.ceil(np.log2(T + h.shape[1])))
    y = sum(np.fft.irfft(np.fft.rfft(Fs[c], nF, axis=1) * np.fft.rfft(h[c], nF), nF, axis=1)[:, :T] for c in range(2))

    return y + b


#######################################################################################################################
# Networks
#######################################################################################################################
class WinMLP(nn.Module):
    """MLP on a window (m x W x C); hybrid: adds the last θ_lin of the window (channel 2) as a residual base."""
    def __init__(self, C, W, depth, width, resid=False):
        super().__init__()
        lay, n0 = [nn.Flatten()], C * W
        for _ in range(depth):
            lay += [nn.Linear(n0, width), nn.SiLU()]
            n0 = width
        self.f = nn.Sequential(*lay, nn.Linear(n0, 1))
        self.resid = resid

    def forward(self, x):
        y = self.f(x)[:, 0]
        return y + x[:, -1, 2] if self.resid else y


class TCN(nn.Module):
    """Dilated causal convolutions (K = 2, dilation 2^l), residual GELU blocks, receptive field Lrec samples."""
    def __init__(self, Cin, C, Lrec):
        super().__init__()
        self.L = Lrec
        self.inp = nn.Conv1d(Cin, C, 1)
        self.conv = nn.ModuleList([nn.Conv1d(C, C, 2, dilation=2 ** l) for l in range(int(np.log2(Lrec)))])
        self.out = nn.Conv1d(C, 1, 1)

    def forward(self, X):
        T = X.shape[1]
        h = self.inp(padSeq(X, self.L).transpose(1, 2))
        for l, c in enumerate(self.conv):
            h = h + F.gelu(c(F.pad(h, (2 ** l, 0))))
        return self.out(h)[:, 0, -T:]


class LSTMNet(nn.Module):
    """One LSTM layer and a linear read-out, zero initial state (system at rest)."""
    def __init__(self, Cin, H):
        super().__init__()
        self.lstm = nn.LSTM(Cin, H, batch_first=True)
        self.out = nn.Linear(H, 1)

    def forward(self, X):
        return self.out(self.lstm(X)[0])[..., 0]


class PatchTF(nn.Module):
    """Transformer encoder on patches of the window [10]: tokens = linear embedding of 'patch' samples."""
    def __init__(self, Cin, d, nLay, Lrec, patch, nHead=2):
        super().__init__()
        self.nP = Lrec // patch
        self.emb = nn.Linear(Cin * patch, d)
        self.pos = nn.Parameter(0.02 * torch.randn(self.nP, d))
        layer = nn.TransformerEncoderLayer(d, nHead, 2 * d, dropout=0.0, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, nLay, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        z = self.emb(x.reshape(x.shape[0], self.nP, -1)) + self.pos
        return self.head(self.norm(self.enc(z))[:, -1])[:, 0]


def build(kind, hp, setup):
    """
    Builds a network.
    Inputs:     1) kind:    name of the model (NETS)
                2) hp:      hyperparameters
                3) setup:   settings
    Outputs:    1) net:     torch module
    """
    if kind == 'MLP, W = 80':
        return WinMLP(2, setup['W'], hp['depth'], hp['width'])
    if kind == 'hybrid':
        return WinMLP(3, setup['W'], hp['depth'], hp['width'], resid=True)
    if kind == 'TCN':
        return TCN(2, hp['C'], setup['Lrec'])
    if kind == 'LSTM':
        return LSTMNet(2, hp['H'])

    return PatchTF(2, hp['d'], hp['layers'], setup['Lrec'], setup['patch'])


def winLen(kind, setup):
    """Window length of a window model."""
    return setup['Lrec'] if kind == 'Transformer' else setup['W']


def nPar(net):
    """Number of trainable parameters."""
    return sum(p.numel() for p in net.parameters())


def padSeq(X, L):
    """
    History before the start: i = 0 and θ_lin = 0 (at rest), T_a unchanged.
    Inputs:     1) X:       inputs (n x T x C): i, T_a, (θ_lin)
                2) L:       window (-)
    Outputs:    1) Xp:      padded inputs (n x T+L−1 x C)
    """
    pad = torch.zeros(X.shape[0], L - 1, X.shape[2], dtype=X.dtype)
    pad[:, :, 1] = X[:, :1, 1]

    return torch.cat([pad, X], dim=1)


def windows(Xp, L, b, k):
    """Windows of L samples ending at sample k of sequence b (padded input) -> (m x L x C)."""
    return Xp[b[:, None], k[:, None] + torch.arange(L)[None, :]]


def toInput(I, Ta, setup, thLin=None):
    """
    Network inputs: i / iMax, (T_a − 25 °C) / 15 K and optionally θ_lin / thScale.
    Inputs:     1) I, Ta:   currents (n x T) and ambient temperatures (n)
                2) setup:   settings
                3) thLin:   prediction of the linear grey box (n x T) or None
    Outputs:    1) X:       tensor (n x T x C)
    """
    ch = [I / setup['iMax'], np.repeat(((Ta - 25.0) / 15.0)[:, None], I.shape[1], axis=1)]
    if thLin is not None:
        ch.append(thLin / setup['thScale'])

    return torch.tensor(np.stack(ch, axis=-1), dtype=torch.float32)


def predict(net, kind, X, setup, chunk=2048):
    """
    Prediction of a network for every sample of every sequence.
    Inputs:     1) net, kind: network and its name
                2) X:       inputs (n x T x C)
                3) setup:   settings
                4) chunk:   windows per forward pass (-)
    Outputs:    1) th:      predicted rise (n x T) (K)
    """
    net.eval()
    with torch.no_grad():
        if kind in SEQ:
            y = net(X).numpy()
        else:
            L, (n, T) = winLen(kind, setup), X.shape[:2]
            Xp = padSeq(X, L)
            b, k = torch.arange(n).repeat_interleave(T), torch.arange(T).repeat(n)
            y = np.concatenate([net(windows(Xp, L, b[s:s + chunk], k[s:s + chunk])).numpy()
                                for s in range(0, n * T, chunk)]).reshape(n, T)
    net.train()

    return y * setup['thScale']


def train(kind, hp, X, Y, setup, seed, iters):
    """
    Adam with cosine decay of the learning rate and gradient clipping (norm 1), loss MSE of θ / thScale.
    Sequence models: B whole sequences per step; window models: nWin random windows of each of B sequences.
    Inputs:     1) kind, hp: model and hyperparameters
                2) X, Y:    inputs (n x T x C) and measured θ / thScale (n x T)
                3) setup:   settings
                4) seed:    random seed of the initialisation and the batches (-)
                5) iters:   training iterations (-)
    Outputs:    1) net:     trained network
                2) tTr:     training time (s)
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(kind, hp, setup)
    opt = torch.optim.Adam(net.parameters(), lr=hp['lr'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    n, T = Y.shape
    B = min(setup['B'], n)
    Xp = None if kind in SEQ else padSeq(X, winLen(kind, setup))
    t0 = time.time()
    for _ in range(iters):
        b = torch.tensor(rng.choice(n, B, replace=False))
        if kind in SEQ:
            loss = F.mse_loss(net(X[b]), Y[b])
        else:
            bb = b.repeat_interleave(setup['nWin'])
            kk = torch.tensor(rng.integers(0, T, len(bb)))
            loss = F.mse_loss(net(windows(Xp, winLen(kind, setup), bb, kk)), Y[bb, kk])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()

    return net, time.time() - t0


def suggest(trial, kind):
    """
    Search space of the networks: learning rate and size.
    Inputs:     1) trial:   Optuna trial
                2) kind:    model name
    Outputs:    1) hp:      hyperparameters
    """
    hp = {'lr': trial.suggest_float('lr', 1e-3, 3e-2, log=True)}
    if kind in ['MLP, W = 80', 'hybrid']:
        hp['depth'] = trial.suggest_int('depth', 1, 3)
        hp['width'] = trial.suggest_int('width', 8, 64, log=True)
    elif kind == 'TCN':
        hp['C'] = trial.suggest_int('C', 4, 32, log=True)
    elif kind == 'LSTM':
        hp['H'] = trial.suggest_int('H', 8, 64, log=True)
    else:
        hp['d'] = trial.suggest_categorical('d', [16, 32])
        hp['layers'] = trial.suggest_int('layers', 1, 2)

    return hp


def hpStr(hp):
    """Short text of the hyperparameters."""
    return ', '.join(('%s %.1e' if k == 'lr' else '%s %d') % (k, v) for k, v in hp.items())


def rmse(e):
    """Root mean square."""
    return float(np.sqrt(np.mean(e ** 2)))


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    """
    Runs the five parts, prints the report and saves the figures.
    Inputs:     1) setup:   settings
    Outputs:    none
    """
    tStart = time.time()
    print('PyTorch %s, Optuna %s, %d CPU threads' % (torch.__version__, optuna.__version__, setup['threads']))
    tr = genData(setup['nTr'], setup['T'], setup['iMax'], setup, np.random.default_rng(setup['seedTr']))
    va = genData(setup['nVa'], setup['T'], setup['iMax'], setup, np.random.default_rng(setup['seedVa']))
    te = genData(setup['nTe'], 2 * setup['T'], setup['iMax'], setup, np.random.default_rng(setup['seedTe']))
    ex = [genData(setup['nEx'], 2 * setup['T'], iM, setup, np.random.default_rng(setup['seedEx'] + j))
          for j, iM in enumerate(setup['iEx'])]
    tests = [('≤ %g A' % setup['iMax'], te)] + [('≤ %g A' % iM, d) for iM, d in zip(setup['iEx'], ex)]

    # ==============================================================================
    # 1) Physics
    # ==============================================================================
    print('=' * 100)
    print('1) Physics: two Foster elements, losses with R(T)')
    print('=' * 100)
    k = setup['R0'] * (setup['Ra'] + setup['Rb'])
    iRun = 1.0 / np.sqrt(setup['alpha'] * k)
    print('R_th = %.1f K/W, τ_a = %g s, τ_b = %g s, α = %.4f 1/K; runaway current i_run = %.1f A'
          % (setup['Ra'] + setup['Rb'], setup['tauA'], setup['tauB'], setup['alpha'], iRun))
    for i in [4.0, setup['iMax']] + setup['iEx']:
        g = 1.0 / (1.0 - setup['alpha'] * k * i ** 2)
        print('i = %4.1f A, T_a = 20 °C: θ_ss = %6.1f K (R const.: %5.1f K), feedback gain 1/(1 − α R_th R_0 i²) '
              '= %.2f'
              % (i, steady(i, 20.0, setup), steady(i, 20.0, setup, 0.0), g))
    print('Memory of the slow element after W = %d samples: exp(−W/τ_b) = %.2f; after L = %d: %.4f'
          % (setup['W'], np.exp(-setup['W'] / setup['tauB']), setup['Lrec'], np.exp(-setup['Lrec'] / setup['tauB'])))
    print('Data: θ max. %.1f K (train), %.1f K (test), %s K (extrapolation); noise %.1f K on train and validation'
          % (tr[2].max(), te[2].max(), ' / '.join('%.0f' % d[2].max() for d in ex), setup['noise']))
    tStep = np.arange(3000)
    steps = {i: simulate(np.full((1, len(tStep)), i), np.array([20.0]), pTrue(setup), setup)[0]
             for i in [4.0, 8.0, 10.0, 12.0]}
    stepLin = {i: simulate(np.full((1, len(tStep)), i), np.array([20.0]), pTrue(setup)[:4] + (0.0,), setup)[0]
               for i in [8.0, 12.0]}

    # ==============================================================================
    # 2) Fit
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Fit: grey boxes, linear filter and Optuna search of the networks (%d trials x %d iterations)'
          % (setup['nTrials'], setup['iterTrial']))
    print('=' * 100)
    res, fits = {}, {}
    for name, lin in [('grey box', False), ('grey box, R const.', True)]:
        t0 = time.time()
        p, nIt = fitGrey(tr[0], tr[1], tr[3], setup, linear=lin)
        fits[name] = p
        res[name] = {'tTr': [time.time() - t0], 'nPar': 4 if lin else 5}
        print('%-20s k_a %.4f, τ_a %6.2f s, k_b %.4f, τ_b %6.1f s, α %.5f 1/K; %d LM iterations, %.1f s'
              % ((name,) + tuple(p) + (nIt, time.time() - t0)))
    print('%-20s k_a %.4f, τ_a %6.2f s, k_b %.4f, τ_b %6.1f s, α %.5f 1/K' % (('true',) + pTrue(setup)))
    t0 = time.time()
    eLam = []
    for lam in setup['lambdas']:
        h, b = fitLin(tr[0], tr[1], tr[3], setup, lam)
        eLam.append(rmse(predLin(h, b, va[0], va[1], setup) - va[3]))
    lamBest = setup['lambdas'][int(np.argmin(eLam))]
    h, b = fitLin(tr[0], tr[1], tr[3], setup, lamBest)
    fits['linear filter'] = (h, b)
    res['linear filter'] = {'tTr': [time.time() - t0], 'nPar': h.size + 1}
    print('linear filter: λ = %.0e (val. %s), %d parameters, %.1f s'
          % (lamBest, ', '.join('%.3f' % e for e in eLam), h.size + 1, time.time() - t0))

    # inputs of the networks; the hybrid uses the linear grey box of the training data
    thLin = lambda d: simulate(d[0], d[1], fits['grey box, R const.'], setup)
    Xs = {'tr': (toInput(tr[0], tr[1], setup), toInput(tr[0], tr[1], setup, thLin(tr))),
          'va': (toInput(va[0], va[1], setup), toInput(va[0], va[1], setup, thLin(va)))}
    for lab, d in tests:
        Xs[lab] = (toInput(d[0], d[1], setup), toInput(d[0], d[1], setup, thLin(d)))
    Ytr = torch.tensor(tr[3] / setup['thScale'], dtype=torch.float32)
    xin = lambda kind, key: Xs[key][1 if kind == 'hybrid' else 0]
    best, studies = {}, {}
    for kind in NETS:
        t0 = time.time()

        def objective(trial):
            hp = suggest(trial, kind)
            net, _ = train(kind, hp, xin(kind, 'tr'), Ytr, setup, 0, setup['iterTrial'])
            return rmse(predict(net, kind, xin(kind, 'va'), setup) - va[3])

        st = optuna.create_study(study_name='benchmark, %s' % kind, direction='minimize',
                                 sampler=optuna.samplers.TPESampler(n_startup_trials=setup['nStartup'], seed=0))
        st.optimize(objective, n_trials=setup['nTrials'])
        studies[kind] = st
        best[kind] = dict(st.best_params)
        print('%-12s best val. %.3f K (%s), %.0f s' % (kind, st.best_value, hpStr(best[kind]), time.time() - t0))

    # ==============================================================================
    # 3) Final models
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Final models: %d iterations, seeds %s; test against the noise-free truth' % (setup['iterFinal'],
                                                                                          setup['seeds']))
    print('=' * 100)
    preds, nets = {}, {}
    for name in MODELS:
        if name in NETS:
            res[name] = {'tTr': [], 'nPar': 0}
            outs = []
            for s in setup['seeds']:
                net, tTr = train(name, best[name], xin(name, 'tr'), Ytr, setup, s, setup['iterFinal'])
                res[name]['tTr'].append(tTr)
                res[name]['nPar'] = nPar(net)
                t0 = time.time()
                outs.append({lab: predict(net, name, xin(name, lab), setup) for lab, _ in tests})
                res[name]['tInf'] = (time.time() - t0) / sum(d[0].size for _, d in tests) * 1e6
                nets.setdefault(name, net)
        else:
            t0 = time.time()
            if name == 'linear filter':
                outs = [{lab: predLin(fits[name][0], fits[name][1], d[0], d[1], setup) for lab, d in tests}]
            else:
                outs = [{lab: simulate(d[0], d[1], fits[name], setup) for lab, d in tests}]
            res[name]['tInf'] = (time.time() - t0) / sum(d[0].size for _, d in tests) * 1e6
        preds[name] = outs[0]
        for lab, d in tests:
            res[name][lab] = [rmse(o[lab] - d[2]) for o in outs]
            res[name]['max ' + lab] = max(float(np.abs(o[lab] - d[2]).max()) for o in outs)
    labs = [lab for lab, _ in tests]
    print('%-20s %7s %8s %15s %9s %9s %9s %8s %8s' % ('model', 'param.', 'tr. (s)', 'RMSE %s (K)' % labs[0],
                                                     'max (K)', labs[1], labs[2], 'max 12A', 'µs/samp.'))
    for name in MODELS:
        r = res[name]
        print('%-20s %7d %8.1f %8.3f ± %.3f %9.3f %9.3f %9.3f %8.2f %8.2f'
              % (name, r['nPar'], np.mean(r['tTr']), np.mean(r[labs[0]]), np.std(r[labs[0]]), r['max ' + labs[0]],
                 np.mean(r[labs[1]]), np.mean(r[labs[2]]), r['max ' + labs[2]], r['tInf']))
    net, tTr = train('LSTM', best['LSTM'], xin('LSTM', 'tr'), Ytr, setup, setup['seeds'][0], setup['iterLong'])
    eL = [rmse(predict(net, 'LSTM', xin('LSTM', lab), setup) - d[2]) for lab, d in tests]
    print('LSTM with %d iterations (seed %d, %.0f s): RMSE %s K'
          % (setup['iterLong'], setup['seeds'][0], tTr, ' / '.join('%.3f' % e for e in eL)))

    # ==============================================================================
    # 4) Data efficiency
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Data efficiency: test RMSE (≤ %g A) over the number of training sequences, seed %d'
          % (setup['iMax'], setup['seeds'][0]))
    print('=' * 100)
    dataModels = ['grey box', 'linear filter', 'LSTM', 'hybrid']
    effi = {m: [] for m in dataModels}
    for nD in setup['nData']:
        sub = tuple(a[:nD] for a in tr)
        pG = fitGrey(sub[0], sub[1], sub[3], setup)[0]
        effi['grey box'].append(rmse(simulate(te[0], te[1], pG, setup) - te[2]))
        hD, bD = fitLin(sub[0], sub[1], sub[3], setup, lamBest)
        effi['linear filter'].append(rmse(predLin(hD, bD, te[0], te[1], setup) - te[2]))
        pL = fitGrey(sub[0], sub[1], sub[3], setup, linear=True)[0]
        Ysub = torch.tensor(sub[3] / setup['thScale'], dtype=torch.float32)
        for name in ['LSTM', 'hybrid']:
            Xtr = toInput(sub[0], sub[1], setup, simulate(sub[0], sub[1], pL, setup) if name == 'hybrid' else None)
            Xte = toInput(te[0], te[1], setup, simulate(te[0], te[1], pL, setup) if name == 'hybrid' else None)
            net, _ = train(name, best[name], Xtr, Ysub, setup, setup['seeds'][0], setup['iterFinal'])
            effi[name].append(rmse(predict(net, name, Xte, setup) - te[2]))
        print('n = %3d sequences: ' % nD + ', '.join('%s %.3f K' % (m, effi[m][-1]) for m in dataModels))

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile of mission.py, %d s per step, i = %g A sqrt(P), T_a = %g °C'
          % (setup['stretch'], setup['iMax'], setup['TaMis']))
    print('=' * 100)
    Im = np.repeat(setup['iMax'] * np.sqrt(ms.profile()), setup['stretch'])[None, :]
    Tam = np.array([setup['TaMis']])
    thM = simulate(Im, Tam, pTrue(setup), setup)[0]
    mis = {}
    for name in MODELS:
        if name in NETS:
            X = toInput(Im, Tam, setup, simulate(Im, Tam, fits['grey box, R const.'], setup))
            mis[name] = predict(nets[name], name, X[..., :3 if name == 'hybrid' else 2], setup)[0]
        elif name == 'linear filter':
            mis[name] = predLin(fits[name][0], fits[name][1], Im, Tam, setup)[0]
        else:
            mis[name] = simulate(Im, Tam, fits[name], setup)[0]
        print('%-20s RMSE %.3f K, max. error %.3f K' % (name, rmse(mis[name] - thM), np.abs(mis[name] - thM).max()))

    # ==============================================================================
    # Figures
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    a = ax[0, 0]
    for j, (i, y) in enumerate(steps.items()):
        a.semilogx(tStep[1:], y[1:], color=ms.COLS[j], label='i = %g A' % i)
    for i, y in stepLin.items():
        a.semilogx(tStep[1:], y[1:], ':', color=ms.COLS[[4.0, 8.0, 10.0, 12.0].index(i)], lw=1)
    for tau in [setup['tauA'], setup['tauB']]:
        a.axvline(tau, color='grey', lw=0.6, ls='--')
    a.set_xlabel('t (s), dashed: τ_a and τ_b')
    a.set_ylabel('θ (K)')
    a.set_title('(a) Step responses, T_a = 20 °C (dotted: R const.)')
    a.legend(fontsize=8)
    a = ax[0, 1]
    x = np.arange(len(MODELS))
    for j, lab in enumerate(labs):
        a.bar(x + (j - 1) * 0.27, [np.mean(res[m][lab]) for m in MODELS], 0.27, color=['#1f3b73', '#7a9cc6',
                                                                                         '#c9d3dd'][j],
              label='test %s' % lab)
    a.set_yscale('log')
    a.set_xticks(x)
    a.set_xticklabels(MODELS, rotation=35, ha='right', fontsize=8)
    a.set_ylabel('RMSE of θ (K)')
    a.set_title('(b) Test RMSE: training range and extrapolation')
    a.set_ylim(top=2e3)
    a.legend(fontsize=8, ncol=3, loc='upper center')
    a.grid(axis='y', which='both', alpha=0.3)
    a = ax[0, 2]
    for name in MODELS:
        a.loglog(res[name]['nPar'], np.mean(res[name][labs[0]]), 'o', color=COLS[name], ms=7)
        a.annotate(name, (res[name]['nPar'], np.mean(res[name][labs[0]])), fontsize=7,
                   xytext=(4, -10 if name == 'hybrid' else 3), textcoords='offset points')
    a.set_xlabel('trainable parameters (-)')
    a.set_ylabel('test RMSE ≤ %g A (K)' % setup['iMax'])
    a.set_title('(c) Accuracy vs. size')
    a.grid(which='both', alpha=0.3)
    sIdx = int(np.argmax(te[2].max(axis=1)))
    tt = np.arange(te[0].shape[1]) * setup['dt']
    a = ax[1, 0]
    a2 = a.twinx()
    a2.step(tt, te[0][sIdx], where='post', color='grey', alpha=0.4)
    a2.set_ylabel('i (A)', color='grey')
    a.plot(tt, te[2][sIdx], color='#c9d3dd', lw=4, label='exact')
    for name in ['grey box, R const.', 'MLP, W = 80', 'LSTM', 'hybrid']:
        a.plot(tt, preds[name][labs[0]][sIdx], '--', color=COLS[name], lw=1.2, label=name)
    a.set_xlabel('t (s)')
    a.set_ylabel('θ (K)')
    a.set_title('(d) Test sequence %d (T_a = %.0f °C)' % (sIdx, te[1][sIdx]))
    a.legend(fontsize=7, loc='upper left')
    a = ax[1, 1]
    for name in MODELS:
        a.plot(tt, preds[name][labs[0]][sIdx] - te[2][sIdx], color=COLS[name], lw=1, label=name)
    a.axhline(0, color='k', lw=0.5)
    a.set_xlabel('t (s)')
    a.set_ylabel('error of θ (K)')
    a.set_title('(e) Error over time, same sequence')
    a.legend(fontsize=7, ncol=2)
    a = ax[1, 2]
    for m in dataModels:
        a.loglog(setup['nData'], effi[m], 'o-', color=COLS[m], label=m)
    a.set_xticks(setup['nData'])
    a.set_xticklabels([str(n) for n in setup['nData']])
    a.minorticks_off()
    a.set_xlabel('training sequences (-)')
    a.set_ylabel('test RMSE ≤ %g A (K)' % setup['iMax'])
    a.set_title('(f) Data efficiency')
    a.legend(fontsize=8)
    a.grid(which='both', alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/jouleBenchmark.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s' % out)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    tm = np.arange(Im.shape[1]) * setup['dt']
    a2 = ax[0].twinx()
    a2.step(tm, Im[0], where='post', color='grey', alpha=0.4)
    a2.set_ylabel('i (A)', color='grey')
    ax[0].plot(tm, thM, color='#c9d3dd', lw=4, label='exact')
    for name in MODELS:
        ax[0].plot(tm, mis[name], '--', color=COLS[name], lw=1.1, label=name)
        ax[1].plot(tm, mis[name] - thM, color=COLS[name], lw=1.1, label=name)
    ax[0].set_xlabel('t (s)')
    ax[0].set_ylabel('θ (K)')
    ax[0].set_title('Mission (%d s per step of mission.py), T_a = %g °C' % (setup['stretch'], setup['TaMis']))
    ax[0].set_ylim(-30, None)
    ax[0].legend(fontsize=7, ncol=3, loc='lower center')
    ax[1].axhline(0, color='k', lw=0.5)
    ax[1].set_xlabel('t (s)')
    ax[1].set_ylabel('error of θ (K)')
    ax[1].set_title('Error over time')
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/jouleBenchmark_mission.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('Mission figure saved: %s' % out)
    print('Total run time %.0f s' % (time.time() - tStart))


#######################################################################################################################
# Start
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
