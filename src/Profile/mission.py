#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Common mission profile and unified result figure for all models
# File:         mission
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
Common test of all learning scripts: one mission profile of the losses P(t) on the reference plate (copper spreader
on a cold plate, Δx = 4 mm, Δt = 34.4 ms, Fo = 0.25, β = 0.05) and fixed loss layouts for the 1D line cut and the 2D
plane. Every script runs its trained models on this mission and reports the result in the same form:

    0D:  normalised mean temperature rise y(t) = θ̄(t) / θ̄_ss(P = 1) over time; for the area mean of the plate this is
         exactly the RC element of the 0D scripts, y_{k+1} = a y_k + (1 − a) P_k, a = exp(−β)
    1D:  in addition the error map θ̂ − θ over position x and time t
    2D:  in addition the error field θ̂ − θ over the plane at the same instant t* = 100 steps (3.44 s)

The results are stored in mission/<script>.npz for missionCompare.py. Run this file to plot the mission profile and
the layouts (missionProfile.png).

Inputs:     none
Outputs:    missionProfile.png next to this file (when run)

References:
[1] JEDEC Solid State Technology Association, "Transient dual interface test method for the measurement of the
    thermal resistance junction-to-case of semiconductor devices with heat flow through a single path," JESD51-14,
    2010.

V1.0: 09.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import os
import numpy as np
import matplotlib.pyplot as plt

#######################################################################################################################
# Constants of the mission
#######################################################################################################################
T = 200                             # steps of the mission (6.9 s) (-)
DT = 34.4e-3                        # time step of the reference plate (s)
DX = 4.0                            # cell size of the reference plate (mm)
BETA = 0.05                         # cooling per step, τ_c = 20 steps (-)
TSTAR = 100                         # instant of the 2D error fields (steps) (-)
# levels of P (per unit) and their start steps; between two levels a linear ramp of RAMP steps
LEVELS = [(0, 1.0), (45, 0.3), (80, 0.8), (130, 0.0), (160, 0.6)]
RAMP = 5
# 1D layout: Gaussian hot spots (centre as fraction of the length, σ in mm, weight)
SPOTS = [(0.25, 12.0, 1.0), (0.70, 8.0, 0.7)]
# 2D layout: rectangular chips (y0, y1, x0, x1 as fractions of the side, weight)
CHIPS = [(0.25, 0.50, 0.20, 0.40, 1.0), (0.50, 0.75, 0.55, 0.80, 0.7)]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mission')
COLS = ['#1f3b73', '#b3261e', '#7a9cc6', '#2e7d32', '#e08a00']


#######################################################################################################################
# Mission and layouts
#######################################################################################################################
def profile():
    """
    The mission profile P_k (per unit), constant during step k; ramps of RAMP steps between the levels.
    Inputs:     none
    Outputs:    1) P:       losses per step (T)
    """
    P = np.zeros(T)
    for i, (k0, lev) in enumerate(LEVELS):
        k1 = LEVELS[i + 1][0] if i + 1 < len(LEVELS) else T
        prev = LEVELS[i - 1][1] if i > 0 else 0.0
        for k in range(k0, k1):
            P[k] = prev + (lev - prev) * min(1.0, (k - k0 + 1) / RAMP)

    return P


def ref0D(P, beta=BETA):
    """
    Exact normalised mean rise of the plate (RC element, zero-order hold), y_0 = 0, y_{k+1} = a y_k + (1 − a) P_k.
    Inputs:     1) P:       losses per step (T)
                2) beta:    cooling per step (-)
    Outputs:    1) y:       normalised rise at the step boundaries (T + 1)
    """
    a = np.exp(-beta)
    y = np.zeros(len(P) + 1)
    for k in range(len(P)):
        y[k + 1] = a * y[k] + (1.0 - a) * P[k]

    return y


def shape1D(N):
    """
    Loss shape of the 1D line cut (peak about 1), hot spots at fixed fractions of the length.
    Inputs:     1) N:       cells (-)
    Outputs:    1) g:       shape per cell (N)
    """
    x = (np.arange(N) + 0.5) / N
    g = np.zeros(N)
    for c, sig, w in SPOTS:
        g += w * np.exp(-0.5 * ((x - c) * N * DX / sig) ** 2)

    return g


def shape2D(Ny, Nx):
    """
    Loss shape of the 2D plate: rectangular chips at fixed fractions of the sides.
    Inputs:     1) Ny, Nx:  cells (-)
    Outputs:    1) g:       shape per cell (Ny x Nx)
    """
    g = np.zeros((Ny, Nx))
    for y0, y1, x0, x1, w in CHIPS:
        g[int(round(y0 * Ny)):int(round(y1 * Ny)), int(round(x0 * Nx)):int(round(x1 * Nx))] += w

    return g


def thSS(g, sMax, beta=BETA):
    """
    Steady mean rise of the plate for P = 1: θ̄_ss = mean(s) / β (K).
    Inputs:     1) g:       loss shape
                2) sMax:    heating per step at shape 1 (K)
                3) beta:    cooling per step (-)
    Outputs:    1) mean rise (K)
    """
    return float(np.mean(g) * sMax / beta)


def lapN(N):
    """
    1D Laplacian of N cells with insulated ends (ghost cell = mirror of the end cell).
    Inputs:     1) N:       cells (-)
    Outputs:    1) L:       (N x N)
    """
    L = -2.0 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)
    L[0, 0] = L[-1, -1] = -1.0

    return L


def field1D(N, sMax, Fo=0.25, beta=BETA):
    """
    Mission on the 1D line cut: heating per step and the exact temperature (FV operator, zero-order hold).
    Inputs:     1) N:       cells (-)
                2) sMax:    heating per step at shape 1 (K)
                3) Fo, beta: Fourier number and cooling per step (-)
    Outputs:    1) S:       heating (1 x T x N, K)
                2) TH:      exact temperature rise θ_0 ... θ_T (1 x (T+1) x N, K)
    """
    S = (profile()[:, None] * sMax * shape1D(N)[None, :])[None]
    lam, V = np.linalg.eigh(Fo * lapN(N) - beta * np.eye(N))
    E, F = np.exp(lam), (np.exp(lam) - 1.0) / lam
    th, TH = np.zeros(N), np.zeros((1, T + 1, N))
    for k in range(T):
        th = E * th + F * (V.T @ S[0, k])
        TH[0, k + 1] = V @ th

    return S, TH


def field2D(Ny, Nx, sMax, Fo=0.25, beta=BETA):
    """
    Mission on the 2D plate: heating per step and the exact temperature (separable modes, zero-order hold).
    Inputs:     1) Ny, Nx:  cells (-)
                2) sMax:    heating per step at shape 1 (K)
                3) Fo, beta: Fourier number and cooling per step (-)
    Outputs:    1) S:       heating (1 x T x Ny x Nx, K)
                2) TH:      exact temperature rise (1 x (T+1) x Ny x Nx, K)
    """
    g = shape2D(Ny, Nx)
    S = (profile()[:, None, None] * sMax * g[None])[None]
    my, Vy = np.linalg.eigh(lapN(Ny))
    mx, Vx = np.linalg.eigh(lapN(Nx))
    lam = Fo * (my[:, None] + mx[None, :]) - beta
    E, F = np.exp(lam), (np.exp(lam) - 1.0) / lam
    th, TH = np.zeros((Ny, Nx)), np.zeros((1, T + 1, Ny, Nx))
    for k in range(T):
        th = E * th + F * (Vy.T @ S[0, k] @ Vx)
        TH[0, k + 1] = Vy @ th @ Vx.T

    return S, TH


def mean0D(TH, S):
    """
    Normalised mean rise of a field sequence: θ̄(t) / θ̄_ss(P = 1).
    Inputs:     1) TH:      fields (T+1 x ...)
                2) S:       mission heating (T x ...), gives θ̄_ss = mean(s at P = 1) / β
    Outputs:    1) y:       (T+1)
    """
    ss = np.mean(S[int(np.argmax(profile()))]) / np.max(profile()) / BETA

    return TH.reshape(TH.shape[0], -1).mean(axis=1) / ss


#######################################################################################################################
# Result storage and unified figure
#######################################################################################################################
def save(name, **data):
    """
    Stores the mission results of one script in mission/<name>.npz.
    Inputs:     1) name:    script name
                2) data:    arrays (y0D: dict label -> normalised mean, ...)
    Outputs:    none
    """
    os.makedirs(OUT, exist_ok=True)
    flat = {}
    for k, v in data.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat['%s|%s' % (k, kk)] = np.asarray(vv)
        else:
            flat[k] = np.asarray(v)
    np.savez(os.path.join(OUT, name + '.npz'), **flat)


def report(y0, preds):
    """
    Prints the RMSE and max. error of the normalised mean rise of every model.
    Inputs:     1) y0:      reference (T + 1)
                2) preds:   dict label -> prediction (T + 1)
    Outputs:    none
    """
    for lab, y in preds.items():
        e = y - y0
        print('%-32s 0D (normalised mean) RMSE %.4f, max. error %.4f' % (lab, np.sqrt(np.mean(e ** 2)), np.abs(e).max()))


def figure(name, P, y0, preds, ylabel='normalised mean rise (-)', fields=None, kind=None, extent=None):
    """
    Unified result figure: (1) mission and 0D output over time, (2) 0D error over time, (3...) error map x × t (1D)
    or reference and error fields at t* (2D), one panel per model.
    Inputs:     1) name:    script name (file <name>_mission.png)
                2) P:       mission (T)
                3) y0:      reference 0D output (T + 1)
                4) preds:   dict label -> 0D prediction (T + 1)
                5) ylabel:  label of the 0D output
                6) fields:  dict label -> error field: (T+1 x N) for 1D, (Ny x Nx) for 2D; for 2D the key 'reference'
                            holds the exact field at t*
                7) kind:    None, '1D' or '2D'
                8) extent:  physical size (mm): L for 1D, (Ly, Lx) for 2D
    Outputs:    none (figure saved)
    """
    nF = 0 if fields is None else len(fields)
    fig, ax = plt.subplots(1, 2 + nF, figsize=(5 * (2 + nF), 4))
    t = np.arange(T + 1) * DT
    ax[0].step(np.arange(T) * DT, P, where='post', color='grey', alpha=0.5, label='mission P (per unit)')
    ax[0].plot(t, y0, color='#c9d3dd', lw=4, label='exact')
    for i, (lab, y) in enumerate(preds.items()):
        ax[0].plot(t, y, '--', color=COLS[i % 5], lw=1.3, label=lab)
        ax[1].plot(t, y - y0, color=COLS[i % 5], lw=1.3, label=lab)
    ax[0].set_xlabel('t (s)')
    ax[0].set_ylabel(ylabel)
    ax[0].set_title('Mission: 0D output over time')
    ax[0].legend(fontsize=7)
    ax[1].axhline(0, color='k', lw=0.5)
    ax[1].set_xlabel('t (s)')
    ax[1].set_ylabel('error of the 0D output (-)')
    ax[1].set_title('0D error over time')
    ax[1].legend(fontsize=7)
    if fields:
        errs = [v for k, v in fields.items() if k != 'reference']
        vm = max(np.abs(e).max() for e in errs) if errs else 1.0
        for i, (lab, F) in enumerate(fields.items()):
            a = ax[2 + i]
            if kind == '1D':
                im = a.pcolormesh(np.linspace(0, extent, F.shape[1] + 1), np.arange(F.shape[0] + 1) * DT, F,
                                  cmap='RdBu_r', vmin=-vm, vmax=vm, shading='flat')
                a.set_xlabel('x (mm)')
                a.set_ylabel('t (s)')
                a.set_title('Error (prediction − exact): %s' % lab, fontsize=10)
                fig.colorbar(im, ax=a, label='K')
            else:
                ref = lab == 'reference'
                im = a.imshow(F, origin='lower', extent=[0, extent[1], 0, extent[0]],
                              cmap='Blues' if ref else 'RdBu_r', vmin=None if ref else -vm, vmax=None if ref else vm)
                a.set_xlabel('x (mm)')
                a.set_ylabel('y (mm)')
                a.set_title(('Exact θ at t* = %.2f s' if ref else 'Error at t* = %.2f s: ' + lab) % (TSTAR * DT),
                            fontsize=10)
                fig.colorbar(im, ax=a, label='K')
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/' + name + '_mission.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('Mission figure saved: %s' % out)


#######################################################################################################################
# Main: plot the mission and the layouts
#######################################################################################################################
if __name__ == '__main__':
    P = profile()
    y = ref0D(P)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), gridspec_kw={'width_ratios': [1.6, 1, 1]})
    ax[0].step(np.arange(T) * DT, P, where='post', color='grey', label='mission P(t) (per unit)')
    ax[0].plot(np.arange(T + 1) * DT, y, color='#1f3b73', lw=2, label='normalised mean rise (RC, τ_c = 0.69 s)')
    ax[0].axvline(TSTAR * DT, color='k', lw=0.5, ls=':')
    ax[0].set_xlabel('t (s), dotted: t* of the 2D error fields')
    ax[0].set_ylabel('(-)')
    ax[0].set_title('Mission profile, %d steps = %.1f s' % (T, T * DT))
    ax[0].legend(fontsize=8)
    for N in [32, 64]:
        ax[1].plot((np.arange(N) + 0.5) * DX, shape1D(N), 'o-' if N == 32 else '-', ms=3,
                   color='#1f3b73' if N == 32 else '#7a9cc6',
                   label='N = %d (%d mm)' % (N, N * DX))
    ax[1].set_xlabel('x (mm)')
    ax[1].set_ylabel('loss shape (-)')
    ax[1].set_title('1D layout: two hot spots')
    ax[1].legend(fontsize=8)
    im = ax[2].imshow(shape2D(32, 32), origin='lower', extent=[0, 128, 0, 128], cmap='Blues')
    ax[2].set_xlabel('x (mm)')
    ax[2].set_ylabel('y (mm)')
    ax[2].set_title('2D layout: two chips (32 x 32)')
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/missionProfile.png'), dpi=150)
    print('P: %s ... ; y(T) = %.3f, max y = %.3f' % (np.array2string(P[:8], precision=2), y[-1], y.max()))
