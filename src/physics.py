#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Feedforward Deep Neural Network (DNN, multilayer perceptron) on time series
# File:         auxilary.py
# Date:         08.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.2
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
This file contains the physics of the AI-Learning project and the data generation.
"""

#######################################################################################################################
# Imports
#######################################################################################################################
import numpy as np


#######################################################################################################################
# Physics: 0D first-order thermal lag (one Foster RC element)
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


#######################################################################################################################
# Physics: 1D conductor (FV network) and exact one-step operator
#######################################################################################################################
def fvOperator(N, Fo, beta):
    """
    This function builds the FV operator of the 1D conductor and its exact zero-order-hold step.
    Inputs:     1) N:       number of cells (-)
                2) Fo:      Fourier number per step (-)
                3) beta:    cooling per step (-)
    Outputs:    1) Phi:     one-step transition matrix exp(M) (N x N)
                2) Psi:     one-step source matrix M⁻¹(Φ − I) (N x N)
    """
    L = -2.0 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)
    L[0, 0] = L[-1, -1] = -1.0                                      # zero flux: ghost cell = mirror of the end cell
    M = Fo * L - beta * np.eye(N)                                   # symmetric, negative definite
    lam, V = np.linalg.eigh(M)
    Phi = V @ np.diag(np.exp(lam)) @ V.T
    Psi = V @ np.diag((np.exp(lam) - 1.0) / lam) @ V.T

    return Phi, Psi


def genField(nTraj, T, N, setup, rng):
    """
    This function generates random heating fields s (sum of 1-3 Gaussian hot spots, switched every 10-40 steps) and
    the exact temperature fields θ of the conductor (θ_0 = 0).
    Inputs:     1) nTraj, T, N: trajectories, steps, cells (-)
                2) setup:       settings
                3) rng:         numpy random generator
    Outputs:    1) S:           heating per step (nTraj x T x N, K)
                2) TH:          temperature rise (nTraj x (T+1) x N, K)
    """
    Phi, Psi = fvOperator(N, setup['Fo'], setup['beta'])
    x = np.arange(N)
    S = np.zeros((nTraj, T, N))
    TH = np.zeros((nTraj, T + 1, N))
    for b in range(nTraj):
        t = 0
        while t < T:
            n = rng.integers(10, 40)
            s = np.zeros(N)
            for _ in range(rng.integers(1, 4)):                     # 1-3 hot spots
                c, w = rng.uniform(0, N), rng.uniform(1.5, 5.0)
                s += rng.uniform(0, setup['sMax']) * np.exp(-0.5 * ((x - c) / w) ** 2)
            S[b, t:t + n] = s
            t += n
        for t in range(T):
            TH[b, t + 1] = Phi @ TH[b, t] + Psi @ S[b, t]

    return S, TH


#######################################################################################################################
# Physics: plate (2D FV network), exact simulation in the eigenbasis
#######################################################################################################################
def lap1D(N):
    """
    FV Laplacian of a 1D row of N cells with zero flux at both ends.
    Inputs:     1) N:   cells (-)
    Outputs:    1) L:   Laplacian (N x N)
    """
    L = -2.0 * np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)
    L[0, 0] = L[-1, -1] = -1.0

    return L


def genPlate(nTraj, T, Ny, Nx, setup, rng):
    """
    This function generates random chip losses (1-4 rectangles of 2-6 cells per side, switched every 10-40 steps)
    and the exact temperature fields of the plate (θ_0 = 0), simulated in the eigenbasis of the 1D Laplacians.
    Inputs:     1) nTraj, T:    trajectories, steps (-)
                2) Ny, Nx:      cells in y and x (-)
                3) setup:       settings
                4) rng:         numpy random generator
    Outputs:    1) S:           heating per step (nTraj x T x Ny x Nx, K)
                2) TH:          temperature rise (nTraj x (T+1) x Ny x Nx, K)
    """
    my, Vy = np.linalg.eigh(lap1D(Ny))
    mx, Vx = np.linalg.eigh(lap1D(Nx))
    lam = setup['Fo'] * (my[:, None] + mx[None, :]) - setup['beta']
    E, F = np.exp(lam), (np.exp(lam) - 1.0) / lam
    S = np.zeros((nTraj, T, Ny, Nx))
    TH = np.zeros((nTraj, T + 1, Ny, Nx))
    for b in range(nTraj):
        t, th = 0, np.zeros((Ny, Nx))
        while t < T:
            n = rng.integers(10, 40)
            s = np.zeros((Ny, Nx))
            for _ in range(rng.integers(1, 5)):                     # 1-4 chips
                h, w = rng.integers(2, 7, 2)
                y0, x0 = rng.integers(0, Ny - h + 1), rng.integers(0, Nx - w + 1)
                s[y0:y0 + h, x0:x0 + w] += rng.uniform(0, setup['sMax'])
            sh = Vy.T @ s @ Vx
            for k in range(t, min(t + n, T)):
                S[b, k] = s
                th = E * th + F * sh                                # exact step of every mode
                TH[b, k + 1] = Vy @ th @ Vx.T
            t += n

    return S, TH


#######################################################################################################################
# Data: chips on the line cut and the exact steady state
#######################################################################################################################
def genChips(n, rng, setup):
    """
    Random loss profiles: 1-3 chips of 8-24 mm width with loss densities up to qMax.
    Inputs:     1) n:       number of profiles (-)
                2) rng:     numpy random generator
                3) setup:   settings
    Outputs:    1) chips:   list of lists of (x0, x1, q) per profile (m, m, W/m²)
    """
    out = []
    for _ in range(n):
        ch = []
        for _ in range(rng.integers(1, 4)):
            w = rng.uniform(0.008, 0.024)
            x0 = rng.uniform(0.0, setup['L'] - w)
            ch.append((x0, x0 + w, rng.uniform(0.2, 1.0) * setup['qMax']))
        out.append(ch)

    return out


def sample(chips, N, setup, nModes=3000):
    """
    This function samples the loss profiles as cell averages on a grid of N cells and evaluates the exact
    steady-state temperature at the cell centres (cosine series of -k d θ'' + h θ = q'', insulated ends).
    Inputs:     1) chips:   from genChips
                2) N:       number of cells (-)
                3) setup:   settings
                4) nModes:  modes of the exact series (-)
    Outputs:    1) Q:       loss density per cell, scaled by qMax (n x 1 x N)
                2) TH:      exact temperature rise at the cell centres (n x 1 x N, K)
    """
    L = setup['L']
    edges = np.linspace(0.0, L, N + 1)
    xc = 0.5 * (edges[1:] + edges[:-1])
    m = np.arange(1, nModes)
    km = m * np.pi / L
    cosM = np.cos(np.outer(xc, km))
    G = 1.0 / (setup['h'] + setup['k'] * setup['d'] * km ** 2)     # transfer function per mode (K m²/W)
    Q, TH = np.zeros((len(chips), 1, N)), np.zeros((len(chips), 1, N))
    for i, ch in enumerate(chips):
        for x0, x1, q in ch:
            ov = np.clip(np.minimum(edges[1:], x1) - np.maximum(edges[:-1], x0), 0.0, None)
            Q[i, 0] += q * ov / (edges[1] - edges[0]) / setup['qMax']
            qm = 2.0 * q / (m * np.pi) * (np.sin(km * x1) - np.sin(km * x0))
            TH[i, 0] += q * (x1 - x0) / L / setup['h'] + cosM @ (G * qm)

    return Q, TH


def cosBasis(N, M):
    """
    Cosine transform of a grid of N cells (DCT-II, cell centres) restricted to the first M modes, and its inverse.
    Inputs:     1) N, M:    cells and modes (-)
    Outputs:    1) C:       forward transform (M x N), coefficient a_m = mean of v cos(mπx/L)
                2) Ci:      inverse (N x M), v = a_0 + 2 Σ a_m cos(mπx/L)
    """
    x = (np.arange(N) + 0.5) / N
    cs = np.cos(np.pi * np.outer(np.arange(M), x))

    return cs / N, cs.T * np.where(np.arange(M) == 0, 1.0, 2.0)[None, :]
