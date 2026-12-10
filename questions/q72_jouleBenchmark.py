#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 7.2 (benchmark: Joule heating, R(T))
# File:         q72_jouleBenchmark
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
Answers to the questions at the end of subchapter 7.2 of the learning log (benchmark, script jouleBenchmark.py).
Short-answer and multiple-choice questions are answered in text; calculation questions are computed step by step,
so that every intermediate number can be checked.

Inputs:     none; run from the repository root: python -m questions.q72_jouleBenchmark
Outputs:    console report

References:
[1] International Electrotechnical Commission, "IEC 60028: International standard of resistance for copper," 1925.
[2] L. Ljung, System Identification: Theory for the User, 2nd ed. Prentice Hall, 1999.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np

from src.BEN.jouleBenchmark import setup, simulate, steady, genData, pTrue, fitGrey


#######################################################################################################################
# Helpers
#######################################################################################################################
def head(txt):
    """
    This function prints a question header.
    Inputs:     1) txt:     question title
    Outputs:    none
    """
    print('\n' + '=' * 100)
    print(txt)
    print('=' * 100)


#######################################################################################################################
# Answers
#######################################################################################################################
def main():
    al, R0 = setup['alpha'], setup['R0']
    Rth = setup['Ra'] + setup['Rb']

    head('Q1 (calculation): runaway current, feedback gain and steady rise')
    iRun = 1.0 / np.sqrt(al * Rth * R0)
    print('i_run = 1 / sqrt(α R_th R_0) = 1 / sqrt(%.4f x %.1f x %.1f) = %.2f A' % (al, Rth, R0, iRun))
    for i in [8.0, 10.0, 12.0]:
        g = 1.0 / (1.0 - al * Rth * R0 * i ** 2)
        print('i = %4.1f A: α R_th R_0 i² = %.3f, gain %.2f; θ_ss(T_a = 20 °C) = %.1f K, θ_ss(T_a = 40 °C) = %.1f K'
              % (i, al * Rth * R0 * i ** 2, g, steady(i, 20.0, setup), steady(i, 40.0, setup)))
    print('Ratio of the gains 12 A / 8 A: %.2f: a model that keeps the gain of the training range underestimates'
          % ((1 - al * Rth * R0 * 64) / (1 - al * Rth * R0 * 144)))
    print('the steady rise at 12 A by this factor.')

    head('Q2 (calculation): memory of the slow element seen by the models')
    tb = setup['tauB']
    for name, L in [('MLP, hybrid', setup['W']), ('TCN, Transformer, linear filter', setup['Lrec'])]:
        out = np.exp(-L / tb)
        print('%-32s L = %4d: fraction of the slow step response outside the window exp(−L/τ_b) = %.4f'
              % (name, L, out))
    xb = setup['Rb'] * R0 * 64 / (1 - al * Rth * R0 * 64)
    print('Slow element at 8 A, T_a = 20 °C: x_b,ss = R_b P_ss = %.1f K; unseen by the MLP after a long load:'
          ' %.1f K, by the TCN: %.2f K' % (xb, xb * np.exp(-setup['W'] / tb), xb * np.exp(-setup['Lrec'] / tb)))
    print('The MLP must guess the state of the heat sink from 80 samples; the LSTM and the grey boxes carry it')
    print('in a state.')

    head('Q3 (multiple choice): why do the networks fail at 12 A while the grey box does not?')
    print('Answer (b): the training data never contain a feedback gain above 1.33 (8 A). A network learns a map that')
    print('is correct where it has seen data; at 12 A its inputs (i / iMax = 1.5) are outside the training range,')
    print('and nothing in its structure tells it that the losses rise with θ. The grey box contains the equation')
    print('P = R_0 (1 + α (T_a + θ − T_0)) i²; once α is fitted inside the range, the gain at 12 A follows from')
    print('the equation. (a) is wrong: the networks have thousands of parameters; (c) the noise is 0.2 K;')
    print('(d) the hybrid fails as well, although it has the linear grey box as input.')

    head('Q4 (short answer): why can R_0 and R_a not be fitted separately from temperatures alone?')
    rng = np.random.default_rng(5)
    I, Ta, th, _ = genData(2, 600, setup['iMax'], setup, rng)
    ka, ta, kb, tb, al0 = pTrue(setup)
    for c in [0.5, 2.0]:
        # R_0 scaled by c, R_a and R_b by 1/c: the products k_j = R_0 R_j and hence θ are unchanged
        th2 = simulate(I, Ta, ((c * R0) * (setup['Ra'] / c), ta, (c * R0) * (setup['Rb'] / c), tb, al0), setup)
        print('R_0 x %.1f and R_a, R_b / %.1f: max |Δθ| = %.1e K' % (c, c, np.abs(th2 - th).max()))
    print('θ depends only on the products k_j = R_0 R_j: any R_0 with R_j = k_j / R_0 gives the same temperatures.')
    print('The Jacobian of the 6 physical parameters has rank 5 [2]; R_0 needs an electrical measurement (u / i).')
    p, nIt = fitGrey(I, Ta, th, setup)
    print('Fit of the 5 identifiable parameters on 2 noise-free sequences: k_a %.4f, τ_a %.2f, k_b %.4f, τ_b %.1f,'
          ' α %.5f (%d iterations)' % (p + (nIt,)))


if __name__ == '__main__':
    main()
