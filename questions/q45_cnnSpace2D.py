#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.5 (CNN in space, 2D)
# File:         q45_cnnSpace2D
# Date:         08.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Answers to the questions at the end of subchapter 4.5 of the learning log (CNN in space, 2D, script cnnSpace2D.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] T. L. Bergman, A. S. Lavine, F. P. Incropera and D. P. DeWitt, Fundamentals of Heat and Mass Transfer, 7th ed.
    Wiley, 2011 (properties of copper at 300 K: Table A.1).
[2] S. V. Patankar, Numerical Heat Transfer and Fluid Flow. Hemisphere, 1980.

V1.0: 08.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np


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
    head('Q1 (calculation): dense layer vs. convolution on a 32 x 32 field')
    N = 32 * 32
    nD = N * N + N
    nC = 3 * 3 + 1
    print('dense: N^2 weights + N biases = %d^2 + %d = %d' % (N, N, nD))
    print('3x3 convolution, 1 -> 1 channel: 9 + 1 = %d;  ratio %.0f' % (nC, nD / nC))

    head('Q2 (calculation): largest stable time step of the explicit 2D scheme (reference plate, Δx = 4 mm)')
    k, rho, c, dx = 401.0, 8933.0, 385.0, 4e-3
    kappa = k / (rho * c)
    dt = 0.25 * dx ** 2 / kappa
    print('κ = k/(ρ c) = %.3e m^2/s' % kappa)
    print('Fo = κ Δt/Δx^2 <= 1/4  ->  Δt <= Δx^2/(4κ) = %.2f ms' % (1e3 * dt))
    print('(in 1D the limit is Fo <= 1/2, i.e. twice as long: %.2f ms)' % (2e3 * dt))
    print('The reference plate uses Δt = 34.4 ms, i.e. Fo = 0.25, right at the explicit limit; the scripts use the')
    print('exact (matrix exponential) step, which is stable for any Δt.')

    head('Q3 (calculation): receptive field of stacked convolutions')
    for L, K in [(2, 5), (3, 3), (4, 5)]:
        print('L = %d layers of %dx%d: %d x %d cells' % (L, K, K, L * (K - 1) + 1, L * (K - 1) + 1))

    head('Q4 (short answer): transfer to a larger plate')
    print('The convolution applies the same small kernel at every cell, so its weights do not depend on the size of')
    print('the plate; the local law (conduction to the neighbours, loss to the heat sink) is the same everywhere.')
    print('The dense MLP has one weight per pair of cells: its input and output size are fixed to 32 x 32.')

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
