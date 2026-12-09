#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 5.2 (PINN)
# File:         q52_pinnBasics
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
Answers to the questions at the end of subchapter 5.2 of the learning log (PINN, script pinnBasics.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks," Journal of Computational
    Physics, vol. 378, pp. 686-707, 2019.
[2] I. E. Lagaris, A. Likas and D. I. Fotiadis, "Artificial neural networks for solving ordinary and partial
    differential equations," IEEE Transactions on Neural Networks, vol. 9, no. 5, pp. 987-1000, 1998.

V1.0: 09.12.2026, Pascal Schirmer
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
    head('Q1 (short answer): initial condition by construction, boundary condition as a loss')
    print('u = η N(ξ, η) is zero at η = 0 for any weights, so the initial condition holds exactly and needs no loss')
    print('term [Lagaris 1998]. The zero-flux condition u_ξ = 0 at ξ = 0 and 1 is not built in; it is a soft')
    print('penalty and holds only approximately (boundary loss 3e-6 after training).')

    head('Q2 (multiple choice): derivatives needed by the residual r = u_η − a u_ξξ + b u − c g')
    print('With u = η N: u_η = N + η N_η and u_ξξ = η N_ξξ, so r needs N, N_η and N_ξξ  ->  answer (c).')
    print('N_ξ is needed only for the boundary loss.')

    head('Q3 (calculation): scaled coefficients of the line cut')
    kappa, L, tEnd, tauC = 1.166e-4, 0.128, 60 * 34.4e-3, 20 * 34.4e-3
    a, b = kappa * tEnd / L ** 2, tEnd / tauC
    print('a = κ t_end / L² = %.3e x %.3f / %.3f² = %.4f' % (kappa, tEnd, L, a))
    print('b = t_end / τ_c = %.3f / %.3f = %.2f' % (tEnd, tauC, b))
    print('diffusion length over t_end: sqrt(a) L = %.1f mm, i.e. the heat spreads little compared with L' % (np.sqrt(a) * L * 1e3))

    head('Q4 (calculation): heat transfer coefficient from the estimated b')
    rhoCd = 8933 * 385 * 1e-3
    for bb in [3.0, 3.015]:
        print('b = %.3f: h = b ρ c d / t_end = %.3f x %.1f / %.3f = %.0f W/(m²K)' % (bb, bb, rhoCd, tEnd, bb * rhoCd / tEnd))
    print('relative error of the estimate: %.1f %%' % (100 * (3.015 / 3.0 - 1)))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
