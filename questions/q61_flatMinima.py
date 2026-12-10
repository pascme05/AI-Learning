#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.1 (flat minima and sharpness-aware minimisation)
# File:         q61_flatMinima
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
Answers to the questions at the end of subchapter 6.1 of the learning log (flat minima and SAM, script flatMinima.py).
Short-answer and multiple-choice questions are answered in text; calculation questions are computed step by step, so
that every intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] L. Dinh, R. Pascanu, S. Bengio and Y. Bengio, "Sharp minima can generalize for deep nets," Proc. ICML, 2017.
[2] J. M. Cohen, S. Kaur, Y. Li, J. Z. Kolter and A. Talwalkar, "Gradient descent on neural networks typically occurs
    at the edge of stability," Proc. ICLR, 2021.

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
    head('Q1 (short answer): training RMSE 0.029 K with label noise 0.030 K')
    N, nW = 400, 2401
    print('A model that has learned the true function exactly leaves the noise as residual: the expected training')
    print('RMSE is σ = 0.030 K (the noise is not predictable from the inputs). Any value below σ means that part of')
    print('the noise has been fitted. With %d weights and only %d samples the network can do this; the clean' % (nW, N))
    print('test error (0.053 K) is then larger than for SAM, which stops at 0.034 K, close to σ.')

    head('Q2 (multiple choice): rescaling of a ReLU network')
    print('ReLU(αz) = α ReLU(z) for α > 0, so W2 ReLU(W1 x) = (W2/α) ReLU(α W1 x): the function is unchanged by (a)')
    print('and (b). The loss is a quadratic function of W2 for fixed W1; its curvature with respect to W2 scales with')
    print('the square of the hidden activations. In (b) the activations shrink by 1/α, the curvature by 1/α²; in (a)')
    print('they grow by α and the curvature with respect to W2 grows by α². Answer (a). The same function can be made')
    print('arbitrarily sharp or flat [1].')
    a = 3.0
    rng = np.random.default_rng(0)
    W1, x = rng.normal(size=(4, 3)), rng.normal(size=(3, 50))
    hA = np.maximum(W1 @ x, 0)
    hB = np.maximum(a * W1 @ x, 0)
    print('Check, α = %.0f: curvature 2 mean(h²) of the MSE in W2: %.3f -> %.3f (ratio %.1f = α²)'
          % (a, 2 * np.mean(hA ** 2), 2 * np.mean(hB ** 2), np.mean(hB ** 2) / np.mean(hA ** 2)))

    head('Q3 (calculation): stability limit of GD and of the explicit heat-conduction step')
    for eta in [0.1, 0.02]:
        print('η = %.2f: GD stable for λ_max < 2/η = %.0f' % (eta, 2 / eta))
    kappa, dx = 1.166e-4, 4e-3
    lam = 4 * kappa / dx ** 2
    dtMax = 2 / lam
    print('Heat equation θ\' = κ ∇²θ on a 1D grid: eigenvalues of −κ∇²_h up to λ_max = 4κ/Δx² = %.1f 1/s' % lam)
    print('Explicit Euler (= GD on the energy ½ θᵀ(−κ∇²_h)θ with η = Δt) is stable for Δt < 2/λ_max = Δx²/(2κ)')
    print('= %.1f ms, i.e. Fo = κΔt/Δx² < 1/2. The reference plate uses Δt = 34.4 ms, Fo = 0.25: half the limit.'
          % (dtMax * 1e3))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
