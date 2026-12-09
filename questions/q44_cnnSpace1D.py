#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.4 (CNN in space, 1D)
# File:         q44_cnnSpace1D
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
Answers to the questions at the end of subchapter 4.4 of the learning log (CNN in space, 1D, script cnnSpace1D.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] S. V. Patankar, Numerical Heat Transfer and Fluid Flow. Hemisphere, 1980.
[2] Y. LeCun, B. Boser, J. S. Denker et al., "Backpropagation applied to handwritten zip code recognition," Neural
    Computation, vol. 1, no. 4, pp. 541-551, 1989.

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
    head('Q1 (short answer): mirrored ghost cells')
    print('The ghost cell outside the end gets the value of the first cell, so the difference across the boundary')
    print('face is zero. The FV flux k A (θ_ghost - θ_1)/Δx is therefore zero: no heat leaves, the end is adiabatic.')

    head('Q2 (calculation): kernel of one explicit step and its moments')
    Fo, beta = 0.25, 0.05
    w = np.exp(-beta) * np.array([Fo, 1 - 2 * Fo, Fo])
    k = np.array([-1, 0, 1])
    print('w = e^(-β) [Fo, 1-2Fo, Fo] = %s' % np.array2string(w, precision=4))
    print('Σ w      = %.4f   (e^(-β)      = %.4f)' % (w.sum(), np.exp(-beta)))
    print('Σ k^2 w  = %.4f   (2Fo e^(-β)  = %.4f)' % ((k ** 2 * w).sum(), 2 * Fo * np.exp(-beta)))

    head('Q3 (calculation): accumulation of a one-step error in the rollout')
    eps, beta = 1e-3, 0.05
    q = np.exp(-beta)
    print('after n steps: e_n = ε (1 + q + ... + q^(n-1)) = ε (1 - q^n)/(1 - q), q = e^(-β) = %.4f' % q)
    for n in [1, 20, 100]:
        print('  n = %3d: %.4f K' % (n, eps * (1 - q ** n) / (1 - q)))
    print('limit n -> ∞: ε/(1 - q) = %.4f K (%.1f times the one-step error)' % (eps / (1 - q), 1 / (1 - q)))

    head('Q4 (multiple choice): parameters of a 1D convolution layer')
    Ci, Co, K = 2, 8, 5
    print('C_out x C_in x K + C_out = %d x %d x %d + %d = %d  ->  answer (c)' % (Co, Ci, K, Co, Co * Ci * K + Co))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
