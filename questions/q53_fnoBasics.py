#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 5.3 (Fourier neural operator)
# File:         q53_fnoBasics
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
Answers to the questions at the end of subchapter 5.3 of the learning log (Fourier neural operator, script fnoBasics.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] Z. Li et al., "Fourier neural operator for parametric partial differential equations," Proc. ICLR, 2021.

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
    head('Q1 (short answer): why the FNO transfers to other grids and the CNN does not')
    print('The FNO weights R act on cosine modes of the physical line (wavelength 2L/m), which are the same on every')
    print('grid; only the transform matrices change with N. The CNN weights act on neighbouring cells: on a 1 mm grid')
    print('a 7-cell kernel covers 7 mm instead of 28 mm and the learned stencil no longer matches the physics.')

    head('Q2 (multiple choice): parameters of one Fourier layer, w = 16, M = 16 (R, W, b)')
    w, M = 16, 16
    print('R: w² M = %d, W: w² = %d, b: w = %d  ->  %d, answer (c)' % (w * w * M, w * w, w, w * w * M + w * w + w))

    head('Q3 (calculation): transfer function of the line cut')
    h, k, d, L = 5000.0, 401.0, 1e-3, 0.256
    for m in [0, 9]:
        km = m * np.pi / L
        G = 1.0 / (h + k * d * km ** 2)
        print('m = %d: k d (mπ/L)² = %.0f W/(m²K), G_m = 1/(h + k d (mπ/L)²) = %.3e K m²/W (%.2f of G_0)'
              % (m, k * d * km ** 2, G, G * h))
    print('spreading length λ = sqrt(k d / h) = %.1f mm; G halves at m = L/(π λ) = %.1f' % (np.sqrt(k * d / h) * 1e3,
                                                                                           L / (np.pi * np.sqrt(k * d / h))))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
