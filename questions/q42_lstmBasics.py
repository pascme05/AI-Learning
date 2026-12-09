#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.2 (LSTM)
# File:         q42_lstmBasics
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
Answers to the questions at the end of subchapter 4.2 of the learning log (LSTM, script lstmBasics.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.
[2] F. A. Gers, J. Schmidhuber and F. Cummins, "Learning to forget: Continual prediction with LSTM," Neural
    Computation, vol. 12, no. 10, pp. 2451-2471, 2000.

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
    head('Q1 (short answer): why the gradient survives along the cell state')
    print('In a plain RNN the gradient is multiplied in every step by W^T diag(tanh\') and shrinks (or grows)')
    print('geometrically. Along the LSTM cell state the step Jacobian is only diag(f_t): the update c_t = f c + i g is')
    print('additive, so with f close to 1 the error passes many steps almost unchanged (constant error carousel).')

    head('Q2 (multiple choice): parameters of an LSTM layer, input 1, H = 8, no read-out')
    Cin, H = 1, 8
    n = 4 * H * (Cin + H) + 4 * H
    print('4 gates x H x (Cin + H) weights + 4H biases = 4*%d*%d + %d = %d  ->  answer (b)' % (H, Cin + H, 4 * H, n))
    print('(c) 329 includes the linear read-out (8 + 1), (a) 288 forgets the biases')

    head('Q3 (calculation): forgetting with a constant forget gate')
    f = 0.95
    print('remaining after 20 steps: f^20 = %.3f' % f ** 20)
    n = int(np.ceil(np.log(0.01) / np.log(f)))
    print('below 1 %%: n > ln(0.01)/ln(f) = %.1f  ->  n = %d steps' % (np.log(0.01) / np.log(f), n))
    print('equivalent time constant τ = -1/ln(f) = %.1f steps (an RC element with a = f)' % (-1.0 / np.log(f)))

    head('Q4 (calculation): one step of a scalar LSTM cell')
    c0, f, i, g, o = 0.5, 0.9, 0.2, 0.8, 0.5
    c = f * c0 + i * g
    h = o * np.tanh(c)
    print('c_t = f c_(t-1) + i g = %.2f + %.2f = %.2f' % (f * c0, i * g, c))
    print('h_t = o tanh(c_t) = %.1f x %.4f = %.4f' % (o, np.tanh(c), h))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
