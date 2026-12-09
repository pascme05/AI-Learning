#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.1 (feedforward DNN)
# File:         q41_dnnBasics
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
Answers to the questions at the end of subchapter 4.1 of the learning log (feedforward DNN, script dnnBasics.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors," Nature,
    vol. 323, pp. 533-536, 1986.
[2] I. Goodfellow, Y. Bengio and A. Courville, Deep Learning. MIT Press, 2016.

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
    head('Q1 (short answer): memory of a window MLP')
    print('The MLP only sees the last W inputs; everything older is cut off, so its memory ends after W steps (an FIR')
    print('filter). The RC element integrates all past inputs with the weight a^k (an IIR filter). W must be long')
    print('enough that the lost share a^(W-1) is negligible, i.e. a few time constants τ (W ≈ 3-5 τ).')

    head('Q2 (multiple choice): parameters of a 10 -> 32 -> 1 MLP')
    W, Hn = 10, 32
    n1, n2 = W * Hn + Hn, Hn * 1 + 1
    print('hidden layer: %d x %d weights + %d biases = %d' % (W, Hn, Hn, n1))
    print('output layer: %d x 1 weights + 1 bias     = %d' % (Hn, n2))
    print('total = %d  ->  answer (b); (a) 352 forgets the output layer' % (n1 + n2))

    head('Q3 (calculation): window length for a lost share below 1 %')
    tau = 20.0
    a = np.exp(-1.0 / tau)
    Wmin = 1 + int(np.ceil(np.log(0.01) / np.log(a)))
    print('a = exp(-1/τ) = %.5f' % a)
    print('a^(W-1) < 0.01  ->  W - 1 > ln(0.01)/ln(a) = τ ln(100) = %.2f  ->  W = %d samples'
          % (np.log(0.01) / np.log(a), Wmin))
    print('check: a^%d = %.5f (W = %d), a^%d = %.5f (W = %d)' % (Wmin - 2, a ** (Wmin - 2), Wmin - 1, Wmin - 1,
                                                                 a ** (Wmin - 1), Wmin))

    head('Q4 (calculation): one gradient-descent step')
    w, x, y, eta = 0.5, 2.0, 3.0, 0.1
    yh = w * x
    g = 2.0 * (yh - y) * x
    print('ŷ = w x = %.2f, L = (ŷ - y)^2 = %.2f' % (yh, (yh - y) ** 2))
    print('∂L/∂w = 2 (ŷ - y) x = %.2f' % g)
    print('w_new = w - η ∂L/∂w = %.2f (loss after the step: %.4f)' % (w - eta * g, ((w - eta * g) * x - y) ** 2))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
