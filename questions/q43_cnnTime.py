#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.3 (CNN in time)
# File:         q43_cnnTime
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
Answers to the questions at the end of subchapter 4.3 of the learning log (CNN in time, script cnnTime.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] A. Waibel, T. Hanazawa, G. Hinton, K. Shikano and K. J. Lang, "Phoneme recognition using time-delay neural
    networks," IEEE Trans. Acoustics, Speech, and Signal Processing, vol. 37, no. 3, pp. 328-339, 1989.
[2] F. Yu and V. Koltun, "Multi-scale context aggregation by dilated convolutions," Proc. ICLR, 2016.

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
    head('Q1 (short answer): causal convolution')
    print('Causal: the output at step n only uses inputs at steps <= n (padding on the left only). Without it the')
    print('network would use future losses to predict the present temperature: it looks good in training but cannot')
    print('run online, because the future is not known at prediction time.')

    head('Q2 (calculation): receptive field of a dilated TCN')
    K, L = 3, 6
    R = 1 + (K - 1) * (2 ** L - 1)
    print('dilations 1, 2, ..., 2^(L-1) = %s' % [2 ** l for l in range(L)])
    print('R = 1 + (K-1)(2^L - 1) = 1 + %d x %d = %d steps' % (K - 1, 2 ** L - 1, R))
    K2, target = 2, 60
    L2 = 1
    while 1 + (K2 - 1) * (2 ** L2 - 1) < target:
        L2 += 1
    print('K = 2, 3τ = %d steps: smallest L with 2^L >= %d is L = %d (R = %d)' % (target, target, L2, 2 ** L2))

    head('Q3 (multiple choice): FIR vs. IIR on the RC element')
    tau, R = 20.0, 64
    print('Impulse response of the RC element: h_k = (1-a) R a^k; the part beyond R steps has the weight a^R.')
    print('a^R = exp(-R/τ), e.g. R = %d: %.4f  ->  answer (b)' % (R, np.exp(-R / tau)))
    print('(a) wrong: a finite window can never be exact; (c) wrong: the LSTM is recursive, it has no fixed window;')
    print('(d) wrong: dilation changes the reach of a layer, not its number of weights.')

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
