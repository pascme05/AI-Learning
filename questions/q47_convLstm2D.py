#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.7 (ConvLSTM, 2D)
# File:         q47_convLstm2D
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
Answers to the questions at the end of subchapter 4.7 of the learning log (ConvLSTM, 2D, script convLstm2D.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] X. Shi, Z. Chen, H. Wang, D.-Y. Yeung, W.-K. Wong and W.-C. Woo, "Convolutional LSTM network: A machine learning
    approach for precipitation nowcasting," Advances in Neural Information Processing Systems, vol. 28, pp. 802-810,
    2015.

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
    head('Q1 (calculation): weights and state of a 2D ConvLSTM on a 64 x 64 plate')
    H, Ci, K, N = 16, 1, 3, 64
    n = 4 * H * (Ci + H) * K ** 2 + 4 * H + H + 1
    print('weights: 4H (C_in + H) K^2 + 4H + (H + 1) = %d + %d + %d = %d' % (4 * H * (Ci + H) * K ** 2, 4 * H,
                                                                          H + 1, n))
    print('state:   2 H N^2 = 2 x %d x %d = %d numbers' % (H, N * N, 2 * H * N * N))

    head('Q2 (calculation): diffusion length vs. reach of the recurrence')
    Fo, n = 0.25, 20
    ell = np.sqrt(4 * Fo * n)
    print('diffusion length after n steps: sqrt(4 Fo n) = sqrt(4 x %.2f x %d) = %.1f cells' % (Fo, n, ell))
    for K in [3, 5]:
        print('K = %d: reach (K-1)/2 = %d cell(s) per step  ->  at least %d steps' % (K, (K - 1) // 2,
                                                                                   int(np.ceil(ell / ((K - 1) // 2)))))

    head('Q3 (calculation): memory of BPTT on a large plate')
    B, T, H, N = 8, 200, 16, 256
    by = 7 * B * T * H * N * N * 8
    print('7 x B x T x H x N^2 x 8 byte = 7 x %d x %d x %d x %d x 8 = %.1f GB' % (B, T, H, N * N, by / 1e9))
    print('Hence: shorter sequences (truncated BPTT), smaller batches, float32, or checkpointing.')

    head('Q4 (multiple choice): reducing the drift')
    print('Answer (b): measured temperatures as extra input channels correct the state during the run (the model is')
    print('then an observer, not only a simulator). (a), (c) and (d) can lower the training error, but the model')
    print('still integrates its own errors without any correction.')

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
