#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 4.6 (ConvLSTM, 1D)
# File:         q46_convLstm1D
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
Answers to the questions at the end of subchapter 4.6 of the learning log (ConvLSTM, 1D, script convLstm1D.py). Short-answer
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
    head('Q1 (calculation): weights of a 1D ConvLSTM with read-out')
    H, Ci, K = 4, 1, 5
    n = 4 * H * (Ci + H) * K + 4 * H + H + 1
    print('4H (C_in + H) K + 4H + (H + 1) = %d + %d + %d = %d' % (4 * H * (Ci + H) * K, 4 * H, H + 1, n))

    head('Q2 (multiple choice): reach after n steps')
    print('Each step applies one K = 3 convolution to [x_t; h_(t-1)], so information moves at most one cell per step.')
    print('After n steps the output at cell i depends on the inputs of cells i-n ... i+n  ->  answer (c)')

    head('Q3 (short answer): pointwise LSTM (K = 1)')
    print('With K = 1 each cell has its own small LSTM and never sees its neighbours. It can learn the local heating')
    print('and cooling (an RC element per cell), but heat cannot flow from cell to cell, so the field stays inside')
    print('the hot spots instead of spreading.')

    head('Q4 (calculation): memory of BPTT')
    B, T, H, N = 8, 80, 8, 64
    by = 7 * B * T * H * N * 8
    print('7 arrays x B x T x H x N x 8 byte = 7 x %d x %d x %d x %d x 8 = %.1f MB' % (B, T, H, N, by / 1e6))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
