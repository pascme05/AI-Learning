#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 5.1 (Transformer)
# File:         q51_transformer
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
Answers to the questions at the end of subchapter 5.1 of the learning log (Transformer, script
transformerBasics.py). Short-answer and multiple-choice questions are answered in text; calculation questions are
computed step by step, so that every intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser and I. Polosukhin, "Attention is
    all you need," Advances in Neural Information Processing Systems, vol. 30, pp. 5998-6008, 2017.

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
    head('Q1 (short answer): why the Transformer sees zero-loss tokens before t = 0')
    print('The softmax weights of one query sum to one, so attention returns a weighted MEAN of the values. The chip')
    print('temperature is a weighted SUM of past losses, theta_t = sum_k h_k P_(t-k). With a full window of tokens')
    print('(the padding P = 0 is the physical truth: the plate is at rest before t = 0), the normaliser of the')
    print('softmax is the same for every t and the mean is a scaled sum. Without it, the first token would get')
    print('weight 1 on P_0 and the network would predict a steady-state-like value at t = 0.')

    head('Q2 (multiple choice): parameters of one attention layer, d = 16, without the biases of W_q, W_k, W_v')
    d = 16
    n = 4 * d * d + d
    print('W_q, W_k, W_v, W_o: 4 d^2 = %d, plus the output bias b_o: %d  ->  %d, answer (c)' % (4 * d * d, d, n))
    print('The number of heads does not change it: H heads of size d/H share the same d x d matrices.')

    head('Q3 (calculation): attention of the last token, d_k = 2')
    q = np.array([1.0, 0.0])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    v = np.array([1.0, 2.0, 3.0])
    s = K @ q / np.sqrt(2)
    a = np.exp(s) / np.exp(s).sum()
    print('scores q k_j / sqrt(2) = %s' % np.array2string(s, precision=3))
    print('exp(scores) = %s, sum %.3f' % (np.array2string(np.exp(s), precision=3), np.exp(s).sum()))
    print('weights = %s (sum 1)' % np.array2string(a, precision=3))
    print('output = sum_j a_j v_j = %.3f' % (a @ v))

    head('Q4 (calculation): number of attention scores for T = 200 tokens')
    T, W = 200, 50
    full = T * (T + 1) // 2
    win = sum(min(t + 1, W) for t in range(T))
    print('causal, full past: T(T+1)/2 = %d' % full)
    print('window W = 50: 50*51/2 + 150*50 = %d (%.0f %% of the full causal attention)' % (win, 100 * win / full))
    print('For T -> infinity the full attention grows with T^2, the window with W T (linear, like an RNN).')


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
