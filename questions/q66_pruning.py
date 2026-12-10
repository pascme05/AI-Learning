#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.6 (network pruning)
# File:         q66_pruning
# Date:         10.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Answers to the questions at the end of subchapter 6.6 of the learning log (network pruning, script pruning.py).
Short-answer and multiple-choice questions are answered in text; calculation questions are computed step by step,
so that every intermediate number can be checked.

Inputs:     none; run from the repository root: python -m questions.q66_pruning
Outputs:    console report

References:
[1] J. Frankle and M. Carbin, "The lottery ticket hypothesis: finding sparse, trainable neural networks," Proc. ICLR,
    2019.
[2] Z. Liu, M. Sun, T. Zhou, G. Huang and T. Darrell, "Rethinking the value of network pruning," Proc. ICLR, 2019.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np

from src.PRU.pruning import nWeights, setup as setupPru
from src.ACT.activationFunctions import initNet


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
    W, hid = setupPru['W'], setupPru['hidden']

    head('Q1 (short answer): why the global magnitude mask removes most weights from W1')
    par = initNet([W] + hid + [1], 'SiLU', np.random.default_rng(1))
    for l in range(1, len(hid) + 2):
        w = par['W%d' % l]
        print('W%d (%2d inputs): He std sqrt(2/n_in) = %.3f, measured std at initialisation %.3f'
              % (l, w.shape[1], np.sqrt(2.0 / w.shape[1]), w.std()))
    print('He initialisation scales the weights with 1/sqrt(n_in): the 80 inputs of W1 give weights about 0.63 times')
    print('as large as in the 32-input layers. Training changes them by only 21-51 % (layerAnalysis.py), so this')
    print('scale is kept. A single global threshold on |w| therefore removes W1 first, although every weight of W1')
    print('feeds all following layers. Magnitude is a measure of importance within a layer, not between layers;')
    print('layer-wise thresholds or normalised scores avoid this (script: layer-wise 0.059 vs. global 0.071 K at 40 %).')

    head('Q2 (calculation): rounds of iterative pruning and their cost')
    n0, q = nWeights(hid, W), 1 - setupPru['rate']
    for target in [0.95, 0.99]:
        r = int(np.ceil(np.log(1 - target) / np.log(q)))
        print('sparsity > %.0f %%: 0.6^r < %.2f  ->  r ≥ ln(%.2f)/ln(0.6) = %.2f  ->  %d rounds, s = %.2f %%, '
              '%d of %d weights left' % (100 * target, 1 - target, 1 - target, np.log(1 - target) / np.log(q), r,
                                        100 * (1 - q ** r), round(n0 * q ** r), n0))
        print('    cost: dense training + %d retrainings = %d iterations; one-shot + fine-tuning: %d + %d = %d '
              '(%.1f times less)' % (r, (r + 1) * setupPru['iter'], setupPru['iter'], setupPru['iterFt'],
                                     setupPru['iter'] + setupPru['iterFt'],
                                     (r + 1) * setupPru['iter'] / (setupPru['iter'] + setupPru['iterFt'])))

    head('Q3 (multiple choice): which statements are supported?')
    print('(a) no: 40 % removed without retraining gives 0.071 K, seven times the dense error; from 78 % on every mask')
    print('    is worse than predicting the mean.')
    print('(b) yes: at 95.3 % the ticket reaches 0.025 K, the same mask with fresh random weights 0.034 K [1].')
    print('(c) no: the matrices keep their size; without sparse kernels a GPU multiplies the zeros as well.')
    print('(d) yes, it is even better: from scratch 0.012 / 0.019 K vs. pruned + fine-tuned 0.016 / 0.031 K at 50 / 75 %')
    print('    of the neurons removed [2].')
    print('Answer: (b) and (d).')

    head('Q4 (calculation): multiply-adds per window')
    for sz in [hid, [11, 8, 8, 5]]:
        s = [W] + sz + [1]
        terms = ' + '.join('%d x %d' % (s[i], s[i + 1]) for i in range(len(s) - 1))
        print('%-24s %s = %d multiply-adds (+ %d biases)' % ('-'.join(str(x) for x in s), terms, nWeights(sz, W),
                                                             sum(sz) + 1))
    print('Ratio structured/dense: %.3f, a dense network 5.3 times smaller and faster.'
          % (nWeights([11, 8, 8, 5], W) / nWeights(hid, W)))
    print('95 %% ticket: W1 is pruned to about 98 %%: 0.02 x %d = %.0f input weights of the %d (script: lags 1-20 keep 4 %%,'
          ' 41-79 none).' % (W * hid[0], 0.02 * W * hid[0], W * hid[0]))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
