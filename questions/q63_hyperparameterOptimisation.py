#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.3 (hyperparameter optimisation)
# File:         q63_hyperparameterOptimisation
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
Answers to the questions at the end of subchapter 6.3 of the learning log (hyperparameter optimisation, script
hyperparameterOptimisation.py). Short-answer and multiple-choice questions are answered in text; calculation questions
are computed step by step, so that every intermediate number can be checked.

Inputs:     none; run from the repository root: python -m questions.q63_hyperparameterOptimisation
Outputs:    console report

References:
[1] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," J. Mach. Learn. Res., vol. 13,
    pp. 281-305, 2012.
[2] K. Jamieson and A. Talwalkar, "Non-stochastic best arm identification and hyperparameter optimization," Proc.
    AISTATS, 2016.

V1.0: 10.12.2026, Pascal Schirmer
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


def nParam(depth, width, W=80):
    """
    This function counts the weights and biases of an MLP with W inputs, depth hidden layers of width neurons and one
    output.
    Inputs:     1) depth:   hidden layers (-)
                2) width:   neurons per hidden layer (-)
                3) W:       inputs (-)
    Outputs:    1) n:       number of parameters (-)
    """
    return (W + 1) * width + (depth - 1) * (width + 1) * width + (width + 1)


#######################################################################################################################
# Answers
#######################################################################################################################
def main():
    head('Q1 (short answer): validation and test set')
    print('The hyperparameters are fitted to the validation set: the search picks the configuration with the smallest')
    print('validation error, and part of that small error is luck of the draw. The validation error of the winner is')
    print('therefore an optimistic estimate. An unbiased estimate needs data that took no part in any decision: the')
    print('test set, used once. Script: the random-search winner is 2.0 % worse on test than on validation; for the')
    print('final models the halving winner has val 0.0108 K but test 0.0127 K (+18 %), while the grid winner,')
    print('val 0.0107 K, keeps 0.0102 K. A rank correlation of 0.99 between validation and test means that the large')
    print('validation set (6400 windows) ranks the configurations reliably; the bias appears only between near-equal')
    print('candidates.')

    head('Q2 (multiple choice): distinct learning rates of 16 trials, and the chance of a good one')
    print('Answer (a): the grid 2^4 with two values per axis tests 2 distinct learning rates, random search 16 [1].')
    v = np.log10(3e-2 / 1e-2) / np.log10(1e-1 / 1e-4)
    n = 16
    print('Good range of part 1: η in [1e-2, 3e-2], i.e. log10(3) / 3 = %.3f of the log-uniform range [1e-4, 1e-1].'
          % v)
    print('Probability that at least one of %d random draws lands there: 1 − (1 − %.3f)^%d = %.3f.'
          % (n, v, n, 1 - (1 - v) ** n))
    print('Expected number of draws in [1e-2, 1e-1] (one decade of three): %d / 3 = %.1f; the script drew 2, of which'
          % (n, n / 3))
    print('one also had a small batch: random search was unlucky in this run, not wrong on average.')

    head('Q3 (calculation): budget of successive halving')
    n0, r0, eta = 48, 50, 3
    nk, rk, tot = n0, r0, 0
    rungs = []
    while True:
        rungs.append((nk, rk))
        tot += nk * rk
        if nk <= eta + 2:
            break
        nk, rk = nk // eta, rk * eta
    for k, (a, b) in enumerate(rungs):
        print('rung %d: %2d configurations x %3d iterations = %d' % (k, a, b, a * b))
    print('total %d iterations. Grid and random search: 16 x 440 = %d.' % (tot, 16 * 440))
    print('With the budget of the last rung (%d iterations) a plain random search could test %d / %d = %.1f'
          % (rungs[-1][1], tot, rungs[-1][1], tot / rungs[-1][1]))
    print('configurations; successive halving looks at %d and spends the long runs only on the best %d [2].'
          % (n0, rungs[-1][0]))

    head('Q4 (calculation): number of parameters and cost')
    for d, w in [(1, 8), (2, 32), (4, 32), (3, 64)]:
        print('%d x %2d: (W + 1) N + (L − 1)(N + 1) N + (N + 1) = %5d parameters' % (d, w, nParam(d, w)))
    ratio = nParam(3, 64) / nParam(2, 32)
    print('Grid winner 3 x 64 vs. default 2 x 32: %.1f times the parameters. The cost of an iteration is dominated by'
          % ratio)
    print('the matrix products (about 6 flops per parameter and window, forward and backward), so it is about %.1f'
          % ratio)
    print('times as expensive: script 37 s vs. 10 s for 1500 iterations (%.1f). For 25 %% less test error the' % 3.7)
    print('training costs 3.7 times as much. In part 2, 4 x 32 (%d parameters, %.1fx) was even better than 3 x 64'
          % (nParam(4, 32), nParam(4, 32) / nParam(2, 32)))
    print('(0.0114 vs. 0.0135 K): the grid simply did not contain it.')

    head('Q5 (calculation): error vs. width, Barron bound and measured slope')
    for name, p in [('Barron bound, RMSE ∝ N^(−1/2)', 0.5), ('measured, RMSE ∝ N^(−0.79)', 0.79)]:
        print('%s: halving the error needs N x 2^(1/%.2f) = %.2f' % (name, p, 2 ** (1 / p)))
    e0, e1, N0 = 0.053, 0.013, 8
    r = e0 / e1
    for name, p in [('Barron', 0.5), ('measured slope', 0.79)]:
        print('%-15s from 1 x %d (%.3f K) to %.3f K: N = %d x %.2f^(1/%.2f) = %.0f neurons'
              % (name, N0, e0, e1, N0, r, p, N0 * r ** (1 / p)))
    print('Script (one hidden layer): N = 32 gives 0.0146 K, N = 128 gives 0.0124 K. Up to N = 32 the error falls')
    print('faster than the bound; above, it flattens (1500 iterations are not enough for the wide nets), so that the')
    print('end point happens to lie near the bound. A bound and a measured slope are different things.')
    print('The RC recurrence θ_{n+1} = a θ_n + b i_n² needs 2 parameters and is exact (4e-15 K): the right structure')
    print('replaces thousands of weights.')


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
