#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.4 (local losses)
# File:         q64_localLosses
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
Answers to the questions at the end of subchapter 6.4 of the learning log (local losses, script localLosses.py).
Short-answer and multiple-choice questions are answered in text; calculation questions are computed step by step,
so that every intermediate number can be checked.

Inputs:     none; run from the repository root: python -m questions.q64_localLosses
Outputs:    console report

References:
[1] C.-Y. Lee, S. Xie, P. Gallagher, Z. Zhang and Z. Tu, "Deeply-supervised nets," Proc. AISTATS, 2015.
[2] E. Belilovsky, M. Eickenberg and E. Oyallon, "Decoupled greedy learning of CNNs," Proc. ICML, 2020.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np

from src.LOC.localLosses import initLoc, fwdLoc, gradLoc
from src.ACT.activationFunctions import genJoule, setup as setupAct
from src.auxilary import makeWindows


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
    head('Q1 (short answer): why end-to-end training fails in the deep sigmoid network')
    print('Every sigmoid layer multiplies the backpropagated signal by f\' ≤ 1/4 (activationFunctions.py, part 2).')
    print('After 9 layers the gradient of layer 1 is 1e-7 of that of layer 10 (script: 2.5e-7 vs. 2.4). The lower')
    print('layers stay at their random initial values, and the top layers see only noise: the network predicts the')
    print('mean, test RMSE 0.188 K = standard deviation of θ. Deep supervision adds a head at every layer; its')
    print('gradient enters each layer directly, without the product of f\' factors (ratio 1.8e-2 instead of 1e-7),')
    print('so the lower layers learn useful features, and the network reaches 0.025 K [1].')

    head('Q2 (multiple choice): which methods must store all activations for the update?')
    nW, W, N = 32 * 100, 80, 32
    print('Answer (a) and (b): end-to-end and deep supervision need a_0 ... a_L and f\'(z_1) ... f\'(z_L) of all')
    print('layers for the backward pass. Decoupled local and greedy training update a layer as soon as its head')
    print('has its error, then the activations can be discarded except a_l, the input of the next layer [2].')
    for L in [4, 10]:
        mE = nW * (W + 2 * N * L) * 8 / 2 ** 20
        mL = nW * (W + 2 * N) * 8 / 2 ** 20
        print('%2d x %d: E2E/DS %d x (%d + 2 x %d x %d) x 8 B = %.1f MB; DL/GL %d x (%d + 2 x %d) x 8 B = %.1f MB'
              % (L, N, nW, W, N, L, mE, nW, W, N, mL))

    head('Q3 (calculation): gradient reaching layer 1 of the deep sigmoid network')
    I, theta = genJoule(32, 100, setupAct, np.random.default_rng(1001))
    X, Y = makeWindows(I, 80), theta.reshape(-1, 1)
    par = initLoc([80] + [32] * 10, 'sigmoid', np.random.default_rng(1))
    ys, cache = fwdLoc(X, par, 'sigmoid')
    ders = cache[1]
    g = [float(np.sqrt(np.mean(d ** 2))) for d in ders]
    print('rms of f\'(z_l) per layer at initialisation: ' + ', '.join('%.3f' % x for x in g))
    prod = np.prod(g[:-1])
    print('Product of the 9 factors between layer 10 and layer 1: %.1e' % prod)
    for m in ['E2E', 'DS', 'DL']:
        _, gn = gradLoc(ys, Y, cache, par, m, 0.3)
        print('%-4s ‖∂L/∂W_1‖ / ‖∂L/∂W_10‖ = %.1e' % (m, gn[0] / gn[-1]))
    print('E2E: the f\' factors alone give %.0e; the remaining factor of about %.0f comes from the products W^T of the'
          % (prod, prod / 1.0e-7))
    print('nine layers and the different size of a_0 and a_9. Each added layer costs another factor of about 4.')
    print('With deep supervision the head of layer 1 delivers its error after one factor f\', weighted by α = 0.3,')
    print('so that the ratio is set by α and the head weights, not by the depth.')

    head('Q4 (short answer): why the decoupled local network does not improve beyond layer 2')
    print('Each layer is trained only to make θ linearly readable from its own output. Layer 2 has no reason to keep')
    print('information that is useless for its own linear head but useful for layer 3: local training is myopic.')
    print('A layer cannot add information about θ that is not in its input (data processing), and with a local loss')
    print('it can only re-arrange what the layer below kept. Script: probe RMSE of DL 0.0162, 0.0144, 0.0154 and')
    print('0.0156 K for layers 1 ... 4, while end-to-end training improves to 0.0101 K at layer 4. Greedy training')
    print('is worse still (0.0316 ... 0.0357 K): each layer had only 375 iterations, and the frozen layers below')
    print('cannot adapt.')


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
