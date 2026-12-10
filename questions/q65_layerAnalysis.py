#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.5 (where is it learned?)
# File:         q65_layerAnalysis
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
Answers to the questions at the end of subchapter 6.5 of the learning log (where is it learned?, script
layerAnalysis.py). Short-answer and multiple-choice questions are answered in text; calculation questions are computed
step by step, so that every intermediate number can be checked.

Inputs:     none; run from the repository root: python -m questions.q65_layerAnalysis
Outputs:    console report

References:
[1] G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes," Proc. ICLR Workshop,
    2017.
[2] S. Kornblith, M. Norouzi, H. Lee and G. Hinton, "Similarity of neural network representations revisited," Proc.
    ICML, 2019.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import numpy as np

from src.INT.layerAnalysis import linCka, setup as setupInt
from src.ACT.activationFunctions import genJoule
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
    head('Q1 (short answer): why the probe of θ_20 rises and the probe of P_{n-41} falls by training')
    print('The loss only rewards θ_20 = Σ_k (1 − a) a^{k−1} R_th P_{n−k}, a weighted sum of all past losses. Training')
    print('turns the 32 neurons of layer 1 towards features from which this sum can be formed: squared and filtered')
    print('currents. The random features before training spread their 32 directions over many unrelated functions of')
    print('the window, among them single samples such as P_{n-41}. A single past loss contributes only')
    print('(1 − a) a^40 = %.4f of its value to θ, so the network has no reason to keep it separate from its'
          % ((1 - np.exp(-0.05)) * np.exp(-0.05 * 40)))
    print('neighbours: it is stored only as part of the filtered sum (R² 0.46 -> 0.40). The probe [1] shows what is')
    print('linearly available; training reshapes the layer towards the task, not towards every quantity.')

    head('Q2 (multiple choice): which statements follow from the results?')
    print('(a) yes: rewinding layer 1 to its initial weights gives 0.199 K, as bad as predicting the mean; the other')
    print('    layers give 0.054 ... 0.108 K.')
    print('(b) no: the sign of i_{n-1} stays readable in all hidden layers (R² 0.948 ... 0.815). The SiLU is almost')
    print('    linear near zero and the loss does not ask to remove it.')
    print('(c) no: a probe shows that the quantity is available. Whether the network uses it needs an intervention')
    print('    (rewinding, removal); the sign has R² 0.82 at layer 4 and is not used.')
    print('(d) yes: the output has R² = 0.00 for the sign of i and 0.997 for θ, an even function of i; the output does')
    print('    not change when the sign of the current changes.')
    print('Answer: (a) and (d).')

    head('Q3 (calculation): linear CKA [2] of three pairs of representations')
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 2)) @ np.array([[1.0, 0.0], [0.5, 0.5]])
    phi = np.deg2rad(30.0)
    Q = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    Y1 = 3.0 * X @ Q
    Y2 = np.column_stack([X[:, 0], rng.normal(size=1000)])
    Y3 = rng.normal(size=(1000, 2))
    for lab, Y in [('(i) rotation by 30° and scaling by 3', Y1), ('(ii) column 2 replaced by noise', Y2),
                   ('(iii) independent noise', Y3)]:
        Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
        num = np.linalg.norm(Yc.T @ Xc) ** 2
        dx, dy = np.linalg.norm(Xc.T @ Xc), np.linalg.norm(Yc.T @ Yc)
        print('%-40s ‖Y^T X‖² = %10.1f, ‖X^T X‖ = %8.1f, ‖Y^T Y‖ = %8.1f, CKA = %.3f (function: %.3f)'
              % (lab, num, dx, dy, num / (dx * dy), linCka(X, Y)))
    print('(i) Y^T X = 3 Q^T X^T X, and ‖Q^T M‖ = ‖M‖ for an orthogonal Q: the factor 9 cancels, CKA = 1 exactly.')
    print('(ii) one of the two directions is kept: CKA between 0 and 1, here weighted by the variance it carries.')
    print('(iii) independent data: CKA ≈ 0 up to the sampling noise of 1000 samples (of order 1/n = 0.001 for n = 1000).')

    head('Q4 (calculation): sum of the exact mean sensitivity over the lags')
    a = np.exp(-1.0 / setupInt['tau'])
    k = np.arange(1, setupInt['W'])
    g = 2 * setupInt['Rth'] * setupInt['Rel'] * (1 - a) * a ** (k - 1)
    print('a = exp(−1/τ) = %.4f; for i uniform in ±1 A, E|i| = 0.5 A' % a)
    print('Σ_k 2 R_th R (1 − a) a^{k−1} E|i| = R_th R (1 − a^79) = %.4f K/A' % (np.sum(g) * 0.5))
    Ite, _ = genJoule(setupInt['nTe'], 2 * setupInt['T'], setupInt, np.random.default_rng(setupInt['seedTe']))
    X = makeWindows(Ite, setupInt['W'])
    mAbs = np.mean(np.abs(X[:, 1:]), axis=0)
    print('In the test windows: mean |i_{n−k}| = %.3f A at k = 1, %.3f A at k = 79' % (mAbs[0], mAbs[-1]))
    print('Σ_k 2 R_th R (1 − a) a^{k−1} mean|i_{n−k}| = %.4f K/A (script: 0.879)' % np.sum(g * mAbs))
    T = 2 * setupInt['T']
    print('The test sequences have %d steps and start at rest: makeWindows pads the window with i = 0 before the' % T)
    print('start, so the first k windows of every sequence see zeros at lag k; the fraction of real samples at lag k')
    print('is (T − k)/T, %.3f at k = 1 and %.3f at k = 79 (0.5 A x %.3f = %.3f A, as measured above). The padding'
          % ((T - 1) / T, (T - 79) / T, (T - 79) / T, 0.5 * (T - 79) / T))
    print('lowers the long lags most, and the sum drops from 0.981 to 0.879 K/A.')


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
