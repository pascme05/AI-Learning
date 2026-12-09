#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 5.4 (GAN)
# File:         q54_ganBasics
# Date:         09.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.0
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Answers to the questions at the end of subchapter 5.4 of the learning log (GAN, script ganBasics.py). Short-answer
and multiple-choice questions are answered in text; calculation questions are computed step by step, so that every
intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] I. Goodfellow et al., "Generative adversarial nets," Advances in Neural Information Processing Systems, vol. 27,
    pp. 2672-2680, 2014.

V1.0: 09.12.2026, Pascal Schirmer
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
    head('Q1 (short answer): what the discriminator output tells')
    print('D only has to separate the two sample sets; its loss says how well it does so at this moment, not how')
    print('good the samples are, because G and D change together. A mean D of 0.5 on real and fake samples is the')
    print('equilibrium p_g = p_data, but it is also reached by a weak D. The quality must be checked outside the game,')
    print('here with physics: energy balance and the sign of the implied loss density.')

    head('Q2 (multiple choice): optimal discriminator at p_data = 0.3, p_g = 0.1')
    pd, pg = 0.3, 0.1
    print('D* = p_data / (p_data + p_g) = %.1f / %.1f = %.2f  ->  answer (c)' % (pd, pd + pg, pd / (pd + pg)))

    head('Q3 (calculation): energy balance of a profile')
    h, L, thMean = 5000.0, 0.256, 0.2
    P = h * thMean * L
    print("total loss per unit depth P' = h θ_mean L = %.0f x %.1f x %.3f = %.0f W/m" % (h, thMean, L, P))
    print("one chip of 16 mm at 5 kW/m² gives %.0f W/m: the profile needs %.1f such chips, i.e. it is not a sample"
          % (5000 * 0.016, P / 80))
    print('of the one-chip data, whatever it looks like.')

    head('Q4 (calculation): Wasserstein-1 distance of two samples')
    a, b = np.array([3.0, 1.0, 2.0]), np.array([6.0, 2.0, 4.0])
    print('sorted: %s and %s; W1 = mean |difference| = %.2f' % (np.sort(a), np.sort(b), np.mean(np.abs(np.sort(a) - np.sort(b)))))

#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
