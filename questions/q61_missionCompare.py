#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Answers to the questions of subchapter 6.1 (comparison on the mission profile)
# File:         q61_missionCompare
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
Answers to the questions at the end of subchapter 6.1 of the learning log (comparison of all models on the common
mission profile, script missionCompare.py). Short-answer and multiple-choice questions are answered in text;
calculation questions are computed step by step, so that every intermediate number can be checked.

Inputs:     none
Outputs:    console report

References:
[1] G. F. Franklin, J. D. Powell, and M. L. Workman, Digital Control of Dynamic Systems, 3rd ed. Addison-Wesley, 1998.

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
    head('Q1 (short answer): why the normalised mean of every field is the RC element')
    print('Integrate ρcd ∂θ/∂t = kd ∇²θ − hθ + q\'\' over the plate. With insulated ends the conduction term integrates')
    print('to the boundary flux, which is zero. What remains is ρcd dθ̄/dt = −h θ̄ + q̄\'\', one RC element with')
    print('τ_c = ρcd/h for the mean, independent of where the losses sit. The same holds exactly for the discrete')
    print('operator (its row sums of the Laplacian are zero), so y_(k+1) = a y_k + (1 − a) P_k with a = exp(−β).')
    print('The fields differ by layout and dimension; their mean does not.')

    head('Q2 (multiple choice): CNN without memory vs. LSTM per cell')
    print('Answer (b). The 0D error measures the level (mean), the field error at t* mostly the shape. The CNN')
    print('without memory has the right spatial coupling but does not know how much heat is stored, so its whole')
    print('hot area is off by one sign: small local error, large mean error over the mission. The LSTM per cell')
    print('tracks the stored heat of each cell but cannot spread it, so its shape error is large at the chip edges')
    print('while positive and negative parts partly cancel in the mean.')

    head('Q3 (calculation): truncated memory of MLP and TCN, τ = 20 steps')
    tau = 20.0
    for name, R in [('MLP window W', 40), ('TCN receptive field R', 63)]:
        f = np.exp(-R / tau)
        print('%-22s = %2d steps: exp(−%d/%.0f) = %.3f  ->  %.1f %% of the step response lies outside' % (name, R, R, tau,
              f, 100 * f))
    print('Example: after the step from 0.8 to 0.0 at step 130 the MLP misses up to 0.8 · 13.5 %% = %.3f of the' % (0.8 * np.exp(-2)))
    print('normalised rise, the order of the max. 0D error of 0.094 in the comparison table; the TCN misses 0.8 · 4.3 %% = %.3f.'
          % (0.8 * np.exp(-63 / tau)))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main()
