#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Comparison of all models on the common mission profile (0D, 1D and 2D)
# File:         missionCompare
# Date:         09.12.2026
# Author:       Dr. Pascal A. Schirmer
# Version:      V.1.7
# Copyright:    Pascal Schirmer
#######################################################################################################################
#######################################################################################################################

#######################################################################################################################
# Function Description
#######################################################################################################################
"""
Collects the mission results that every learning script stores in mission/<script>.npz (see mission.py) and compares
all models on the same mission profile P(t) of the reference plate:

    Part 1: 0D output y(t) = θ̄(t) / θ̄_ss(P = 1) of one model per architecture over time, and the error of all models
            as a model × time map (missionCompare0D.png)
    Part 2: RMSE of the 0D output for every model and baseline, grouped by the dimension of the script, as a bar chart
            and a console table (missionCompareRmse.png)
    Part 3: 1D error maps (prediction − exact) over x / L and t for all 1D models (missionCompare1D.png)
    Part 4: 2D error fields at the same instant t* = 100 steps (3.44 s) for all 2D models (missionCompare2D.png)

Because the 1D scripts use lines of different length (128 mm and 256 mm) and the 2D scripts plates of different size
(24 x 24 and 32 x 32 cells), parts 3 and 4 show the position as a fraction of the length and the error relative to
the largest exact rise of the respective script, ε = (θ̂ − θ) / max θ (%). The Transformer predicts the chip of the
modal plate model (level B), not the plate mean; it is compared against its own reference in part 1 and marked in
part 2. The GAN has no input and therefore cannot follow a mission; it is not part of the comparison.

Inputs:     mission/<script>.npz written by the learning scripts (run them first)
Outputs:    missionCompare0D.png, missionCompareRmse.png, missionCompare1D.png, missionCompare2D.png, console table

References:
[1] JEDEC Solid State Technology Association, "Transient dual interface test method for the measurement of the
    thermal resistance junction-to-case of semiconductor devices with heat flow through a single path," JESD51-14,
    2010.

V1.0: 09.12.2026, Pascal Schirmer
- Initial version
V1.1: 09.12.2026, Pascal Schirmer
- flatMinima.py added
V1.2: 10.12.2026, Pascal Schirmer
- activationFunctions.py added (input i = sqrt(P); four of its eight activations in the table)
V1.3: 10.12.2026, Pascal Schirmer
- hyperparameterOptimisation.py added (tuned MLP only; default, η = 1e-4 and 1 x 8 not shown)
V1.4: 10.12.2026, Pascal Schirmer
- hyperparameterOptuna.py added (Optuna winner only)
V1.5: 10.12.2026, Pascal Schirmer
- localLosses.py added (end-to-end and decoupled local shown)
V1.6: 10.12.2026, Pascal Schirmer
- layerAnalysis.py added (trained network and the network with layer 1 re-initialised)
V1.7: 10.12.2026, Pascal Schirmer
- pruning.py added (lottery ticket and structured network)
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
import os
import numpy as np
import matplotlib.pyplot as plt
import Profile.mission as ms

#######################################################################################################################
# Setup
#######################################################################################################################
setup = {}
setup['scripts'] = ['dnnBasics', 'lstmBasics', 'cnnTime', 'cnnSpace1D', 'convLstm1D', 'cnnSpace2D', 'convLstm2D',
                    'transformerBasics', 'pinnBasics', 'fnoBasics', 'flatMinima',
                    'activationFunctions', 'hyperparameterOptimisation',
                    'hyperparameterOptuna', 'localLosses', 'layerAnalysis', 'pruning']     # scripts with a mission result
# one main model per architecture for part 1: (script, label in the npz, short name)
setup['main'] = [('dnnBasics', 'MLP, W = 40', 'MLP'),
                 ('flatMinima', 'MLP, SAM, η = 0.1, ρ = 0.05', 'MLP, SAM (400 windows)'),
                 ('activationFunctions', 'MLP, SiLU', 'MLP, SiLU (current input)'),
                 ('lstmBasics', 'LSTM, H = 16', 'LSTM'),
                 ('cnnTime', 'CNN (TCN), L = 5', 'TCN'),
                 ('cnnSpace1D', 'CNN', 'CNN 1D'),
                 ('convLstm1D', 'ConvLSTM', 'ConvLSTM 1D'),
                 ('cnnSpace2D', 'CNN', 'CNN 2D'),
                 ('convLstm2D', 'ConvLSTM', 'ConvLSTM 2D'),
                 ('pinnBasics', 'PINN (equation only)', 'PINN'),
                 ('fnoBasics', 'FNO', 'FNO'),
                 ('transformerBasics', 'Transformer, relative bias', 'Transformer (chip)')]
setup['dim'] = {'dnnBasics': '0D', 'lstmBasics': '0D', 'cnnTime': '0D', 'transformerBasics': '0D (chip)',
                'cnnSpace1D': '1D', 'convLstm1D': '1D', 'pinnBasics': '1D', 'fnoBasics': '1D',
                'cnnSpace2D': '2D', 'convLstm2D': '2D', 'flatMinima': '0D',
                'activationFunctions': '0D', 'hyperparameterOptimisation': '0D',
                'hyperparameterOptuna': '0D', 'localLosses': '0D', 'layerAnalysis': '0D', 'pruning': '0D'}                                          # dimension of each script
setup['skip'] = [('lstmBasics', 'MLP, W = 40'), ('cnnTime', 'MLP, W = 40'),
                 ('transformerBasics', 'LSTM, H = 16'), ('activationFunctions', 'MLP, sigmoid'),
                 ('activationFunctions', 'MLP, leaky ReLU'), ('activationFunctions', 'MLP, ELU'),
                 ('activationFunctions', 'MLP, GELU'), ('hyperparameterOptimisation', 'MLP, default'),
                 ('hyperparameterOptimisation', 'MLP, η = 1e-4'),
                 ('hyperparameterOptimisation', 'MLP, 1 x 8'),
                 ('hyperparameterOptuna', 'MLP (PyTorch), default'),
                 ('localLosses', 'MLP 4 x 32, deep supervision'),
                 ('localLosses', 'MLP 4 x 32, greedy layer-wise'),
                 ('layerAnalysis', 'MLP 4 x 32, W3 re-initialised'),
                 ('pruning', 'MLP 4 x 32, dense'), ('pruning', 'MLP, 78 % pruned + fine-tuned')]               # duplicates and variants not shown
setup['clip'] = 10.0                                                                # colour limit of the relative errors (%)
setup['dpi'] = 150                                                                  # resolution of the figures (dpi)

#######################################################################################################################
# Internal
#######################################################################################################################
HERE = '../../results/figures/'
NAVY, BLUE, LIGHT = '#1f3b73', '#7a9cc6', '#c9d3dd'


#######################################################################################################################
# Functions
#######################################################################################################################
def loadAll(scripts):
    """
    Loads the mission results of all scripts.
    Inputs:     1) scripts: list of script names
    Outputs:    1) res:     dict script -> {'y0', 'P', 'y0D': {label: y}, 'err1D': {...}, 'th1D', 'err2D': {...}}
    """
    res = {}
    for s in scripts:
        f = os.path.join(ms.OUT, s + '.npz')
        if not os.path.isfile(f):
            print('Missing %s: run %s.py first' % (f, s))
            continue
        d = np.load(f)
        r = {'y0D': {}, 'err1D': {}, 'err2D': {}}
        for k in d.files:
            if '|' in k:
                grp, lab = k.split('|', 1)
                r[grp][lab] = d[k]
            else:
                r[k] = d[k]
        res[s] = r

    return res


def rmse(e):
    """
    Root mean square of an error array.
    Inputs:     1) e:       error (any shape)
    Outputs:    1) value
    """
    return float(np.sqrt(np.mean(e ** 2)))


#######################################################################################################################
# Load
#######################################################################################################################
res = loadAll(setup['scripts'])
P = ms.profile()
t = np.arange(ms.T + 1) * ms.DT
yRc = ms.ref0D(P)

#######################################################################################################################
# Part 1: 0D output over time
#######################################################################################################################
main = [m for m in setup['main'] if m[0] in res]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={'width_ratios': [1.2, 1.2, 1.4]})
ax[0].step(np.arange(ms.T) * ms.DT, P, where='post', color='grey', alpha=0.5, label='mission P (per unit)')
ax[0].plot(t, yRc, color=LIGHT, lw=5, label='exact (plate mean = RC)')
cm = plt.get_cmap('tab10')
E = []
for i, (s, lab, short) in enumerate(main):
    y, y0 = res[s]['y0D'][lab], res[s]['y0']
    E.append(y - y0)
    if s != 'transformerBasics':
        ax[0].plot(t, y, '--', lw=1.1, color=cm(i), label=short)
ax[0].set_xlabel('t (s)')
ax[0].set_ylabel('normalised mean rise (-)')
ax[0].set_title('(a) 0D output of the plate models')
ax[0].set_ylim(-0.05, 1.45)
ax[0].legend(fontsize=7, ncol=3, loc='upper right')
if 'transformerBasics' in res:
    ax[1].step(np.arange(ms.T) * ms.DT, P, where='post', color='grey', alpha=0.5, label='mission P (per unit)')
    ax[1].plot(t, res['transformerBasics']['y0'], color=LIGHT, lw=5, label='exact chip (modal Foster)')
    for i, lab in enumerate(['Transformer, relative bias', 'Transformer, sinusoidal PE', 'LSTM, H = 16']):
        ax[1].plot(t, res['transformerBasics']['y0D'][lab], '--', lw=1.1, color=ms.COLS[i], label=lab)
ax[1].set_xlabel('t (s)')
ax[1].set_ylabel('normalised chip rise (-)')
ax[1].set_title('(b) 0D output of the chip models (5.1)')
ax[1].legend(fontsize=7)
E = np.array(E) * 100
im = ax[2].imshow(E, aspect='auto', cmap='RdBu_r', vmin=-setup['clip'], vmax=setup['clip'],
                  extent=[0, ms.T * ms.DT, len(main) - 0.5, -0.5], interpolation='nearest')
ax[2].set_yticks(range(len(main)))
ax[2].set_yticklabels([m[2] for m in main], fontsize=8)
ax[2].set_xlabel('t (s)')
ax[2].set_title('(c) Error of the 0D output (prediction − exact)')
fig.colorbar(im, ax=ax[2], label='% of the steady rise at P = 1')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'missionCompare0D.png'), dpi=setup['dpi'])
plt.close(fig)

#######################################################################################################################
# Part 2: RMSE of all models
#######################################################################################################################
rows = []
for s in res:
    for lab, y in res[s]['y0D'].items():
        if (s, lab) in setup['skip']:
            continue
        e = y - res[s]['y0']
        f1 = rmse(res[s]['err1D'][lab]) if lab in res[s]['err1D'] else np.nan
        f2 = rmse(res[s]['err2D'][lab]) if lab in res[s]['err2D'] else np.nan
        rows.append((setup['dim'][s], s, lab, rmse(e), np.abs(e).max(), f1, f2))
order = ['0D', '0D (chip)', '1D', '2D']
rows.sort(key=lambda r: (order.index(r[0]), r[3]))

print('Comparison on the mission profile (%d steps = %.1f s, t* = %.2f s)' % (ms.T, ms.T * ms.DT, ms.TSTAR * ms.DT))
print('0D: RMSE and max. error of the normalised mean rise (-); 1D: RMSE of θ̂ − θ over x and t (K); '
      '2D: RMSE of θ̂ − θ over the plane at t* (K)')
print('%-11s %-18s %-32s %9s %9s %9s %9s' % ('dim', 'script', 'model', 'RMSE 0D', 'max 0D', 'RMSE 1D', 'RMSE 2D'))
for r in rows:
    print('%-11s %-18s %-32s %9.4f %9.4f %9s %9s' % (r[0], r[1], r[2], r[3], r[4],
          '-' if np.isnan(r[5]) else '%.4f' % r[5], '-' if np.isnan(r[6]) else '%.4f' % r[6]))

fig, ax = plt.subplots(figsize=(11, 4.6))
cols = {'0D': NAVY, '0D (chip)': '#7b5ea7', '1D': BLUE, '2D': '#2e7d32'}
x = np.arange(len(rows))
ax.bar(x, [r[3] for r in rows], color=[cols[r[0]] for r in rows])
ax.set_yscale('log')
ax.set_xticks(x)
ax.set_xticklabels(['%s (%s)' % (r[2], r[1]) for r in rows], rotation=60, ha='right', fontsize=7)
ax.set_ylabel('RMSE of the 0D output (-)')
ax.set_title('RMSE of the normalised 0D output on the mission, all models')
for d, c in cols.items():
    ax.bar(0, 0, color=c, label=d)
ax.legend(fontsize=8, title='script dimension', title_fontsize=8)
ax.grid(axis='y', which='both', alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'missionCompareRmse.png'), dpi=setup['dpi'])
plt.close(fig)

#######################################################################################################################
# Part 3: 1D error maps
#######################################################################################################################
maps = [(s, lab, F / np.abs(res[s]['th1D']).max() * 100) for s in res for lab, F in res[s]['err1D'].items()]
if maps:
    nC = 4
    nR = int(np.ceil(len(maps) / nC))
    fig, ax = plt.subplots(nR, nC, figsize=(4 * nC, 3.6 * nR), squeeze=False, layout='constrained')
    for i, (s, lab, F) in enumerate(maps):
        a = ax[i // nC, i % nC]
        im = a.pcolormesh(np.linspace(0, 1, F.shape[1] + 1), np.arange(F.shape[0] + 1) * ms.DT, F, cmap='RdBu_r',
                          vmin=-setup['clip'], vmax=setup['clip'], shading='flat')
        a.set_title('%s (%s)\nRMSE %.2f %%' % (lab, s, rmse(F)), fontsize=8)
        a.set_xlabel('x / L (-)')
        a.set_ylabel('t (s)')
    for j in range(len(maps), nR * nC):
        ax[j // nC, j % nC].axis('off')
    fig.colorbar(im, ax=ax.ravel().tolist(), label='(θ̂ − θ) / max θ (%)')
    fig.savefig(os.path.join(HERE, 'missionCompare1D.png'), dpi=setup['dpi'], bbox_inches='tight')
    plt.close(fig)

#######################################################################################################################
# Part 4: 2D error fields at t*
#######################################################################################################################
fields = []
for s in res:
    if 'reference' in res[s]['err2D']:
        ref = res[s]['err2D']['reference']
        fields.append((s, 'exact', ref / ref.max()))
        for lab, F in res[s]['err2D'].items():
            if lab != 'reference':
                fields.append((s, lab, F / ref.max() * 100))
if fields:
    nC = 4
    fig, ax = plt.subplots(2, nC, figsize=(4.2 * nC, 7.4), squeeze=False, layout='constrained')
    rowsS = sorted({f[0] for f in fields})
    for r, s in enumerate(rowsS):
        sub = [f for f in fields if f[0] == s]
        for c in range(nC):
            a = ax[r, c]
            if c >= len(sub):
                a.axis('off')
                continue
            _, lab, F = sub[c]
            if lab == 'exact':
                imR = a.imshow(F, origin='lower', extent=[0, 1, 0, 1], cmap='Blues', vmin=0, vmax=1)
                a.set_title('Exact θ / max θ at t*\n%s (%d x %d)' % (s, F.shape[0], F.shape[1]), fontsize=8)
                fig.colorbar(imR, ax=a, shrink=0.8)
            else:
                im = a.imshow(F, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu_r', vmin=-setup['clip'],
                              vmax=setup['clip'])
                a.set_title('%s\nRMSE %.2f %%' % (lab, rmse(F)), fontsize=8)
            a.set_xlabel('x / L (-)')
            a.set_ylabel('y / L (-)')
    fig.colorbar(im, ax=ax[:, 1:].ravel().tolist(), label='(θ̂ − θ) / max θ (%%) at t* = %.2f s' % (ms.TSTAR * ms.DT))
    fig.savefig(os.path.join(HERE, 'missionCompare2D.png'), dpi=setup['dpi'], bbox_inches='tight')
    plt.close(fig)
print('Figures saved: missionCompare0D.png, missionCompareRmse.png, missionCompare1D.png, missionCompare2D.png')
