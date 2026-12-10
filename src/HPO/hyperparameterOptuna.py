#######################################################################################################################
#######################################################################################################################
# Title:        AI-Learning
# Topic:        Hyperparameter optimisation with PyTorch and Optuna, minimum network size
# File:         hyperparameterOptuna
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
Companion of hyperparameterOptimisation.py [1-10]: the same MLP, task and search space, but the network is trained
with PyTorch and the search is run with Optuna, as it would be done in practice. In addition, the script asks how
small the network can be. It has five parts:

    1) PyTorch reproduction: the default MLP (SiLU, 2 x 32, η = 1e-2, B = 32) with the same initial weights, the same
       data and the same Adam steps as the NumPy code, in float64; difference of the learning curves and weights
    2) Minimum size: three reference models with known structure (RC recurrence with 2 parameters, linear filter on
       i² with W + 1 parameters, quadratic model in the m principal directions of the input windows) and the MLP with
       one and two hidden layers of N = 1 ... 128 neurons
    3) Optuna: random sampler, TPE sampler [3] and TPE with Hyperband pruning [4], each with the same budget of
       training iterations and three seeds of the search
    4) Hyperparameter importance (PED-ANOVA [5], default of Optuna) from the trials of the random sampler
    M) Mission profile (mission.py): the best Optuna configuration, retrained and tested once

Reference models of part 2 (x: window of the current, lag 0 ... W−1; θ: temperature rise):

    RC recurrence:      θ_{n+1} = a θ_n + b i_n²                         2 parameters, exact by construction
    filter on i²:       θ_n = c + Σ_k w_k i_{n−k}²                       W + 1 parameters, error = window truncation
    quadratic in PCA:   θ_n = c + Σ_{j≤l} q_jl z_j z_l + Σ_j r_j z_j,  z = V_m^T x   (m directions of the input)

A smooth activation contributes, to second order, one rank-1 quadratic form f''(0)/2 (v^T x)² per neuron; the
target Σ_k w_k x_k² is a quadratic form of rank W. A network with m neurons in the first layer therefore needs the
input to live in about m directions; the quadratic PCA model is the best case of such a bottleneck of rank m.

Inputs:     none (all settings in the section 'Settings'); run from the repository root:
            python -m src.HPO.hyperparameterOptuna  (needs: pip install torch optuna)
Outputs:    console report, figures results/figures/hyperparameterOptuna.png and hyperparameterOptuna_mission.png,
            mission result src/Profile/mission/hyperparameterOptuna.npz

References:
[1] A. Paszke et al., "PyTorch: an imperative style, high-performance deep learning library," Proc. NeurIPS, 2019.
[2] T. Akiba, S. Sano, T. Yanase, T. Ohta and M. Koyama, "Optuna: a next-generation hyperparameter optimization
    framework," Proc. ACM SIGKDD, 2019.
[3] J. Bergstra, R. Bardenet, Y. Bengio and B. Kégl, "Algorithms for hyper-parameter optimization," Proc. NeurIPS,
    2011.
[4] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh and A. Talwalkar, "Hyperband: a novel bandit-based approach to
    hyperparameter optimization," J. Mach. Learn. Res., vol. 18, no. 185, pp. 1-52, 2018.
[5] S. Watanabe, A. Bansal and F. Hutter, "PED-ANOVA: efficiently quantifying hyperparameter importance in arbitrary
    subspaces," Proc. IJCAI, 2023.
[6] A. R. Barron, "Universal approximation bounds for superpositions of a sigmoidal function," IEEE Trans. Inf.
    Theory, vol. 39, no. 3, pp. 930-945, 1993.
[7] S. Park, C. Yun, J. Lee and J. Shin, "Minimum width for universal approximation," Proc. ICLR, 2021.
[8] Z. Lu, H. Pu, F. Wang, Z. Hu and L. Wang, "The expressive power of neural networks: a view from the width,"
    Proc. NeurIPS, 2017.
[9] J. Frankle and M. Carbin, "The lottery ticket hypothesis: finding sparse, trainable neural networks," Proc.
    ICLR, 2019.
[10] K. Hornik, M. Stinchcombe and H. White, "Multilayer feedforward networks are universal approximators," Neural
    Networks, vol. 2, no. 5, pp. 359-366, 1989.

V1.0: 10.12.2026, Pascal Schirmer
- Initial version
"""

#######################################################################################################################
# Import libs
#######################################################################################################################
# ==============================================================================
# External
# ==============================================================================
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import optuna

# ==============================================================================
# Internal
# ==============================================================================
from src.Profile import mission as ms
from src.auxilary import makeWindows
from src.ACT.activationFunctions import initNet, genJoule
from src.HPO.hyperparameterOptimisation import trainHP, nParam

#######################################################################################################################
# Settings
#######################################################################################################################
setup = {}
setup['seedTe'] = 0                 # random seed of the test data (-), as hyperparameterOptimisation.py
setup['seedVa'] = 10                # random seed of the validation data (-)
setup['seedFit'] = 20               # random seed of the training data of the reference models of part 2 (-)
setup['seed'] = 1                   # seed of the initialisation and the training data of single runs (-)
setup['act'] = 'SiLU'               # activation of the hidden layers
setup['W'] = 80                     # input window of the MLP (samples)
setup['tau'] = 20.0                 # thermal time constant (samples)
setup['Rth'] = 1.0                  # thermal resistance (K/W)
setup['Rel'] = 1.0                  # electrical resistance (Ω), P = R i²
setup['iMax'] = 1.0                 # largest current of the training data (A)
setup['T'] = 100                    # training sequence length (samples), validation and test: 2T
setup['nVa'] = 32                   # validation sequences (-)
setup['nTe'] = 64                   # test sequences (-)
setup['nFit'] = 128                 # training sequences of the reference models of part 2 (-)
setup['eval'] = 50                  # evaluation interval of the learning curves (iterations)
setup['default'] = {'lr': 1e-2, 'depth': 2, 'width': 32, 'B': 32}      # default of activationFunctions.py
setup['iterFinal'] = 1500           # iterations of single runs and final models (-)
setup['widths'] = [1, 2, 4, 8, 16, 32, 64, 128]                         # neurons per hidden layer of part 2 (-)
setup['mPCA'] = [1, 2, 3, 4, 6, 8, 12, 16]                              # directions of the quadratic PCA model (-)
setup['searchSeeds'] = [1, 2, 3]    # seeds of the Optuna searches of part 3 (-)
setup['budget'] = 7040              # training iterations per search (-), as hyperparameterOptimisation.py
setup['iterTrial'] = 440            # largest number of iterations of one trial (-)
setup['nReport'] = 8                # reports of the validation RMSE per trial (pruning steps) (-)
setup['nStartup'] = 5               # random trials before TPE starts to model (-)
setup['threads'] = 4                # CPU threads of PyTorch (-)

#######################################################################################################################
# Internal
#######################################################################################################################
COLS = {'random': '#9e9e9e', 'TPE': '#1f3b73', 'TPE + Hyperband': '#b3261e'}
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(setup['threads'])


#######################################################################################################################
# PyTorch model and training
#######################################################################################################################
def torchNet(hp, setup, seed, dtype):
    """
    This function builds the MLP in PyTorch and copies the initial weights of the NumPy code (He-normal, zero biases,
    initNet of activationFunctions.py), so that both start from the same point.
    Inputs:     1) hp:      hyperparameters (depth, width)
                2) setup:   settings (W)
                3) seed:    seed of the initialisation
                4) dtype:   torch.float32 or torch.float64
    Outputs:    1) net:     torch.nn.Sequential
    """
    sizes = [setup['W']] + [hp['width']] * hp['depth'] + [1]
    par = initNet(sizes, setup['act'], np.random.default_rng(seed))
    layers = []
    for l in range(1, len(sizes)):
        lin = torch.nn.Linear(sizes[l - 1], sizes[l], dtype=dtype)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(par['W%d' % l]))
            lin.bias.copy_(torch.from_numpy(par['b%d' % l]))
        layers += [lin, torch.nn.SiLU()] if l < len(sizes) - 1 else [lin]

    return torch.nn.Sequential(*layers)


def rmseTorch(net, X, Y):
    """
    This function computes the RMSE of the network on a data set; a diverged network (NaN) counts as 1 K.
    Inputs:     1) net:     torch model
                2) X, Y:    windows and labels (tensors)
    Outputs:    1) e:       RMSE (K)
    """
    with torch.no_grad():
        e = float(torch.sqrt(torch.mean((net(X) - Y) ** 2)))

    return e if np.isfinite(e) else 1.0


def toTorch(X, dtype):
    """
    This function converts a NumPy array to a tensor.
    Inputs:     1) X:       array
                2) dtype:   torch dtype
    Outputs:    1) tensor
    """
    return torch.from_numpy(np.ascontiguousarray(X)).to(dtype)


def trainTorch(hp, iters, setup, seed, Xva, Yva, dtype=torch.float32, evalEvery=None, trial=None):
    """
    This function trains the MLP with PyTorch exactly as trainHP of hyperparameterOptimisation.py: Adam, gradient
    clipping to norm 1, cosine decay over iters, fresh data from the same random stream. With an Optuna trial the
    validation RMSE is reported nReport times, and the trial is stopped if the pruner says so.
    Inputs:     1) hp:          dict with lr, depth, width, B
                2) iters:       training iterations (-)
                3) setup:       settings
                4) seed:        seed of the initialisation and the training data
                5) Xva, Yva:    validation windows and labels (tensors)
                6) dtype:       torch dtype
                7) evalEvery:   interval of the learning curve (iterations), None: only at the end
                8) trial:       optuna trial or None
    Outputs:    1) net:         trained model
                2) hist:        dict it, val (lists), val RMSE at the end, wall time (s)
    """
    rngD = np.random.default_rng(1000 + seed)
    net = torchNet(hp, setup, seed, dtype)
    opt = torch.optim.Adam(net.parameters(), lr=hp['lr'], betas=(0.9, 0.999), eps=1e-8)
    hist = {'it': [], 'val': []}
    step = iters // setup['nReport']
    t0 = time.time()
    for n in range(iters):
        if evalEvery and n % evalEvery == 0:
            hist['it'].append(n)
            hist['val'].append(rmseTorch(net, Xva, Yva))
        if trial is not None and n > 0 and n % step == 0:
            v = rmseTorch(net, Xva, Yva)
            trial.report(v, n // step)
            if trial.should_prune():
                trial.set_user_attr('iters', n)
                raise optuna.TrialPruned()
        I, theta = genJoule(hp['B'], setup['T'], setup, rngD)
        X, Y = toTorch(makeWindows(I, setup['W']), dtype), toTorch(theta.reshape(-1, 1), dtype)
        loss = torch.mean((net(X) - Y) ** 2)
        opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            gn = torch.sqrt(sum(torch.sum(p.grad ** 2) for p in net.parameters()))
            if gn > 1.0:                                            # gradient clipping (norm 1), as the NumPy code
                for p in net.parameters():
                    p.grad /= gn
        for g in opt.param_groups:
            g['lr'] = hp['lr'] * 0.5 * (1 + np.cos(np.pi * n / iters))
        opt.step()
    hist['time'] = time.time() - t0
    hist['final'] = rmseTorch(net, Xva, Yva)
    if evalEvery:
        hist['it'].append(iters)
        hist['val'].append(hist['final'])
    if trial is not None:
        trial.set_user_attr('iters', iters)

    return net, hist


#######################################################################################################################
# Reference models of part 2
#######################################################################################################################
def fitRC(I, theta):
    """
    This function fits the RC recurrence θ_{n+1} = a θ_n + b i_n² by least squares (2 parameters).
    Inputs:     1) I, theta:    current and rise (T x B x 1)
    Outputs:    1) a, b:        coefficients (-, K/A²)
    """
    A = np.stack([theta[:-1].ravel(), (I[:-1] ** 2).ravel()], axis=1)

    return np.linalg.lstsq(A, theta[1:].ravel(), rcond=None)[0]


def runRC(a, b, I):
    """
    This function runs the RC recurrence from θ_0 = 0 (free run, input only).
    Inputs:     1) a, b:    coefficients
                2) I:       current (T x B x 1)
    Outputs:    1) theta:   rise (T x B x 1)
    """
    theta = np.zeros_like(I)
    for t in range(1, I.shape[0]):
        theta[t] = a * theta[t - 1] + b * I[t - 1] ** 2

    return theta


def quadFeat(Z):
    """
    This function builds the features of a full quadratic model: 1, z_j, z_j z_l (j ≤ l).
    Inputs:     1) Z:       projections (N x m)
    Outputs:    1) F:       features (N x (1 + m + m(m+1)/2))
    """
    m = Z.shape[1]
    iu = np.triu_indices(m)

    return np.hstack([np.ones((Z.shape[0], 1)), Z, (Z[:, :, None] * Z[:, None, :])[:, iu[0], iu[1]]])


#######################################################################################################################
# Optuna
#######################################################################################################################
def runStudy(kind, sSeed, setup, Xva, Yva):
    """
    This function runs one Optuna study with a fixed budget of training iterations (pruned trials count with the
    iterations they used). Search space as hyperparameterOptimisation.py.
    Inputs:     1) kind:        'random', 'TPE' or 'TPE + Hyperband'
                2) sSeed:       seed of the sampler and of the trials
                3) setup:       settings
                4) Xva, Yva:    validation data (tensors)
    Outputs:    1) study:       optuna study (trials with user attribute 'iters')
    """
    if kind == 'random':
        sampler = optuna.samplers.RandomSampler(seed=sSeed)
    else:
        sampler = optuna.samplers.TPESampler(seed=sSeed, n_startup_trials=setup['nStartup'])
    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=setup['nReport'], reduction_factor=3) \
        if kind == 'TPE + Hyperband' else optuna.pruners.NopPruner()
    study = optuna.create_study(direction='minimize', sampler=sampler, pruner=pruner,
                                study_name='%s, seed %d' % (kind, sSeed))       # Hyperband hashes the name
    used = [0]

    def objective(trial):
        hp = {'lr': trial.suggest_float('lr', 1e-4, 1e-1, log=True), 'depth': trial.suggest_int('depth', 1, 3),
              'width': trial.suggest_int('width', 8, 64, log=True), 'B': trial.suggest_int('B', 4, 64, log=True)}
        _, h = trainTorch(hp, setup['iterTrial'], setup, 10000 * sSeed + trial.number, Xva, Yva, trial=trial)
        return h['final']

    def budgetStop(study, trial):
        used[0] += trial.user_attrs.get('iters', 0)
        if used[0] >= setup['budget']:
            study.stop()

    study.optimize(objective, n_trials=1000, callbacks=[budgetStop])

    return study


def curve(study):
    """
    This function computes the best validation RMSE of the completed trials over the cumulated iterations.
    Inputs:     1) study:   optuna study
    Outputs:    1) cum:     cumulated iterations (-)
                2) best:    best validation RMSE so far (K), NaN before the first completed trial
    """
    cum, best, b = [], [], np.nan
    tot = 0
    for t in study.trials:
        tot += t.user_attrs.get('iters', 0)
        if t.state == optuna.trial.TrialState.COMPLETE:
            b = t.value if np.isnan(b) else min(b, t.value)
        cum.append(tot)
        best.append(b)

    return np.array(cum), np.array(best)


#######################################################################################################################
# Main
#######################################################################################################################
def main(setup):
    tStart = time.time()
    W, dflt, f64, f32 = setup['W'], setup['default'], torch.float64, torch.float32
    Ite, thTe = genJoule(setup['nTe'], 2 * setup['T'], setup, np.random.default_rng(setup['seedTe']))
    Iva, thVa = genJoule(setup['nVa'], 2 * setup['T'], setup, np.random.default_rng(setup['seedVa']))
    XteN, YteN = makeWindows(Ite, W), thTe.reshape(-1, 1)
    XvaN, YvaN = makeWindows(Iva, W), thVa.reshape(-1, 1)
    Xte, Yte, Xva, Yva = [toTorch(a, f32) for a in [XteN, YteN, XvaN, YvaN]]
    print('PyTorch %s, Optuna %s, %d CPU threads; task and data as hyperparameterOptimisation.py'
          % (torch.__version__, optuna.__version__, setup['threads']))

    # ==============================================================================
    # 1) PyTorch reproduction
    # ==============================================================================
    print('=' * 100)
    print('1) PyTorch vs. NumPy: default MLP, same initial weights, data and Adam steps, %d iterations, seed %d'
          % (setup['iterFinal'], setup['seed']))
    print('=' * 100)
    parN, hN = trainHP(dflt, setup['iterFinal'], dict(setup, act='SiLU'), setup['seed'], XvaN, YvaN, setup['eval'])
    netT, hT = trainTorch(dflt, setup['iterFinal'], setup, setup['seed'], toTorch(XvaN, f64), toTorch(YvaN, f64),
                          f64, setup['eval'])
    netT32, hT32 = trainTorch(dflt, setup['iterFinal'], setup, setup['seed'], Xva, Yva, f32, setup['eval'])
    dW = max(float(np.max(np.abs(parN['W%d' % (k // 2 + 1)] - netT[k].weight.detach().numpy())))
             for k in range(0, len(netT), 2))
    print('NumPy:            val %.6f K, %.1f s' % (hN['final'], hN['time']))
    print('PyTorch float64:  val %.6f K, %.1f s, max |ΔW| = %.1e after %d steps'
          % (hT['final'], hT['time'], dW, setup['iterFinal']))
    print('PyTorch float32:  val %.6f K, %.1f s, |Δ val| = %.1e K vs. NumPy'
          % (hT32['final'], hT32['time'], abs(hT32['final'] - hN['final'])))

    # ==============================================================================
    # 2) Minimum size
    # ==============================================================================
    print('\n' + '=' * 100)
    print('2) Minimum size: reference models with known structure vs. MLP width (test RMSE)')
    print('=' * 100)
    Ifit, thFit = genJoule(setup['nFit'], setup['T'], setup, np.random.default_rng(setup['seedFit']))
    Xfit, Yfit = makeWindows(Ifit, W), thFit.reshape(-1, 1)
    a, b = fitRC(Ifit, thFit)
    eRC = float(np.sqrt(np.mean((runRC(a, b, Ite) - thTe) ** 2)))
    print('RC recurrence (2 parameters):    a = %.6f (exp(−1/τ) = %.6f), b = %.6f; free-run test RMSE %.1e K'
          % (a, np.exp(-1 / setup['tau']), b, eRC))
    Ff = np.hstack([np.ones((Xfit.shape[0], 1)), Xfit ** 2])
    wF = np.linalg.lstsq(Ff, Yfit, rcond=None)[0]
    eF = float(np.sqrt(np.mean((np.hstack([np.ones((XteN.shape[0], 1)), XteN ** 2]) @ wF - YteN) ** 2)))
    print('filter on i² (%d parameters):    test RMSE %.4f K (only the window truncation a^W = %.3f is left)'
          % (W + 1, eF, np.exp(-W / setup['tau'])))
    lam, V = np.linalg.eigh(Xfit.T @ Xfit / Xfit.shape[0])
    lam, V = lam[::-1], V[:, ::-1]
    cumVar = np.cumsum(lam) / lam.sum()
    m99 = int(np.searchsorted(cumVar, 0.99) + 1)
    print('PCA of the windows: %d of %d directions hold 99 %% of the variance (90 %%: %d)'
          % (m99, W, int(np.searchsorted(cumVar, 0.90) + 1)))
    eQ, pQ = [], []
    for m in setup['mPCA']:
        F = quadFeat(Xfit @ V[:, :m])
        q = np.linalg.lstsq(F, Yfit, rcond=None)[0]
        eQ.append(float(np.sqrt(np.mean((quadFeat(XteN @ V[:, :m]) @ q - YteN) ** 2))))
        pQ.append(m * W + F.shape[1])
        print('quadratic model in %2d directions (%5d parameters): test RMSE %.4f K' % (m, pQ[-1], eQ[-1]))
    eMLP = {1: [], 2: []}
    for L in [1, 2]:
        for N in setup['widths']:
            hp = dict(dflt, depth=L, width=N)
            net, _ = trainTorch(hp, setup['iterFinal'], setup, setup['seed'], Xva, Yva)
            eMLP[L].append(rmseTorch(net, Xte, Yte))
        print('MLP, L = %d: ' % L + ', '.join('N = %d: %.4f' % (N, e) for N, e in zip(setup['widths'], eMLP[L])))
    sl = np.polyfit(np.log(setup['widths'][2:7]), np.log(eMLP[1][2:7]), 1)[0]
    print('Slope of log RMSE vs. log N (L = 1, N = 4 ... 64): %.2f (Barron bound: −0.5)' % sl)

    # ==============================================================================
    # 3) Optuna
    # ==============================================================================
    print('\n' + '=' * 100)
    print('3) Optuna: budget %d iterations per search, at most %d per trial, %d seeds of the search'
          % (setup['budget'], setup['iterTrial'], len(setup['searchSeeds'])))
    print('=' * 100)
    studies = {k: [] for k in COLS}
    for k in COLS:
        for s in setup['searchSeeds']:
            t0 = time.time()
            st = runStudy(k, s, setup, Xva, Yva)
            studies[k].append(st)
            nPr = sum(t.state == optuna.trial.TrialState.PRUNED for t in st.trials)
            print('%-16s seed %d: %2d trials (%2d pruned), best val %.4f K (%s), %.0f s'
                  % (k, s, len(st.trials), nPr, st.best_value,
                     'η = %.1e, %d x %d, B = %d' % (st.best_params['lr'], st.best_params['depth'],
                                                     st.best_params['width'], st.best_params['B']),
                     time.time() - t0))
        bv = [st.best_value for st in studies[k]]
        print('%-16s mean %.4f ± %.4f K over %d searches' % (k, np.mean(bv), np.std(bv), len(bv)))

    # ==============================================================================
    # 4) Importance
    # ==============================================================================
    print('\n' + '=' * 100)
    print('4) Hyperparameter importance (PED-ANOVA) from the %d trials of the random sampler'
          % sum(len(st.trials) for st in studies['random']))
    print('=' * 100)
    pool = optuna.create_study(direction='minimize')
    pool.add_trials([t for st in studies['random'] for t in st.trials])
    imp = optuna.importance.get_param_importances(pool, evaluator=optuna.importance.PedAnovaImportanceEvaluator())
    for k, v in imp.items():
        print('%-6s %.3f' % (k, v))

    # ==============================================================================
    # Final model
    # ==============================================================================
    print('\n' + '=' * 100)
    print('Final models: best trial of each sampler (over all seeds), retrained with %d iterations, tested once'
          % setup['iterFinal'])
    print('=' * 100)
    final = {}
    for k in COLS:
        st = min(studies[k], key=lambda x: x.best_value)
        hp = dict(st.best_params)
        net, h = trainTorch(hp, setup['iterFinal'], setup, setup['seed'], Xva, Yva)
        final[k] = {'hp': hp, 'net': net, 'val': h['final'], 'test': rmseTorch(net, Xte, Yte)}
        print('%-16s η = %.1e, %d x %2d, B = %2d (%5d parameters): val %.4f K, test %.4f K, %.0f s'
              % (k, hp['lr'], hp['depth'], hp['width'], hp['B'], nParam(hp, setup), h['final'],
                 final[k]['test'], h['time']))
    kBest = min(final, key=lambda k: final[k]['val'])
    print('Selected by validation: %s; default (NumPy, same seed): test 0.0136 K' % kBest)

    # ==============================================================================
    # M) Mission profile
    # ==============================================================================
    print('\n' + '=' * 100)
    print('M) Mission profile (mission.py): %d steps, current i = sqrt(P)' % ms.T)
    print('=' * 100)
    Xm = toTorch(makeWindows(np.sqrt(np.append(ms.profile(), 0.0))[:, None, None], W), f32)
    y0 = ms.ref0D(ms.profile(), 1.0 / setup['tau'])
    with torch.no_grad():
        preds = {'MLP (PyTorch), default': netT32(Xm).numpy().ravel() / setup['Rth'],
                 'MLP (PyTorch), Optuna': final[kBest]['net'](Xm).numpy().ravel() / setup['Rth']}
    ms.report(y0, preds)
    ms.save('hyperparameterOptuna', y0=y0, P=ms.profile(), y0D=preds)
    ms.figure('hyperparameterOptuna', ms.profile(), y0, preds)

    # ==============================================================================
    # Plot
    # ==============================================================================
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax[0, 0].semilogy(hN['it'], hN['val'], color='#c9d3dd', lw=5, label='NumPy')
    ax[0, 0].semilogy(hT['it'], hT['val'], '--', color='#1f3b73', label='PyTorch float64')
    ax[0, 0].semilogy(hT32['it'], hT32['val'], ':', color='#b3261e', label='PyTorch float32')
    ax[0, 0].set_xlabel('iteration (-)')
    ax[0, 0].set_ylabel('validation RMSE (K)')
    ax[0, 0].set_title('(a) Same network, same steps: NumPy vs. PyTorch')
    ax[0, 0].legend(fontsize=8)
    for L, c in [(1, '#7a9cc6'), (2, '#1f3b73')]:
        ax[0, 1].loglog([nParam({'depth': L, 'width': N}, setup) for N in setup['widths']], eMLP[L], 'o-', ms=4,
                        color=c, label='MLP, L = %d, N = 1 ... 128' % L)
    ax[0, 1].loglog(pQ, eQ, 's--', ms=4, color='#2e7d32', label='quadratic in m PCA directions')
    ax[0, 1].loglog([W + 1], [eF], 'D', color='#e08a00', label='filter on i² (W + 1)')
    ax[0, 1].loglog([2], [max(eRC, 1e-4)], '*', ms=12, color='#b3261e', label='RC recurrence (2), %.0e K' % eRC)
    ax[0, 1].set_ylim(1e-4, 0.5)
    ax[0, 1].set_xlabel('number of parameters (-)')
    ax[0, 1].set_ylabel('test RMSE (K)')
    ax[0, 1].set_title('(b) Error vs. size: structure beats parameters')
    ax[0, 1].legend(fontsize=7)
    ax[0, 2].loglog(setup['widths'], eMLP[1], 'o-', ms=4, color='#7a9cc6', label='MLP, L = 1')
    ax[0, 2].loglog(setup['widths'], eMLP[2], 'o-', ms=4, color='#1f3b73', label='MLP, L = 2')
    ax[0, 2].loglog(setup['mPCA'], eQ, 's--', ms=4, color='#2e7d32', label='quadratic, m directions')
    nn = np.array([4.0, 64.0])
    ax[0, 2].loglog(nn, eMLP[1][2] * (nn / 4) ** -0.5, ':', color='k', lw=1, label='∝ N^(−1/2) (Barron)')
    ax[0, 2].loglog(nn, eMLP[1][2] * (nn / 4) ** -1.0, '-.', color='k', lw=1, label='∝ N^(−1)')
    ax[0, 2].axvline(m99, color='#9e9e9e', ls=':', lw=1)
    ax[0, 2].text(m99 * 0.95, 0.05, '99 %% of the input\nvariance: m = %d' % m99, fontsize=7, color='#6e6e6e',
                  ha='right')
    ax[0, 2].set_xlabel('neurons per layer N, or directions m (-)')
    ax[0, 2].set_ylabel('test RMSE (K)')
    ax[0, 2].set_title('(c) Error vs. width')
    ax[0, 2].legend(fontsize=7)
    for k in COLS:
        for i, st in enumerate(studies[k]):
            cum, best = curve(st)
            ax[1, 0].semilogy(cum, best, drawstyle='steps-post', color=COLS[k], alpha=1.0 if i == 0 else 0.45,
                              label=k if i == 0 else None)
    ax[1, 0].set_xlabel('cumulated training iterations (-)')
    ax[1, 0].set_ylabel('best validation RMSE so far (K)')
    ax[1, 0].set_title('(d) Optuna searches, %d seeds each' % len(setup['searchSeeds']))
    ax[1, 0].legend(fontsize=8)
    for k, mk in [('random', 'o'), ('TPE', 's')]:
        st = studies[k][0]
        tt = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        sc = ax[1, 1].scatter([t.number for t in tt], [t.params['lr'] for t in tt], c=np.log10([t.value for t in tt]),
                              marker=mk, cmap='RdBu_r', vmin=-2, vmax=-0.5, edgecolors=COLS[k], s=30, label=k)
    ax[1, 1].set_yscale('log')
    ax[1, 1].axvline(setup['nStartup'] - 0.5, color='#9e9e9e', ls=':', lw=1)
    ax[1, 1].set_xlabel('trial number (-); dotted: end of the random start of TPE')
    ax[1, 1].set_ylabel('learning rate η (-)')
    ax[1, 1].set_title('(e) Sampled η, seed %d (colour: log10 val RMSE)' % setup['searchSeeds'][0])
    ax[1, 1].legend(fontsize=8)
    fig.colorbar(sc, ax=ax[1, 1])
    sym = {'lr': 'η', 'depth': 'L', 'width': 'N', 'B': 'B'}
    ax[1, 2].bar([sym[k] for k in imp], list(imp.values()), color='#1f3b73')
    ax[1, 2].set_ylabel('PED-ANOVA importance, normalised (-)')
    ax[1, 2].set_title('(f) Hyperparameter importance (random trials)')
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/figures/hyperparameterOptuna.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print('\nFigure saved: %s, total run time %.0f s' % (out, time.time() - tStart))


#######################################################################################################################
# Run
#######################################################################################################################
if __name__ == '__main__':
    main(setup)
