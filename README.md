# AI-Learning

A learning log on neural networks for **thermal models**. Each script asks one question. It trains a model on data from an exact physical reference: a copper heat spreader, a single RC element, and a chip with Joule heating. It reports how well the model works and why. The scripts are mostly written from scratch in NumPy. The log explains the idea, the math and the results of every script.

## Repository layout

| Folder | Content |
|---|---|
| `src/<Topic>/` | One script per topic: DNN, LSTM, CNN, ConvLSTM, TRA (Transformer), PINN, FNO, GAN, SAM, ACT, HPO, LOC, BEN |
| `src/physics.py`, `src/auxilary.py` | Exact references (RC element, Foster and FV network), Adam, data helpers |
| `src/Profile/` | Common mission profile and the comparison of all models (`mission.py`, `missionCompare.py`) |
| `results/figures/` | Figures written by the scripts (used by the log, slides and paper) |
| `questions/` | Answer scripts for the questions at the end of every subchapter |
| `docu/report/` | Learning log (LaTeX, `learningLog.pdf`) |
| `docu/lecture/` | Lecture slides (Beamer, `aiLecture.pdf`) |
| `docu/paper/` | IEEE journal-style article (`aiThermalPaper.pdf`) |

## Quick start

```bash
pip install numpy matplotlib                # all NumPy scripts
pip install torch optuna                    # only src/HPO/hyperparameterOptuna.py and src/BEN/jouleBenchmark.py
python -m src.DNN.dnnBasics                 # run any script from the repository root
python -m src.PINN.pinnBasics
```

Each script prints a short report and writes its figure to `results/figures/`. Run times range from seconds to about 30 min on a CPU; the run time is listed on the script card in the log.

To build the documents, run `pdflatex` and `bibtex`, then `pdflatex` twice, in `docu/report`, `docu/lecture` or `docu/paper`.

## Contents of the log

| Chapter | Topic |
|---|---|
| 1–3 | Concepts of ML, mathematical preliminaries (gradient descent, backpropagation), physics (Joule heating, heat equation, Foster/RC networks, mission profile) |
| 4 | Classical deep learning: MLP, LSTM, CNN in time and space, ConvLSTM |
| 5 | Advanced: Transformer, PINN (field and 0D with data + physics loss), FNO, GAN |
| 6 | Training: flat minima/SAM, activation functions, hyperparameter optimisation, local losses |
| 7 | Comparison on one mission profile and the Joule benchmark (chip with R(T), two time constants) |

## Main results

- **Structure beats size.** On the Joule benchmark a grey box with 5 physical parameters is two orders of magnitude more accurate than networks with 2,000–20,000 weights. It is also the only model that stays right beyond the training current.
- **Physics in the loss works if the physics is right.** For one RC element, the ODE residual as a loss replaces most of the labels: 4.5 mK against 89 mK for data only. With a resistance that is 20 % wrong, the error rises to 97 mK.
- **Memory has to match the slowest time constant.** A window shorter than about 5τ loses heat that is still stored. Recurrent states, dilated convolutions or a physical model fix this, but a larger network does not.

## Licence

See [LICENSE](LICENSE).
