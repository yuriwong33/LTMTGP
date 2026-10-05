# LT-MTGP

Learning to Transfer in Multi-task Genetic Programming for Multi-output Symbolic Regression.

Each output variable is one task with its own GP population. Populations evolve
independently but share genetic material through a dynamic knowledge library,
and each population decides every generation whether to self-evolve or to
transfer knowledge from a related task.

## Structure

```
LTMTGP/
├── Mtask_GP_MTR.py          # experiment entry point
├── M2GP_archive_banzhaf.py  # SymbolicRegressorGP: the LT-MTGP algorithm
├── gp1.py                   # GP helpers (evaluate, subtree extraction, crossover)
├── fastbanzhaf.py           # FastBanzhaf: the amortised Banzhaf explainer
├── banzhaf/
│   ├── surrogate.py         # surrogate model trained on masked inputs
│   ├── tabular_imputers.py  # baseline and marginal imputers
│   └── utils.py             # MaskLayer1d, DatasetRepeat, coalition samplers
└── 41480.arff               # sample dataset (298 inputs, 16 outputs)
```

## Setup

```bash
pip install numpy scipy scikit-learn deap torch pandas kneed liac-arff tqdm
```

## Quick start

```bash
python Mtask_GP_MTR.py
```

```python
from M2GP_archive_banzhaf import SymbolicRegressorGP
from sklearn.model_selection import train_test_split
from deap import gp

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

sr = SymbolicRegressorGP(n_generations=100, pop_size=100, verbose=True)
sr.fit(X_train, y_train)

k = 0                                             # task index
y_pred = sr.predict_Standard(X_test, gp.compile(sr.final_model[k], sr.pset))
```

`X` is `(n_samples, n_features)` and `y` is `(n_samples, n_tasks)`.

## `SymbolicRegressorGP`

| Parameter | Default | Description |
|---|---|---|
| `n_generations` | 100 | number of generations |
| `pop_size` | 100 | sub-population size per task |
| `crossover_prob` | 0.9 | crossover probability |
| `mutation_prob` | 0.1 | mutation probability |
| `verbose` | False | print the DEAP logbook each generation |

After `fit`:

| Attribute | Description |
|---|---|
| `final_model[t]` | best individual of task `t` |
| `top[t]` | same, as a one-element list |
| `archive[t]` | knowledge library of task `t` (up to 50 individuals) |
| `archive_subtree[t]` | transferable subtrees of task `t` |
| `top_features[t]` | important features of task `t`, selected at generation `G/2` |
| `Best_of_individual[t]` | best individual of task `t` at every generation |

## Algorithm

1. **Initialisation.** One population of `pop_size` individuals per task,
   ramped half-and-half, tree height capped at 10.
2. **Bi-space task selection.** The population-semantics matrix and the output
   vector of each task are turned into distributions by a global softmax, each
   divided by its own standard deviation so that the result does not depend on
   the scale of the data. Task relatedness is `1 / (1 + KLD_semantic/2 +
   KLD_output/2)`, and a source task is drawn with probability proportional to
   its relatedness.
3. **Transfer probability.** `KTP[t] = r_tran / (r_tran + r_self + 1e-4)`, where
   each reward combines a best-fitness improvement term and a selection-intensity
   term with weight `alpha[t]`. `alpha` starts at 0.3, is updated by
   `alpha += 0.01 * (r_tran - r_self)` and is kept within `[0.3, 0.7]`.
4. **Knowledge transfer.** Before generation `G/2`, a donor individual is drawn
   from the related task's knowledge library, ranked by its fitness on the
   target task, and crossed with a parent of the current task. After `G/2`, a
   subtree from the related task's subtree library replaces a subtree of the
   parent. Only the offspring bred from the current task's parent is kept.
5. **Feature selection.** At generation `G/2`, a surrogate network is fitted to
   the task archive and a FastBanzhaf explainer estimates per-feature Banzhaf
   values; the important features are those above the knee of the sorted
   importance curve.
6. **Dynamic knowledge library.** The 10 best individuals of each generation
   enter the task archive (capped at 50, duplicates discarded). A subtree is
   added to the subtree library only if every feature at its terminals belongs
   to that task's important-feature set.

**Function set:** `add`, `subtract`, `multiply`, `sqrt(|x|)`, `1/x`.
**Terminal set:** the input features and a random constant in `[-1.0, 1.0)`.
**Fitness:** NRMSE on the training set. **Selection:** tournament, size 7,
with one elite per population.

The Banzhaf estimation operates on tabular inputs only.

## Notes

- Total individuals = `pop_size × n_tasks`.
- PyTorch runs on CPU.

## License

`gp1.py` is derived from DEAP (GNU LGPL v3).
