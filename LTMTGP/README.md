# LT-MTGP

Learning to Transfer in Multi-task Genetic Programming for Multi-output Symbolic Regression


## Structure

```
LTMTGP/
├── Mtask_GP_MTR.py          # experiment entry point
├── M2GP_archive_banzhaf.py  # SymbolicRegressorGP
├── gp1.py                   # GP helpers (evaluate, subtree, crossover)
├── fastbanzhaf.py           # Fast Banzhaf estimation
├── banzhaf/                 # Banzhaf / FastSHAP modules
└── 41480.arff               # dataset (298 features, 16 targets)
```

## Setup

```bash
pip install numpy scipy scikit-learn deap torch pandas kneed liac-arff tqdm
```

## Quick Start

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

k = 0
y_pred = sr.predict_Standard(X_test, gp.compile(sr.top[k][0], sr.pset))
```

## `SymbolicRegressorGP`

| Parameter | Default | Description |
|---|---|---|
| `n_generations` | 100 | number of generations |
| `pop_size` | 100 | sub-population size per task |
| `crossover_prob` | 0.9 | crossover probability |
| `mutation_prob` | 0.1 | mutation probability |

**After training:** `top[i]` (best model), `archive[i]`, `archive_subtree[i]`, `top_features[i]`, `Best_of_individual[i]`.

**Primitives:** `add`, `subtract`, `multiply`, `sqrt`, `inv`. Tree height capped at 10.

## Data

`X`: `(n_samples, n_features)`, `y`: `(n_samples, n_tasks)`.

The sample script loads `41480.arff` and uses the last 16 columns as targets. For your own ARFF file, adjust the split in `Mtask_GP_MTR.py`.

## Notes

- Banzhaf feature selection runs at generation 50 and is the most expensive step.
- Total individuals = `pop_size × n_tasks`.
- PyTorch runs on CPU by default.

## License

`gp1.py` is derived from DEAP (GNU LGPL v3).
