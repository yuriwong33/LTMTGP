"""Run LT-MTGP on a multi-output regression dataset.

The sample dataset 41480.arff (OES10) has 298 inputs and 16 outputs; adjust
N_OUTPUTS and the file name for your own ARFF file.
"""
import math
import time

import arff
import numpy as np
import pandas as pd
from deap import gp
from sklearn.model_selection import train_test_split

from M2GP_archive_banzhaf import SymbolicRegressorGP

DATA_FILE = '41480.arff'
N_OUTPUTS = 16

with open(DATA_FILE, 'r', encoding='utf-8') as f:
    arff_data = arff.ArffDecoder().decode(f.read())
cols = [attr[0] for attr in arff_data['attributes']]
df = pd.DataFrame(arff_data['data'], columns=cols)
X = df.iloc[:, :-N_OUTPUTS].astype('float32').values
y = df.iloc[:, -N_OUTPUTS:].astype('float32').values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)

start_cpu, start_wall = time.process_time(), time.perf_counter()
sr = SymbolicRegressorGP(n_generations=100, pop_size=100, verbose=True)
sr.fit(X_train, y_train)
cpu_time = time.process_time() - start_cpu
wall_time = time.perf_counter() - start_wall


def nrmse(y_true, y_pred):
    y_pred = np.nan_to_num(np.asarray(y_pred, dtype=float),
                           nan=1e10, posinf=1e10, neginf=-1e10)
    return math.sqrt(np.mean((y_true - y_pred) ** 2)) / (y_true.max() - y_true.min())


print(f'\nCPU time {cpu_time:.1f}s, wall time {wall_time:.1f}s')
print(f'{"output":>8}{"train NRMSE":>14}{"test NRMSE":>13}')
train_scores, test_scores = [], []
for i in range(N_OUTPUTS):
    model = gp.compile(sr.final_model[i], sr.pset)
    tr = nrmse(y_train[:, i], sr.predict_Standard(X_train, model))
    te = nrmse(y_test[:, i], sr.predict_Standard(X_test, model))
    train_scores.append(tr)
    test_scores.append(te)
    print(f'{"O" + str(i + 1):>8}{tr:>14.4f}{te:>13.4f}')
print(f'{"mean":>8}{np.mean(train_scores):>14.4f}{np.mean(test_scores):>13.4f}')
