# from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
from M2GP_archive_banzhaf import SymbolicRegressorGP
from deap import gp
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import math
import time
import random
import csv
import openml
import sys
import arff


with open(f'41480.arff', 'r', encoding='utf-8') as f:

    arff_text = f.read()
    arff_data = arff.ArffDecoder().decode(arff_text)

    cols = [attr[0] for attr in arff_data['attributes']]
    df = pd.DataFrame(arff_data['data'], columns=cols)

    X = df.iloc[:, :-16].astype('float32').values
    y = df.iloc[:, -16:].astype('float32').values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)


start_CPU=time.process_time()
start_Wall=time.perf_counter()
sr = SymbolicRegressorGP(n_generations=100, verbose=True)
sr.fit(X_train, y_train)
end_CPU=time.process_time()
end_Wall=time.perf_counter()

NRMSE_standard=[]
NRMSE_standard_train=[]
model_size=[]
DF_size=[]
F_size=[]
tree=[]
NRMSE_test_evolution = [0 for k in range(y.shape[1])]
NRMSE_train_evolution = [0 for k in range(y.shape[1])]
for k in range(y.shape[1]):
    NRMSE_test_evolution[k] = []
    NRMSE_train_evolution[k] = []

for i in range(y_train.shape[1]):
    y_pred_test = sr.predict_Standard(X_test, gp.compile(sr.top[i][0], sr.pset))
    y_pred_standard_training = sr.predict_Standard(X_train, gp.compile(sr.top[i][0], sr.pset))
    NRMSE_standard.append(math.sqrt(np.mean((y_test[:, i] - y_pred_test) ** 2)) / (y_test[:, i].max() - y_test[:, i].min()))
    NRMSE_standard_train.append(math.sqrt(np.mean((y_train[:, i] - y_pred_standard_training) ** 2)) / (
                y_train[:, i].max() - y_train[:, i].min()))

    for j in range(len(sr.Best_of_individual[i])):
        evolution = gp.compile(sr.Best_of_individual[i][j], sr.pset)
        evolution_pred = sr.predict_Standard(X_test, evolution)
        evolution_train = sr.predict_Standard(X_train, evolution)
        NRMSE_test_evolution[i].append(math.sqrt(np.mean((y_test[:, i] - evolution_pred) ** 2)) / (y_test[:, i].max() - y_test[:, i].min()))
        NRMSE_train_evolution[i].append(math.sqrt(np.mean((y_train[:, i] - evolution_train) ** 2)) / (y_train[:, i].max() - y_train[:, i].min()))


time_1=[]
time_1.append(end_CPU-start_CPU)


