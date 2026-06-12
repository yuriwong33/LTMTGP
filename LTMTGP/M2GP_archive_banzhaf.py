import numpy as np
import math
import copy
import random
import operator
from deap import base, creator, gp, tools, algorithms
from sklearn.base import BaseEstimator, RegressorMixin
from gp1 import quick_evaluate, quick_evaluate_subtree, cross_archive_random
from scipy.special import kl_div
# import dcor
import torch
from torch.nn import MSELoss
import torch.nn as nn
from banzhaf import Surrogate
from banzhaf.utils import MaskLayer1d
from sklearn.model_selection import train_test_split
from fastbanzhaf import FastBanzhaf
from sklearn import preprocessing
from kneed import KneeLocator

class EnsembleEstimator(BaseEstimator, RegressorMixin):
    def __init__(self, pset, archive):
        self.pset = pset
        self.archive = archive
        # self.task = task
        self.weights = []
        self.estimators = []

        # 初始化时计算权重和创建estimators
        self._setup_ensemble()

    def _setup_ensemble(self):
        """设置ensemble的权重和estimators"""
        all_predictions = []

        for individual in self.archive:
            fitness = individual.fitness.values[0]
            weight = 1.0 / (1.0 + fitness) if fitness > 0 else 1.0
            self.weights.append(weight)

            # 创建individual estimator
            estimator = GPIndividualEstimator(self.pset, individual)
            self.estimators.append(estimator)

        if self.weights:
            total_weight = sum(self.weights)
            self.weights = [w / total_weight for w in self.weights]

    def fit(self, X, y):
        return self

    def predict(self, X):
        """预测方法，返回ensemble结果"""

        # 获取所有estimator的预测
        all_predictions = []
        for estimator in self.estimators:
            pred = estimator.predict(X)
            all_predictions.append(pred)

        # 计算加权平均
        all_predictions = np.array(all_predictions)
        ensemble_pred = np.average(all_predictions, axis=0, weights=self.weights)

        return ensemble_pred




class GPIndividualEstimator(BaseEstimator, RegressorMixin):
    def __init__(self, pset, individual):
        self.pset = pset
        self.individual = individual
        self.func = gp.compile(self.individual, self.pset)

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.array([self.func(*x) for x in X])


class SymbolicRegressorGP(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible class for symbolic regression using DEAP."""

    def __init__(self, n_generations=100, pop_size=100, crossover_prob=0.9, mutation_prob=0.1, n_selected_features=None,
                 verbose=False):
        self.n_generations = n_generations
        self.pop_size = pop_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.n_selected_features = n_selected_features
        self.verbose = verbose
        self.toolbox = base.Toolbox()

    def find_knee_kneed(self, sorted_values):
        """使用kneed库找膝点"""
        x = range(len(sorted_values))
        kl = KneeLocator(x, sorted_values, curve='convex', direction='decreasing')
        knee_point = kl.knee
        if knee_point is None:
            # 如果没有找到膝点，使用第一个显著下降的点
            knee_point = math.ceil(np.log2(self.X.shape[1]))
        return knee_point

    def create_ensemble_individual(self, pset, archive):
        """创建ensemble individual，输出格式与original_model一致"""

        # 创建EnsembleEstimator
        ensemble_estimator = EnsembleEstimator(pset, archive)

        def ensemble_individual(x):
            """
            ensemble individual函数，与original_model格式一致
            Args:
                x: torch.tensor, 输入数据
            Returns:
                torch.tensor: 预测结果，shape为[batch_size, 1]
            """
            # 转换为numpy进行预测
            pred = ensemble_estimator.predict(x.cpu().numpy())

            # 转换回tensor并添加维度
            return torch.tensor(pred, dtype=torch.float32, device=x.device).unsqueeze(1)

        return ensemble_individual

    def pad_array(self, array, length):
        if isinstance(array, float):
            return np.full(length, 1e-10)
        else:
            try:
                return np.pad(array, (0, length - len(array)), 'constant')
            except:
                return np.full(length, 1e-10)

    def extract_unique_features(self, best_I_b):
        index = []
        for i in range(len(best_I_b)):
            if isinstance(best_I_b[i], gp.Terminal):
                if isinstance(best_I_b[i].value, str):
                    tempt = best_I_b[i].value[len("ARG"):]
                    index.append(int(tempt))
        index.sort()
        selected = np.unique(index)

        return selected

    def eaSimple_Elitism(self, population, toolbox, cxpb, mutpb, ngen, stats=None,
                 halloffame=None, verbose=__debug__):

        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])

        # Evaluate the individuals with an invalid fitness
        invalid_ind = [ind for ind in population if not ind.fitness.valid]
        self.sub_population = [0 for k in range(self.y.shape[1])]
        self.history_population = [0 for k in range(self.y.shape[1])]
        offspring = [0 for k in range(self.y.shape[1])]
        self.Best_of_individual = [0 for k in range(self.y.shape[1])]
        self.archive = [0 for k in range(self.y.shape[1])]
        self.feature_combinations = [0 for k in range(self.y.shape[1])]
        self.archive_subtree = [0 for k in range(self.y.shape[1])]
        self.top_features = [0 for k in range(self.y.shape[1])]
        self.mean_importance_scores = [0 for k in range(self.y.shape[1])]
        self.seen_subtrees = [0 for k in range(self.y.shape[1])]
        self.seen_individuals = [0 for k in range(self.y.shape[1])]
        # Elitism = [0 for k in range(self.y.shape[1])]
        for k in range(self.y.shape[1]):
            self.sub_population[k]=[]
            self.history_population[k]=[]
            # offspring[k]=[]
            self.Best_of_individual[k]=[]
            # Elitism[k]=[]
            self.archive[k]=[]
            self.feature_combinations[k] = {}
            self.archive_subtree[k]=[]
            self.top_features[k]=[]
            self.mean_importance_scores[k] = []
            self.seen_subtrees[k] = set()
            self.seen_individuals[k] = set()
        j=0
        for ind in zip(invalid_ind):
            t = math.floor(j/math.floor(self.pop_size))
            if t == self.y.shape[1]:
                t = self.y.shape[1]-1
            ind[0].fitness.values=self.evaluate_individual(ind[0], t)
            self.sub_population[t].append(ind[0])
            j = j+1

    
        record = stats.compile(population) if stats else {}
        logbook.record(gen=0, nevals=len(invalid_ind), **record)
        if verbose:
            print(logbook.stream)

        # self.tr = 0.3
        for i in range(self.y.shape[1]):
            top = tools.selBest(self.sub_population[i], k=1)
            # Elitism[i] = top[0]

        #compute KL between outputs
        KL_y=np.abs(self.y)
        KL_y[KL_y == 0] = 1e-10



        SG=np.zeros((100, self.y.shape[1]))
        # Begin the generational process
        for gen in range(1, ngen + 1):
            if gen<=30:
                alpha=0.3
            elif gen >30 and gen <=70:
                alpha=gen/100
            else:
                alpha=0.7

            kl_divs_current = np.zeros((self.y.shape[1], self.y.shape[1]))
            new_population=[]

            len_invalid=0
            matrices = []
            for k in range(self.y.shape[1]):
                offspring[k]=[]
               
                matrix = np.array([self.pad_array(ind.semantics, self.X.shape[0]) for ind in self.sub_population[k][:100]])
                matrix = np.abs(matrix)
                matrix[matrix == 0] = 1e-10

               
                matrices.append(matrix)


            #compute task relatedness
            task_relatedness = {}
            NP_tran = np.zeros(self.y.shape[1])
            NP_self = np.zeros(self.y.shape[1])
            NS_tran = np.zeros(self.y.shape[1])
            NS_self = np.zeros(self.y.shape[1])
            IRur_tran = np.zeros(self.y.shape[1])
            IRur_self = np.zeros(self.y.shape[1])
            IRbest_self = np.zeros(self.y.shape[1])
            IRbest_tran = np.zeros(self.y.shape[1])
            R_tran = np.zeros(self.y.shape[1])
            R_self = np.zeros(self.y.shape[1])
            if gen ==1:
                KTP = np.full(self.y.shape[1], 0.3)
            # else:
            #     KTP = np.zeros(self.y.shape[1])
            for task in range(self.y.shape[1]):
                relatedness_info = []
                # seen_subtrees = set()
                for other_task in range(self.y.shape[1]):
                    if other_task != task:
                        # compute KL between inds' fitness or semantics
                        kl_divs_ind = np.mean([kl_div(matrices[task][:, col], matrices[other_task][:, col]) for col in
                                           range(matrices[task].shape[1])])

                        
                        # compute KL between outputs
                        kl_divs_y = np.mean([kl_div(KL_y[:, task], KL_y[:, other_task])])
                        # dcor_y=dcor.distance_correlation(self.y[:, task], self.y[:, other_task])

                        relatedness_info.append((other_task, 1/(1+alpha*kl_divs_ind+(1-alpha)*kl_divs_y)))
                        # relatedness_info.append((other_task, 0.5 * dcor_pop + 0.5 * dcor_y))
                total_relatedness = sum(value for _, value in relatedness_info)
                relatedness_info = [(other_task, value / total_relatedness) for other_task, value in relatedness_info]
                task_relatedness[task] = relatedness_info

                task_prob = {}
                for task, relatedness_list in task_relatedness.items():
                    total_relatedness = sum([item[1] for item in relatedness_list])  # 计算总和
                    prob_list = [(item[0], item[1] / total_relatedness) for item in relatedness_list]  # 计算概率
                    task_prob[task] = prob_list

                values = [item[0] for item in task_prob[task]]
                weights = np.array([np.nan_to_num(item[1], nan=1/len(values)) for item in task_prob[task]], dtype=float)
                weights_sum = weights.sum()
                if weights_sum <= 0:
                    weights = np.full(len(values), 1.0 / len(values))
                else:
                    weights = weights / weights_sum

                len_sub_population = self.pop_size
                offspring_selected = toolbox.select(self.sub_population[task], len_sub_population)
                clone_offspring = copy.deepcopy(offspring_selected)
                clone_offspring_mut = copy.deepcopy(offspring_selected)

                offspring[task] = []

                if KTP[task] == 0:
                    KTP[task]=0.3
                for j in range(int(len_sub_population)):
                    if len(offspring[task])>=90:
                        break
                    else:
                        if random.random() < cxpb:
                            if random.random() <= KTP[task]:
                                # crossover
                                parent_a = toolbox.select(self.sub_population[task], 1)
                                parent_a_copy=copy.deepcopy(parent_a)
                                random_t=np.random.choice(values, p=weights)
                               
                                parent_b = toolbox.select(self.sub_population[random_t], 1)
                                parent_b_copy = copy.deepcopy(parent_b)

                                
                                if gen>50:
                                    if self.archive_subtree[random_t]==[]:
                                        child_a, child_b = toolbox.mate(parent_a_copy[0], parent_b_copy[0])
                                    else:
                                        
                                        # target tournament selection
                                        parents=tools.selRandom(self.archive_subtree[random_t], 7)

                                        for len_subtree in range(len(parents)):
                                                parents[len_subtree].fitness.values = math.sqrt(np.mean((self.y[:, task] - parents[len_subtree].semantics) ** 2)) / (
                                                                                     self.y[:, task].max() - self.y[:, task].min()),

                                        parent_cross = tools.selBest(parents, k=1)
                                        child_a = cross_archive_random(parent_a_copy[0], parent_b_copy[0], parent_cross[0])

                                    # del child_a.fitness.values
                                else:
                                    parents_b = tools.selRandom(self.sub_population[random_t], 7)
                                    parents_b_copy = copy.deepcopy(parents_b)
                                    for len_subtree in range(len(parents_b_copy)):
                                            parents_b_copy[len_subtree].fitness.values = math.sqrt(
                                                np.mean((self.y[:, task] - parents_b_copy[len_subtree].semantics) ** 2)) / (
                                                                                          self.y[:, task].max() - self.y[:,
                                                                                                                  task].min()),
                                    parent_b_cross = tools.selBest(parents_b_copy, k=1)
                                    child_a, child_b = toolbox.mate(parent_a_copy[0], parent_b_cross[0])
                                    # child_a = parent_b_cross[0]

                                del child_a.fitness.values

                                child_a.id=1
                                offspring[task].append(child_a)
                                

                                # offspring[task].append(child_b)
                            else:
                                parent_a = copy.deepcopy(clone_offspring[j])
                                try:
                                    parent_b = copy.deepcopy(clone_offspring[j + 1])
                                    j = j+1
                                except:
                                    continue
                                child_a, child_b = toolbox.mate(parent_a, parent_b)
                                child_a.id=0
                                child_b.id=0

                                del child_a.fitness.values, child_b.fitness.values
                                offspring[task].append(child_a)
                                offspring[task].append(child_b)
                        
                # mutation
                for i in range(len_sub_population):
                    if random.random() < mutpb:
                            parent = toolbox.select(clone_offspring_mut, 1)
                            selected_parent = copy.deepcopy(parent)
                            selected_parent, = toolbox.mutate(selected_parent[0])
                            del selected_parent.fitness.values
                            offspring[task].append(selected_parent)

                invalid_ind = [ind for ind in offspring[task] if not ind.fitness.valid]
                for ind in zip(invalid_ind):
                        ind[0].fitness.values = self.evaluate_individual(ind[0], task)
                        len_invalid = len_invalid+1
                

                #Elitism
                elitism=tools.selBest(self.sub_population[task], k=1)
                for i in range(len(elitism)):
                    offspring[task].append(elitism[i])
                # offspring[task] = tools.selBest(offspring[task], k=len_sub_population)
                if int(len_sub_population-len(offspring[task]))>0:
                    rest=toolbox.select(self.sub_population[task], int(len_sub_population-len(offspring[task])))
                    for i in range(int(len_sub_population-len(offspring[task]))):
                        offspring[task].append(rest[i])
                best_id_0 = min((ind for ind in offspring[task] if ind.id == 0), key=lambda ind: ind.fitness.values[0], default=None)
                best_id_1 = min((ind for ind in offspring[task] if ind.id == 1), key=lambda ind: ind.fitness.values[0],
                                default=None)

                if best_id_0 is None:
                    IRbest_self[task] = 0
                else:
                    IRbest_self[task]=max((elitism[0].fitness.values[0]-best_id_0.fitness.values[0])/elitism[0].fitness.values[0], 0)

                if best_id_1 is None:
                    IRbest_tran[task] = 0
                else:
                    IRbest_tran[task]=max((elitism[0].fitness.values[0]-best_id_1.fitness.values[0])/elitism[0].fitness.values[0], 0)

                offspring_success=toolbox.select(offspring[task], len_sub_population)
                for i in range(len_sub_population):
                        if offspring[task][i].id == 0:
                            NP_self[task]=NP_self[task]+1
                        else:
                            NP_tran[task]=NP_tran[task]+1
                        if offspring_success[i].id ==0:
                            NS_self[task] = NS_self[task] + 1
                        else:
                            NS_tran[task] = NS_tran[task] + 1
                IRur_tran[task] = NS_tran[task]/NP_tran[task]
                IRur_self[task] = NS_self[task]/NP_self[task]

                R_tran[task] = 0.5 * IRbest_tran[task]+0.5 * IRur_tran[task]
                R_self[task] = 0.5 * IRbest_self[task] + 0.5 * IRur_self[task]

                if R_self[task] ==0:
                    SG[gen-1, task]=1

                if gen >= 5:
                    rows_to_check = SG[gen - 5:gen, task]
                    all_one = np.all(rows_to_check == 1)
                    if all_one:
                        KTP[task]=0.3
                    else:
                        KTP[task] = R_tran[task] / (R_tran[task] + R_self[task] + 0.0001)
                else:
                    KTP[task] = R_tran[task]/(R_tran[task]+R_self[task]+0.0001)

                self.sub_population[task] = offspring[task]
                self.history_population[task].append(self.sub_population[task])

                top_10=tools.selBest(self.sub_population[task], k=10)
                
                unique_top_10=[]
                for ind in zip(top_10):
                    ind_str = str(ind[0])
                    if ind_str not in self.seen_individuals[task]:
                        self.seen_individuals[task].add(ind_str)
                        # new_unique_ind.append(ind[0])

                    # ind = list(ind)
                        self.archive[task].append(ind[0])
                        unique_top_10.append(ind[0])

                #only store top 50 inds
                if len(self.archive[task]) > 50:
                    self.archive[task]=tools.selBest(self.archive[task], k=50)

                if gen == 50:
                    #compute ensemble individual
                    ensemble_model = self.create_ensemble_individual(self.pset, self.archive[task])
                    X_train_surr, X_val_surr, Y_train_surr, Y_val_surr = train_test_split(
                        self.X, self.y, test_size=0.2, random_state=0)
                    num_features = X_train_surr.shape[1]

                    device = torch.device('cpu')
                    # Create surrogate model
                    surr = nn.Sequential(
                        MaskLayer1d(value=0, append=True),
                        nn.Linear(2 * num_features, 256),
                        nn.ELU(inplace=True),
                        nn.Dropout(p=0.2),
                        nn.Linear(256, 256),
                        nn.ELU(inplace=True),
                        nn.Dropout(p=0.2),
                        nn.Linear(256, 1)).to(device)
                    surrogate = Surrogate(surr, num_features)
                    # Train
                    surrogate.train_original_model(
                        X_train_surr,
                        X_val_surr,
                        ensemble_model,
                        batch_size=64,
                        max_epochs=100,
                        loss_fn=MSELoss(),
                        validation_samples=int(X_val_surr.shape[0] / 2),
                        validation_batch_size=X_val_surr.shape[0],
                        # verbose=True
                        # optimizer_params={'weight_decay': 1e-5}  # 添加正则化
                    )

                    # Create explainer model
                    explainer = nn.Sequential(
                        nn.Linear(num_features, 256),
                        nn.ReLU(inplace=True),
                        nn.Linear(256, 256),  # 增加层数和神经元数量
                        nn.ReLU(inplace=True),
                        nn.Linear(256, 128),
                        nn.ReLU(inplace=True),
                        nn.Linear(128, num_features)).to(device)

                    # Set up FastSHAP object
                    fastshap = FastBanzhaf(explainer, surrogate, normalization='additive',
                                        link=nn.Identity())

                    # Train
                    fastshap.train(
                        X_train_surr,
                        X_val_surr,
                        batch_size=16,
                        num_samples=32,
                        max_epochs=200,
                        validation_samples=int(X_val_surr.shape[0] / 2),
                        # verbose=True
                        )

                    banzhaf_values = []
                    for i in range(len(self.X)):
                        x = self.X[i:i + 1]
                        banzhaf_values.append(fastshap.shap_values(x)[0])

                    all_banzhaf_values = np.array(banzhaf_values)
                    banzhaf_values = all_banzhaf_values.reshape(self.X.shape[0], self.X.shape[1])
                    normalize = preprocessing.normalize(np.abs(banzhaf_values))
                    self.mean_importance_scores[task] = np.mean(normalize, axis=0)

                    #knee point-based feature selection
                    self.sorted_indices = np.argsort(self.mean_importance_scores[task])[::-1]
                    self.sorted_values = self.mean_importance_scores[task][self.sorted_indices]
                    knee_point = self.find_knee_kneed(self.sorted_values)
                    selected_features = self.sorted_indices[:knee_point + 1]

                    self.top_features[task] = sorted(selected_features)
                    for i in range(len(self.archive[task])):
                        y_pred, y_pred_subtree = quick_evaluate_subtree(self.archive[task][i], self.pset, self.X)
                        flag=False
                        for j in range(len(y_pred_subtree)):
                            if y_pred_subtree[j][0]!=0:
                                subtree=self.archive[task][i][self.archive[task][i].searchSubtree(y_pred_subtree[j][0])]
                            if len(y_pred_subtree)==1:
                                subtree=self.archive[task][i][self.archive[task][i].searchSubtree(y_pred_subtree[j][0])]
                            for k in range(len(subtree)):
                                if isinstance(subtree[k], gp.Terminal):
                                    if isinstance(subtree[k].value, str):
                                        tempt = int(subtree[k].name[len("ARG"):])
                                        if tempt not in self.top_features[task]:
                                            flag=True
                                            break
                            if flag == False:
                                subtree=creator.Individual(subtree)

                                subtree_str=str(subtree)
                                if subtree_str not in self.seen_subtrees[task]:
                                    self.seen_subtrees[task].add(subtree_str)
                                    subtree.semantics=y_pred_subtree[j][1]
                                   
                                    self.archive_subtree[task].append(subtree)



                if gen > 50:
                    for i in range(len(unique_top_10)):
                        y_pred, y_pred_subtree = quick_evaluate_subtree(unique_top_10[i], self.pset, self.X)
                        flag=False
                        for j in range(len(y_pred_subtree)):
                            if y_pred_subtree[j][0]!=0:
                                subtree=unique_top_10[i][unique_top_10[i].searchSubtree(y_pred_subtree[j][0])]
                            for k in range(len(subtree)):
                                if isinstance(subtree[k], gp.Terminal):
                                    if isinstance(subtree[k].value, str):
                                        tempt = int(subtree[k].name[len("ARG"):])
                                        if tempt not in self.top_features[task]:
                                            flag=True
                                            break
                            if flag == False:
                                subtree=creator.Individual(subtree)

                                subtree_str=str(subtree)
                                if subtree_str not in self.seen_subtrees[task]:
                                    self.seen_subtrees[task].add(subtree_str)
                                    subtree.semantics=y_pred_subtree[j][1]
                                    self.archive_subtree[task].append(subtree)

                for i in range(len(self.sub_population[task])):
                    new_population.append(self.sub_population[task][i])


            # Append the current generation statistics to the logbook
            record = stats.compile(new_population) if stats else {}
            logbook.record(gen=gen, nevals= len_invalid, **record)
            if verbose:
                print(logbook.stream)

            # Store best-of-individual in every generation
            for i in range(self.y.shape[1]):
                top = tools.selBest(self.sub_population[i], k=1)
                self.Best_of_individual[i].append(top[0])

            #store current kl_divs
            kl_divs_prev=kl_divs_current

        return new_population, logbook





    def fit(self, X, y):
        self.X = X
        self.y = y
        # Define primitive set
        pset = gp.PrimitiveSet("MAIN", X.shape[1])
        self.add_functions_to_pset(pset)
        pset.addEphemeralConstant("rand101", lambda: np.random.randint(-1, 1))
        self.pset = pset
        # self.X_valid = X_valid
        # self.y_valid = y_valid

        # Define individual and population
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,), id=None)

        class PrimitiveTreeCopy(gp.PrimitiveTree):

            def __deepcopy__(self, memo):
                new_content = copy.deepcopy(self[:], memo)
                new_instance = self.__class__(new_content)
                new_instance.__dict__.update(copy.deepcopy(self.__dict__, memo))
                return new_instance

        creator.create("Individual", PrimitiveTreeCopy, fitness=creator.FitnessMin, id=None)
        self.define_toolbox()

        # Initialize population
        pop = self.toolbox.population(n=self.pop_size*self.y.shape[1])

        # Define the statistics
        stats_fit = tools.Statistics(lambda ind: ind.fitness.values)
        stats_size = tools.Statistics(lambda ind: ind.height)
        mstats = tools.MultiStatistics(fitness=stats_fit, size=stats_size)
        mstats.register("avg", np.mean)
        mstats.register("std", np.std)
        mstats.register("min", np.min)
        mstats.register("max", np.max)

        # Store top 10% individuals
        hof = tools.HallOfFame(1)

        # Run GP algorithm for full set of features
        
        self.eaSimple_Elitism(pop, self.toolbox, cxpb=self.crossover_prob, mutpb=self.mutation_prob,
                                ngen=self.n_generations, stats=mstats, halloffame=hof, verbose=self.verbose)

        #Obtain the best model based on standard GP
        self.top = [0 for k in range(self.y.shape[1])]
        self.final_model = [0 for k in range(self.y.shape[1])]
        #
       
        for i in range(self.y.shape[1]):
            self.top[i]=tools.selBest(self.sub_population[i], k=1)
            self.final_model[i] = self.top[i][0]


        return self

    def evaluate_individual(self, individual, t):
        y_pred = quick_evaluate(individual, self.pset, self.X)
        individual.semantics = y_pred
        return math.sqrt(np.mean((self.y[:, t] - y_pred) ** 2))/(self.y[:, t].max()-self.y[:, t].min()),

    def KL_divergency(self, task1, task2, i, j):
        kl_divergences_mean = {}
        divergences = [kl_divergence(task1[:, col], task2[:, col]) for col in range(task1.shape[1])]
        kl_divergences_mean[f'task {i} vs task {j}'] = np.mean(divergences)
        return kl_divergences_mean

   
    def add_functions_to_pset(self, pset):
        pset.addPrimitive(np.add, 2)
        pset.addPrimitive(np.subtract, 2)
        pset.addPrimitive(np.multiply, 2)
        pset.addPrimitive(self.sqrt, 1)
        pset.addPrimitive(self.inv, 1)

    def inv(self, x):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(x) > 0, np.divide(1, x), 1)

    def protectedDiv(self, x1, x2):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(x2) > 0, np.divide(x1, x2), 1)

    def sqrt(self, x):
        return np.sqrt(np.abs(x))

    def define_toolbox(self):
        self.toolbox = base.Toolbox()
        self.toolbox.register("expr", gp.genHalfAndHalf, pset=self.pset, min_=2, max_=6)
        self.toolbox.register("individual", tools.initIterate, creator.Individual, self.toolbox.expr)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("mate", gp.cxOnePoint)
        self.toolbox.register("expr_mut", gp.genFull, min_=0, max_=10)
        self.toolbox.register("mutate", gp.mutUniform, expr=self.toolbox.expr_mut, pset=self.pset)
        self.toolbox.register("select", tools.selTournament, tournsize=7)
        self.toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=10))
        self.toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=10))

    def predict_Standard(self, X, func):
        y_pred = []
        for row in X:
            try:
                y_pred.append(func(*row))
            except:
                y_pred.append(np.nan)
        return y_pred


