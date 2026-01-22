from random import uniform, random, choice, randint
from mealpy.root import Root
from copy import deepcopy
from numpy import zeros, any, where
import numpy as np

class ImprovedBaseSMO(Root):

    """ Spider Monkey Optimization """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True,
                 epoch=700, pop_size=50):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size
        self.LocalLimit = problem_size * pop_size
        self.GlobalLimit = pop_size
        self.member = 10
        self.MG = int(pop_size / self.member)
        self.pr = 0.1
        self.LocalLimitCount = zeros(int(self.pop_size / self.member))
        self.GlobalLimitCount = 0

    def create_group(self, pop, member):
        idx, group = 0, []
        for g in range(self.MG):
            if g != int(self.pop_size / member) - 1:
                group.append(pop[idx:idx + member])
                idx += member
            else:
                group.append(pop[idx:])
        return group



    def train(self):
        pop = [self.create_solution() for _ in range(self.pop_size)]
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)
        groups = self.create_group(pop, self.member)
        l_best = [self.get_global_best_solution(i, self.ID_FIT, self.ID_MIN_PROB) for i in groups]

        ######### updated Equation2: Cross over and mutation ###############
        def crossover(a, b, crossover_point):
            a1 = a[:]
            b1 = b[:]
            for i in range(crossover_point):
                a1[i], b1[i] = b1[i], a1[i]
            return [a1, b1]
        def arithmetic_crossover():
            a = [0] * 10
            b = [1] * 10
            population = [a, b]
            population += crossover(a, b, 1)
            return population
        arith_crossover = arithmetic_crossover()
        arith_crossover = (np.mean(arith_crossover, axis=0))

        def _levy(dim, n):
            _beta = 1.5
            _sigma = 0.6966
            _eps = 1e-8
            r1 = np.random.normal(size=(n, dim))
            r2 = np.random.normal(size=(n, dim))
            return 0.01 * ((r1 * _sigma) / np.power(np.abs(r2), 1.0 / _beta))

        for epoch in range(self.epoch):
            # Local
            for id_grp, group in enumerate(groups):
                for id_mky, mky in enumerate(group):
                    pos_new = zeros(self.problem_size)
                    for id_dim, pos in enumerate(mky[self.ID_POS]):
                        if random() >= self.pr:
                            ######### updated Equation1: ISMO ###############
                            Levy_B = np.mean(_levy(1, len(pos_new)))
                            pos_new[id_dim] = pos + random() * (l_best[id_grp][self.ID_POS][id_dim] - pos) + \
                                              uniform(-1, 1) * (choice(group)[self.ID_POS][id_dim] - pos)+Levy_B  ######## new Equation
                        else:
                            pos_new[id_dim] = pos
                    pos_new = self.amend_position_random_faster(pos_new)
                    fit_new = self.get_fitness_position(pos_new)
                    if fit_new < mky[self.ID_FIT]:
                        groups[id_grp][id_mky] = [pos_new, fit_new]
                    elif l_best[id_grp][self.ID_FIT] == mky[self.ID_FIT]:
                        self.LocalLimitCount[id_grp] += 1

            l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, l_best[id_]) for id_, i in enumerate(groups)]

            prob = [mky[self.ID_FIT] for group in groups for mky in group]
            prob_sum = sum(prob)*np.mean(arith_crossover)
            prob = self.create_group([i / prob_sum for i in prob], self.member)
            # Global
            for id_grp, group in enumerate(groups):
                for id_mky, mky in enumerate(group):
                    if random() < prob[id_grp][id_mky]:
                        id_dim = randint(0, self.problem_size - 1)
                        pos_new = deepcopy(mky[self.ID_POS])
                        pos_new[id_dim] = pos_new[id_dim] + random() * (g_best[self.ID_POS][id_dim] - pos_new[id_dim])\
                                          + uniform(-1, 1) * (choice(group)[self.ID_POS][id_dim] - pos_new[id_dim])
                        pos_new = self.amend_position_random_faster(pos_new)
                        fit_new = self.get_fitness_position(pos_new)
                        if fit_new < mky[self.ID_FIT]:
                            groups[id_grp][id_mky] = [pos_new, fit_new]
                        elif l_best[id_grp][self.ID_FIT] == mky[self.ID_FIT]:
                            self.LocalLimitCount[id_grp] += 1
                        if g_best[self.ID_FIT] == mky[self.ID_FIT]:
                            self.GlobalLimitCount += 1
            # Local and Global position
            l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, l_best[id_]) for id_, i in enumerate(groups)]
            g_best = self.update_global_best_solution([j for i in groups for j in i], self.ID_MIN_PROB, g_best)
            # Local Decision Phase
            if any(where(self.LocalLimitCount > self.LocalLimit)):
                id_local = where(self.LocalLimitCount > self.LocalLimit)
                self.LocalLimitCount[id_local] = 0
                for local in id_local:
                    for id_mky, mky in enumerate(groups[local]):
                        pos_new = zeros(self.problem_size)
                        for id_dim, pos in enumerate(mky[self.ID_POS]):
                            ######## cauchy mutation ######
                            from scipy.stats import cauchy
                            numargs = cauchy.numargs
                            [] = [0.6, ] * numargs
                            rv = cauchy()
                            mut_pos_ = np.linspace(0, np.minimum(rv.dist.b, pos_new[int(self.problem_size)]))
                            if random() >= self.pr:
                                pos_new[id_dim] = self.lb[0] + random() * (self.ub[0] - self.lb[0])
                            else:
                                pos_new[id_dim] = pos + random() * (g_best[self.ID_POS][id_dim] - pos) + random() * \
                                                  (pos - choice(l_best)[self.ID_POS][id_dim])
                        pos_new = self.amend_position_random_faster(pos_new)
                        fit_new = self.get_fitness_position(pos_new)
                        if fit_new < mky[self.ID_FIT]:
                            groups[local][id_mky] = [pos_new, fit_new]
                        elif l_best[local][self.ID_FIT] == mky[self.ID_FIT]:
                            self.LocalLimitCount[local] += 1
                        if g_best[self.ID_FIT] == mky[self.ID_FIT]:
                            self.GlobalLimitCount += 1
            if self.GlobalLimitCount > self.GlobalLimit:
                self.GlobalLimitCount = 0
                if len(groups) < self.MG:
                    pop = [j for i in groups for j in i]
                    groups = self.create_group(pop, 4)
                    l_best = [self.get_global_best_solution(i, self.ID_FIT, self.ID_MIN_PROB) for i in groups]
                    # l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, l_best[id_]) for id_, i in enumerate(groups)]
                else:
                    groups = [[j for i in groups for j in i]]
                    l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, g_best) for id_, i in enumerate(groups)]
            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT], self.loss_train


class BaseSMO(Root):
    """ Spider Monkey Optimization """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True,
                 epoch=700, pop_size=50):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size
        self.LocalLimit = problem_size * pop_size
        self.GlobalLimit = pop_size
        self.member = 10
        self.MG = int(pop_size / self.member)
        self.pr = 0.1
        self.LocalLimitCount = zeros(int(self.pop_size / self.member))
        self.GlobalLimitCount = 0

    def create_group(self, pop, member):
        idx, group = 0, []
        for g in range(self.MG):
            if g != int(self.pop_size / member) - 1:
                group.append(pop[idx:idx + member])
                idx += member
            else:
                group.append(pop[idx:])
        return group

    def train(self):
        pop = [self.create_solution() for _ in range(self.pop_size)]
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)
        groups = self.create_group(pop, self.member)
        l_best = [self.get_global_best_solution(i, self.ID_FIT, self.ID_MIN_PROB) for i in groups]

        def _levy(dim, n):
            _beta = 1.5
            _sigma = 0.6966
            _eps = 1e-8
            r1 = np.random.normal(size=(n, dim))
            r2 = np.random.normal(size=(n, dim))
            return 0.01 * ((r1 * _sigma) / np.power(np.abs(r2), 1.0 / _beta))

        for epoch in range(self.epoch):
            # Local
            for id_grp, group in enumerate(groups):
                for id_mky, mky in enumerate(group):
                    pos_new = zeros(self.problem_size)
                    for id_dim, pos in enumerate(mky[self.ID_POS]):
                        if random() >= self.pr:
                            pos_new[id_dim] = pos + random() * (l_best[id_grp][self.ID_POS][id_dim] - pos) + \
                                              uniform(-1, 1) * (choice(group)[self.ID_POS][
                                                                    id_dim] - pos)
                        else:
                            pos_new[id_dim] = pos
                    pos_new = self.amend_position_random_faster(pos_new)
                    fit_new = self.get_fitness_position(pos_new)
                    if fit_new < mky[self.ID_FIT]:
                        groups[id_grp][id_mky] = [pos_new, fit_new]
                    elif l_best[id_grp][self.ID_FIT] == mky[self.ID_FIT]:
                        self.LocalLimitCount[id_grp] += 1

            l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, l_best[id_]) for id_, i in
                      enumerate(groups)]

            prob = [mky[self.ID_FIT] for group in groups for mky in group]
            prob_sum = sum(prob)
            prob = self.create_group([i / prob_sum for i in prob], self.member)
            # Global
            for id_grp, group in enumerate(groups):
                for id_mky, mky in enumerate(group):
                    if random() < prob[id_grp][id_mky]:
                        id_dim = randint(0, self.problem_size - 1)
                        pos_new = deepcopy(mky[self.ID_POS])
                        pos_new[id_dim] = pos_new[id_dim] + random() * (g_best[self.ID_POS][id_dim] - pos_new[id_dim]) \
                                          + uniform(-1, 1) * (choice(group)[self.ID_POS][id_dim] - pos_new[id_dim])
                        pos_new = self.amend_position_random_faster(pos_new)
                        fit_new = self.get_fitness_position(pos_new)
                        if fit_new < mky[self.ID_FIT]:
                            groups[id_grp][id_mky] = [pos_new, fit_new]
                        elif l_best[id_grp][self.ID_FIT] == mky[self.ID_FIT]:
                            self.LocalLimitCount[id_grp] += 1
                        if g_best[self.ID_FIT] == mky[self.ID_FIT]:
                            self.GlobalLimitCount += 1
            # Local and Global position
            l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, l_best[id_]) for id_, i in
                      enumerate(groups)]
            g_best = self.update_global_best_solution([j for i in groups for j in i], self.ID_MIN_PROB, g_best)
            # Local Decision Phase
            if any(where(self.LocalLimitCount > self.LocalLimit)):
                id_local = where(self.LocalLimitCount > self.LocalLimit)
                self.LocalLimitCount[id_local] = 0
                for local in id_local:
                    for id_mky, mky in enumerate(groups[local]):
                        pos_new = zeros(self.problem_size)
                        for id_dim, pos in enumerate(mky[self.ID_POS]):

                            if random() >= self.pr:
                                pos_new[id_dim] = self.lb[0] + random() * (self.ub[0] - self.lb[0])
                            else:
                                pos_new[id_dim] = pos + random() * (g_best[self.ID_POS][id_dim] - pos) + random() * \
                                                  (pos - choice(l_best)[self.ID_POS][id_dim])
                        pos_new = self.amend_position_random_faster(pos_new)
                        fit_new = self.get_fitness_position(pos_new)
                        if fit_new < mky[self.ID_FIT]:
                            groups[local][id_mky] = [pos_new, fit_new]
                        elif l_best[local][self.ID_FIT] == mky[self.ID_FIT]:
                            self.LocalLimitCount[local] += 1
                        if g_best[self.ID_FIT] == mky[self.ID_FIT]:
                            self.GlobalLimitCount += 1
            if self.GlobalLimitCount > self.GlobalLimit:
                self.GlobalLimitCount = 0
                if len(groups) < self.MG:
                    pop = [j for i in groups for j in i]
                    groups = self.create_group(pop, 4)
                    l_best = [self.get_global_best_solution(i, self.ID_FIT, self.ID_MIN_PROB) for i in groups]
                    # l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, l_best[id_]) for id_, i in enumerate(groups)]
                else:
                    groups = [[j for i in groups for j in i]]
                    l_best = [self.update_global_best_solution(i, self.ID_MIN_PROB, g_best) for id_, i in
                              enumerate(groups)]
            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT], self.loss_train
