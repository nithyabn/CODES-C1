#!/usr/bin/env python
# ------------------------------------------------------------------------------------------------------%
# Created by "Thieu" at 15:53, 07/07/2021                                                               %
#                                                                                                       %
#       Email:      nguyenthieu2102@gmail.com                                                           %
#       Homepage:   https://www.researchgate.net/profile/Nguyen_Thieu2                                  %
#       Github:     https://github.com/thieu1995                                                        %
# ------------------------------------------------------------------------------------------------------%

from numpy.random import normal, rand, choice,uniform
from numpy import mean, pi, sin, cos, array
from math import gamma
from mealpy.root import Root
import numpy as np,random
from opfunu.cec_basic.cec2014_nobias import *

class ImprovedAO(Root):
    """
    The original version of: SI_Aquila Optimization (AO)
    Link:
        Aquila Optimizer: A novel meta-heuristic optimization Algorithm
        https://doi.org/10.1016/j.cie.2021.107250
    """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True, epoch=700,
                 pop_size=50,r1=0.1,r2=0.2):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size
        self.r1 = r1
        self.r2 = r2

    def obl(self, pop, lb,ub):
        lis = []
        for k in pop:
            a = k[self.ID_POS]
            xk= np.random.uniform(0,1)
            CS_t =a *xk * sin( np.pi * xk)
            #### chaotic sequence generated using sinusoidal map #
            npop = (lb + ub - k[self.ID_POS]) *CS_t
            nfit = self.get_fitness_position(npop)
            lis.append([npop, nfit])
        return lis

    def get_simple_levy_step(self):
        beta = 1.5
        sigma = (gamma(1 + beta) * sin(pi * beta / 2) / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        u = normal(0, 1, self.problem_size) * sigma
        v = normal(1, self.problem_size)
        step = u / abs(v) ** (1 / beta)
        return step

    # Mutation process
    def gauss_mutation(self, parent_pos, idx):
            w = deepcopy(parent_pos)
            x= np.random.uniform(self.lb,self.ub,size=len(parent_pos))
            sigma = np.std(w)
            w=1 * (np.exp(-((x-parent_pos)**2)/ 2 * sigma**2))/ np.sqrt(2* np.pi*sigma)
            w[idx] = uniform(self.lb[idx], self.ub[idx])
            return w


    def train(self):
        alpha = 0.1
        delta = 0.1
        r1, r2= self.r1, self.r2
        print('r1,r2',r1,r2)

        pop = [self.create_solution() for _ in range(self.pop_size)]
        ############## updated1: Chaotic opposition behaviour learning(OBL) #########
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)
        pop = self.obl(pop, self.lb,self.ub)

        for epoch in range(self.epoch):
            g1 = 2 * rand() - 1                 # Eq. 16
            g2 = 2 * (1 - epoch / self.epoch)   # Eq. 17

            dim_list = array(list(range(1, self.problem_size + 1)))
            miu = 0.00565
            r0 = 10
            r = r0 + miu * dim_list
            w = 0.005
            phi0 = 3 * pi / 2
            phi = -w * dim_list + phi0
            x = r * sin(phi)           # Eq.(9)
            y = r * cos(phi)           # Eq.(10)
            QF = (epoch+1) ** ((2 * rand() - 1) / (1 - self.epoch) ** 2)   # Eq.(15)        Quality function

            for i in range(self.pop_size):
                x_mean = mean(array([item[self.ID_FIT] for item in pop]), axis=0)
                if (epoch+1) <= (2/3) * self.epoch:        # Eq. 3, 4
                    if rand() < 0.5:
                        pos_new = g_best[self.ID_POS] * (1 - (epoch+1)/self.epoch) + r1 * (x_mean - g_best[self.ID_POS]) # Eq. 3
                    else:
                        idx = choice(list(set(range(0, self.pop_size)) - {i}))
                        pos_new = g_best[self.ID_POS] * self.get_simple_levy_step() + pop[idx][self.ID_POS] + r2 * (y - x)          # Eq. 5
                else:
                    if rand() < 0.5:
                        pos_new = alpha * (g_best[self.ID_POS] - x_mean) - rand() * (rand() * (self.ub - self.lb) + self.lb) * delta    # Eq. 13
                    else:
                        pos_new = QF * g_best[self.ID_POS] - (g2 * pop[i][self.ID_POS] * rand()) - g2 * self.get_simple_levy_step() + rand() * g1   # Eq. 14
                pos_new = self.amend_position_random(pos_new)
                fit_new = self.get_fitness_position(pos_new)
                if fit_new < pop[i][self.ID_FIT]:
                    pop[i] = [pos_new, fit_new]
                pop[i][0] = self.amend_position_random(pop[i][0])
            g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            ########### updated 2: Gauss Mutation ########
            w =self.gauss_mutation(pop[i][self.ID_POS], [self.ID_POS])
            fit_new_c1 = self.get_fitness_position(w)
            if fit_new_c1 < pop[i][self.ID_FIT]:
                pop[i] = [pos_new, fit_new_c1]
            g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)

            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print(">Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT], self.loss_train


# from opfunu.cec_basic.cec2014_nobias import *
# obj_func=F5
# problemsize = 100
# lb = [0] * problemsize
# ub = [1] * problemsize
# twoa_ = ImprovedAO(obj_func, lb=lb, ub=ub, pop_size=10, problem_size=problemsize, epoch=50)
# ssa_pos1, ssa_fit1, ssa_loss1 = twoa_.train()