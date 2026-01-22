#!/usr/bin/env python
# ------------------------------------------------------------------------------------------------------%
# Created by "Thieu Nguyen" at 10:06, 17/03/2020                                                        %
#                                                                                                       %
#       Email:      nguyenthieu2102@gmail.com                                                           %
#       Homepage:   https://www.researchgate.net/profile/Thieu_Nguyen6                                  %
#       Github:     https://github.com/thieu1995                                                  %
#-------------------------------------------------------------------------------------------------------%

from numpy.random import uniform, rand
from numpy import abs, exp, cos, pi,sign,round
from mealpy.root import Root
import numpy as np
from numpy import mean, pi, sin, cos, array


class BaseCMBO(Root):
    """
        The original version of: Cat Mice based Optimization Algorithm
            - In this algorithms: Prey means the best position
    """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True, epoch=700, pop_size=50):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size

    def train(self):
        pop = [self.create_solution() for _ in range(self.pop_size)]
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)

        for epoch in range(self.epoch):
            half_loc=int(self.pop_size/2)
            for i in range(self.pop_size):
                l=round(1+rand(1))
                if i<half_loc:
                    new_position=pop[i+half_loc][self.ID_POS]+rand(1)*(pop[i][self.ID_POS]-l*pop[i+half_loc][self.ID_POS])
                else:
                    new_position=pop[i-half_loc][self.ID_POS]+rand(1)*(g_best[self.ID_POS]-l*pop[i-half_loc][self.ID_POS])*\
                                                 sign(pop[i-half_loc][self.ID_FIT]-g_best[self.ID_FIT])

                new_position = self.amend_position_faster(new_position)
                fit = self.get_fitness_position(new_position)
                if i < half_loc:
                    pop[i+half_loc] = [new_position, fit]
                else:
                    pop[i-half_loc] = [new_position, fit]

                ## batch size idea
                if i % self.batch_size:
                    g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            pop,g_best1=self.get_sorted_pop_and_global_best_solution(pop,self.ID_FIT,self.ID_POS)
            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT],self.loss_train

class BaseCMBO_im(Root):
    """
        The original version of: Cat Mice based Optimization Algorithm
            - In this algorithms: Prey means the best position
    """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True, epoch=700, pop_size=50):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size

    def train(self):
        pop = [self.create_solution() for _ in range(self.pop_size)]
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)
        w_max,w_min=0.9,0.1

        for epoch in range(self.epoch):
            half_loc=int(self.pop_size/2)
            for i in range(self.pop_size):
                w=w_max-(w_max-w_min)*(epoch/self.epoch)
                l=round(1+rand(1))
                if i<half_loc:
                    new_position=w*pop[i+half_loc][self.ID_POS]+rand(1)*(pop[i][self.ID_POS]-l*pop[i+half_loc][self.ID_POS])
                else:
                    new_position=w*pop[i-half_loc][self.ID_POS]+rand(1)*(g_best[self.ID_POS]-l*pop[i-half_loc][self.ID_POS])*\
                                                 sign(pop[i-half_loc][self.ID_FIT]-g_best[self.ID_FIT])

                new_position = self.amend_position_faster(new_position)
                fit = self.get_fitness_position(new_position)
                if i < half_loc:
                    pop[i+half_loc] = [new_position, fit]
                else:
                    pop[i-half_loc] = [new_position, fit]

                ## batch size idea
                if i % self.batch_size:
                    g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            pop,g_best1=self.get_sorted_pop_and_global_best_solution(pop,self.ID_FIT,self.ID_POS)
            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT],self.loss_train

class BaseCMBO_im_para(Root):
    """
        The original version of: Cat Mice based Optimization Algorithm
            - In this algorithms: Prey means the best position
    """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True, epoch=700, pop_size=50,l=None):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size
        self.l=l

    def train(self):
        pop = [self.create_solution() for _ in range(self.pop_size)]
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)
        w_max,w_min=0.9,0.1

        for epoch in range(self.epoch):
            half_loc=int(self.pop_size/2)
            for i in range(self.pop_size):
                w=w_max-(w_max-w_min)*(epoch/self.epoch)
                l=self.l
                if i<half_loc:
                    new_position=w*pop[i+half_loc][self.ID_POS]+rand(1)*(pop[i][self.ID_POS]-l*pop[i+half_loc][self.ID_POS])
                else:
                    new_position=w*pop[i-half_loc][self.ID_POS]+rand(1)*(g_best[self.ID_POS]-l*pop[i-half_loc][self.ID_POS])*\
                                                 sign(pop[i-half_loc][self.ID_FIT]-g_best[self.ID_FIT])

                new_position = self.amend_position_faster(new_position)
                fit = self.get_fitness_position(new_position)
                if i < half_loc:
                    pop[i+half_loc] = [new_position, fit]
                else:
                    pop[i-half_loc] = [new_position, fit]

                ## batch size idea
                if i % self.batch_size:
                    g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            pop,g_best1=self.get_sorted_pop_and_global_best_solution(pop,self.ID_FIT,self.ID_POS)
            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT],self.loss_train


class ImprovedCMBO(Root):
    """
        The original version of: Cat Mice based Optimization Algorithm
            - In this algorithms: Prey means the best position
    """

    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True, epoch=700, pop_size=50):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size

    def crossover_average_recombination(self, dad_pos=None, mom_pos=None):
        from numpy import multiply
        r = uniform()           # w1 = w2 when r =0.5
        w1 = multiply(r, dad_pos) + multiply((1 - r), mom_pos)
        return w1

    def brownian_motion(self, x0, n, dt, delta, out=None):
        from math import sqrt
        from scipy.stats import norm

        x0 = np.asarray(x0)
        # For each element of x0, generate a sample of n numbers from a
        # normal distribution.
        r = norm.rvs(size=x0.shape + (n,), scale=delta * sqrt(dt))
        # If `out` was not given, create an output array.

        if out is None:
            out = np.empty(r.shape)
            # This computes the Brownian motion by forming the cumulative sum of
            # the random samples.
        np.cumsum(r, axis=-1, out=out)
        # Add the initial condition.

        out += np.expand_dims(x0, axis=-1)
        return out


    def train(self):
        pop = [self.create_solution() for _ in range(self.pop_size)]
        g_best = self.get_global_best_solution(pop=pop, id_fit=self.ID_FIT, id_best=self.ID_MIN_PROB)

        for epoch in range(self.epoch):
            T ,delta,alpha= 10.0, rand(),rand()
            # Number of steps.
            N = 50
            # Time step size
            dt = T / N
            # Number of realizations to generate.
            m = 10
            # Create an empty array to store the realizations.
            xx = np.empty((m, N + 1))
            # Initial values of x.
            xx[:, 0] = 50
            half_loc=int(self.pop_size/2)
            for i in range(self.pop_size):
                x_mean = mean(array([item[self.ID_FIT] for item in pop]), axis=0)
                l=round(1+rand(1))
                if i<half_loc:
                    # cat updation #
                    ##### updated1 : cat updation done by brownian motion ##

                    new_position=pop[i+half_loc][self.ID_POS]+rand(1)*(pop[i][self.ID_POS]-l*pop[i+half_loc][self.ID_POS])+self.brownian_motion(xx[:,0], N, dt, delta)[:,self.ID_POS] # Eq.no 7
                else:
                    # mice updation #
                    ##### updated2 : mouse updation done by AO exploration ##
                    new_position=pop[i-half_loc][self.ID_POS]+rand(1)*(g_best[self.ID_POS]-l*pop[i-half_loc][self.ID_POS])*\
                                                 sign(pop[i-half_loc][self.ID_FIT]-g_best[self.ID_FIT])+ alpha * (g_best[self.ID_POS] - x_mean) - rand() + (rand() * (self.ub - self.lb) + self.lb) * delta  # Eq.no 11

                new_position = self.amend_position_random(new_position)
                fit = self.get_fitness_position(new_position)
                if i < half_loc:
                    pop[i+half_loc] = [new_position, fit]
                else:
                    pop[i-half_loc] = [new_position, fit]

                ## batch size idea
                if i % self.batch_size:
                    g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            ##### updated3 : average crossover ##
            w1 = self.crossover_average_recombination(pop[i][self.ID_POS], pop[i - 1][self.ID_POS])  # updated crossover
            fit_new_c1 = self.get_fitness_position(w1)
            new_position=self.amend_position_random(new_position)
            if fit_new_c1 < fit:fit_new = fit_new_c1
            else:  fit_new = fit
            if fit_new < pop[i][self.ID_FIT]:
                pop[i] = [new_position, fit_new]
            g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            pop,g_best1=self.get_sorted_pop_and_global_best_solution(pop,self.ID_FIT,self.ID_POS)
            self.loss_train.append(g_best[self.ID_FIT])
            if self.verbose:
                print("> Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT],self.loss_train
