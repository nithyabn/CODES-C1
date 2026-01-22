import numpy as np
import math
from numpy.linalg import norm
from numpy.random import uniform, randint, choice
from numpy import array, zeros, where, argmin, mean
from copy import deepcopy
from mealpy.root import Root
import numpy as np,random

def Base_ROA(lb,ub):
    def success_rate(soln):
        fit = []
        for i in range(len(soln)):
            S = np.array(soln[i]) - np.array(XL)
            f = 1 / norm(S)
            fit.append(f)
        return fit

    X= np.random.uniform(lb,ub,(3,3))
    Tmax,R,Q = 50,4,3               #values of Tmax,R,Q
    B,F,O,A = R/4,R/4,R/4,R/4      #values of B,F,O,A

    Te=[]                          #finding the Teta
    for i in range(R):
        Te.append(((i+1)*360)//R)
    #for i in range(len(Te)): print(Te[i])

    Phi = 360//Q             # Finding value of Phi


    T = []             #Finding value of T(steering angle)
    for i in range(R):
        temp = []
        for j in range(Q):
            if j == 0:
                temp.append(Te[i])
            elif ((temp[j - 1] + Phi) <= 360):
                temp.append(temp[j - 1] + Phi)
            else:
                temp.append((temp[j - 1] + Phi) - 360)
        T.append(temp)
    #print(T)


    E = np.zeros([4, 1], dtype = int)        #generating E(Gear) 4Dmatrix with zeros
    e = np.zeros([4, 1], dtype = int)        #generating e(Accelerator) 4Dmatrix with zeros
    K = np.zeros([4, 1], dtype = int)        #generating k(Brake) 4Dmatrix with zeros
    Ac = np.zeros([4, 1], dtype = int)        #generating A(Activity counter) 4Dmatrix with zeros

    Emod,Toff,g = 5,5,0                          #assigning values for Emod  and Toff(Offset Time)

    max1 = []  # To find Vmax, initializing maximum elements in an array
    min1 = []  # initializing minimum elements in an array
    for i in range(len(X)):  # condition for checking each rows till the size of X
        max = np.amax(X[i])  # finding the maximum element in each row
        min = np.amin(X[i])  # finding the minimum element in each row
        max1.append(max)
        min1.append(min)
        # print(max1)
        # print(min1)
    m1 = np.array(max1)  # converting list to array
    m2 = np.array(min1)  # converting list to array
    Vmax = (m1 - m2) / Toff  # finding the values in Vmax
    # print(Vmax)

    VE = ((Vmax) / Toff)  # finding the values of speed limit(VE)
    # print(VE)

    XL = np.zeros([4, 1], dtype=float)  # calculating the success rate, so we are are assuming 0 for XL


    fit = success_rate(X)

    # print(fit)

    nXL = np.argmax(fit)  # finding the position of maximum value in the fitness
    XL = X[nXL]  # asking to print the row of X which is having the maximum value of fitness(finding the leading rider)
    best_fit = np.max(fit)
    # print(XL)


    #Loop Begins
    # print("Iteration    Best Fitness    Leading rider")
    while(g<Tmax):



        Del, Neeta, Epsilon = 0.1, 1, 2  # paramameters(assuming),Neta=random.randint(0,R-1), same(formula) for Epsilon
        Beta = np.array([0.1, 0.2, 0.15])  # assuming
        nX = np.array_split(X, 4)  # Dividing X array into 4 rows
        B = nX[0]  # row of Byepass rider
        F = nX[1]  # row of Follower
        O = nX[2]  # row of Overtaker
        A = nX[3]  # row of Attacker

        X1 = []  # initializing a new X array
        for i in range(len(B)):  # condition till size of Byepass rider
            temp = []
            for j in range(len(B[i])):  # condition till the size of each rows of Byepass rider
                nB = Del * ((X[Neeta][j] * Beta[j]) + (X[Epsilon][j] * (1 - Beta[j])))  # updating the byepass rider
                temp.append(nB)
            X1.append(temp)  # transfering the temp values to X1 matrix
        # print(X1)

        Pon = (1 / Toff) * Q  # finding the on time probability(Pon)
        # print(Pon)
        j1 = []
        for j in range(len(X1[i])):  # condition for checking till length of  row of newX
            j1.append((j + 1) * Pon)  # product of (j * Pon)
        J = np.asarray(j1)  # converting j1(list) into array
        # print("J:::::",J)

        k = []
        for i in range(len(J)):  # condition for checking till length of J
            if (J[i] < Q):  # if each values of J iss less than Q
                k.append(i)  # tranfering the index value of J to k matrix
        # print(k)

        V = []
        for i in range(len(F)):  # To find the speed of the follower(condition:till length of F)
            V.append((1 / 3) * (
                        E[len(B) + i] * VE[len(B) + i] + Vmax[len(B) + i] * e[len(B) + i] + (1 - K[len(B) + i]) * Vmax[
                    len(B) + i]))  # formula to find V(speed) of follower
        # print(V)

        for i in range(len(F)):  # To find the distance of the follower(condition: till the length of F)
            d = (V[i] * (1 / Toff))  # formula to find the distance of the follower
        # print(d)

        X2 = []  # To update the follower initializing X2 array
        for i in range(len(F)):
            temp = []
            for k in range(len(F[i])):
                nF = XL[k] + (np.cos(T[len(B) + i][k]) * (XL[k]) * (d[i]))  # Formula to update the follower
                temp.append(nF)
            X2.append(temp)  # Transfering the temporary updated values of the follower to the X2
        # print(X2)

        m = success_rate(fit)  # m is taken as the variable to call the fit from function
        for i in range(len(O)):  # condition till length of overtaker
            f = np.amax(fit)
            SR = fit[len(B) + len(F) + i] / f  # formula to calculate the success rate
        # print(SR)

        DI = (2 / (1 - math.log(SR)) - 1)  # formula to find the directional indicator(DI) of overtaker
        # print(DI)

        l1 = (X[len(B) + len(F)]) - (XL)  # To find the threshold of the overtaker(here --->X[len(B)+len(F)] denotes(X[2])
        l = abs(l1)  # l=modulus(absolute value of l1)
        # print(l)

        Mu = np.mean(l)  # find the mean of l
        # print(Mu)

        k1 = []
        for i in range(len(l)):  # condition for checking till length of l
            if (l[i] < Mu):  # if each values of l iss less than Mu
                k1.append(i)  # tranfering the index value of l to k1 matrix
        # print(k1)

        X3 = O.copy()  # copied the elements of O in X3 to update the k=3 value
        for i in range(len(O)):
            for k in range(len(O[i])):
                if k in k1:  # conditon to check whether k is present in k1, then update the k=3 value
                    X3[i][k] = (X[len(B) + len(F) + i][k]) + (DI * XL[k])  # formula to update the overtaker
        # print(X3)

        Va = []  # Speed of attacker
        for i in range(len(A)):  # To find the speed of the attacker(condition:till length of A)
            Va.append((1 / 3) * (E[len(B) + len(F) + len(O) + i] * VE[len(B) + len(F) + len(O) + i] + Vmax[
                len(B) + len(F) + len(O) + i] * e[len(B) + len(F) + len(O) + i] +
                                 (1 - K[len(B) + len(F) + len(O) + i]) * Vmax[
                                     len(B) + len(F) + len(O) + i]))  # formula to find V(speed) of attacker
        # print(Va)

        for i in range(len(A)):  # To find the distance of the attacker(condition: till the length of A)
            d = (Va[i] * (1 / Toff))  # formula to find the distance of the attacker
        # print(d)

        X4 = []
        for i in range(len(A)):
            temp = []
            for j in range(len(A[i])):
                nA = XL[j] + ((np.cos(T[len(B) + len(F) + len(O) + i][j]) * (XL[j]))) + (
                d[i])  # formula to update the elements of the Attacker
                temp.append(nA)
            X4.append(temp)
        # print(X4)

        nX = []
        for i in range(len(X1)):
            nX.append(X1[i])
        for j in range(len(X2)):
            nX.append(X2[i])
        for k in range(len(X3)):
            nX.append(X3[i])
        for a in range(len(X4)):
            nX.append(X4[i])

        #for i in range(len(nX)):
            #print(nX[i])
        X = nX.copy()
        new_fit = success_rate(X)

        NF = np.argmax(new_fit)  # the position of maximum of newfit
        # print(nX[NF])
        nXL = np.argmax(fit)  # finding the position of maximum value in the fitness
        if(np.max(new_fit)>np.max(fit)):
            XL = X[NF]
            best_fit = np.max(new_fit)

        A1 = Ac.copy()  # updating A matrix as A1
        for i in range(len(fit)):
            if (new_fit[i] > fit[i]):
                A1[i] = 1
        # print(A1)

        E1 = E.copy()  # updating E matrix as E1
        for i in range(R):
            if ((A1[i] == 1) and (E[i] != Emod)):
                E1[i] += 1
            elif ((A1[i] == 0) and (E[i] != 0)):
                E1[i] = E[i] - 1
            else:
                E1[i] = E[i]
        # print(E1)

        e1 = e.copy()  # updating e matrix as e1
        e1 = E1 / 5
        # print(e1)

        K1 = K.copy()
        K1 = 1 - e1
        # print(K1)

        T1 = []
        for i in range(R):
            temp = []
            for j in range(Q):
                if (A1[i][0] == 0):
                    temp.append(T[i - 1][j])
                elif (A1[i][0] == 1):
                    if (i == R - 1):
                        temp.append(T[0][j])
                    else:
                        temp.append(T[i + 1][j])
            T1.append(temp)
        fit = new_fit.copy()
        print((g+1), "   ", XL)

        g += 1
    return XL


class BaseROA(Root):
    """
        My version of: Dingo optimization (DOX)
        Noted:
            changed:
    """


    def __init__(self, obj_func=None, lb=None, ub=None, problem_size=50, batch_size=10, verbose=True,
                 epoch=750, pop_size=100, brr=0.06, max_age=150):
        Root.__init__(self, obj_func, lb, ub, problem_size, batch_size, verbose)
        self.epoch = epoch
        self.pop_size = pop_size
        self.brr = brr  # Basic reproduction rate
        self.max_age = max_age  # Maximum infected cases age



    def train(self):
        # generate initial search vector #
        pop = [self.create_solution() for _ in range(0, self.pop_size)]
        g_best = self.get_global_best_solution(pop, self.ID_FIT, self.ID_MIN_PROB)
        sorted_pop = sorted(pop, key=lambda temp: temp[self.ID_FIT])
        best_1, best_2, best_3 = deepcopy(sorted_pop[:3])

        for epoch in range(self.epoch):
            a1, a2 = uniform(), uniform()
            # initiaize the value of  b,A,B
            A_vec = 2 * a1
            b = 3 - (epoch * (3 / self.epoch))
            B_vec = (2 * b * a2) - b
            rand_index = randint(0, self.pop_size)
            P = pop[rand_index][self.ID_POS] # postion of dingo vector
            # AA=uniform(0,3,3)
            for i in range(0, self.pop_size):
                A1, A2, A3 = 2 * uniform(),2 * uniform(),2 * uniform()# 2*a
                Da =  abs(A1 * best_1[self.ID_POS] - pop[i][self.ID_POS])# dingo with best search
                Db =  abs(A2 * best_2[self.ID_POS] - pop[i][self.ID_POS])# dingo with second best search
                Do = abs(A3 * best_3[self.ID_POS] - pop[i][self.ID_POS])# dingo search reslts after word

                # evaluate each dingo fitness
                fit = self.get_fitness_position(pop[i][self.ID_POS])
                P1 = best_1[self.ID_POS] - B_vec * Da
                P2 = best_2[self.ID_POS] - B_vec * Db
                P3 = best_2[self.ID_POS] - B_vec * Do

                for j in range(0, self.problem_size):
                    D_d =np.abs(A_vec * pop[0][self.ID_POS] - pop[i][self.ID_POS])
                    pos_new =pop[i][self.ID_POS]  - B_vec *D_d  ######### updated
                    pos_new = self.amend_position(pos_new)
                    # getting fitness #
                    fit_new = self.get_fitness_position(pos_new) # estimate the fitness of dingo
                    pop[i] = [pos_new, fit_new]
                    if fit_new < pop[i][self.ID_FIT]:
                        pop[i][self.ID_POS] = pos_new
                        pop[i][self.ID_FIT] = fit_new

            sorted_pop = sorted(pop, key=lambda temp: temp[self.ID_FIT])
            cur_best_1, cur_best_2, cur_best_3 = deepcopy(sorted_pop[:3])
            if cur_best_1[self.ID_FIT] < best_1[self.ID_FIT]:
                best_1 = deepcopy(cur_best_1)
            if cur_best_2[self.ID_FIT] < best_2[self.ID_FIT]:
                best_2 = deepcopy(cur_best_2)
            if cur_best_3[self.ID_FIT] < best_3[self.ID_FIT]:
                best_3 = deepcopy(cur_best_3)
            g_best = self.update_global_best_solution(pop, self.ID_MIN_PROB, g_best)
            self.loss_train.append(g_best[self.ID_FIT])

            if self.verbose:
                print(">Epoch: {}, Best fit: {}".format(epoch + 1, g_best[self.ID_FIT]))
        self.solution = g_best
        return g_best[self.ID_POS], g_best[self.ID_FIT], self.loss_train


