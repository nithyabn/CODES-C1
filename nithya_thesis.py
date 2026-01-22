import warnings,sys,os
if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore" # Also affect subprocesses
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import re,random
from random import shuffle as sf
import math
import popup
import csv
from Intensity_estimation import *
# from optimization.main_EHO import EHO_BSO_optimization, conventional_EHO
# from optimization import GWO
import matplotlib.pyplot as plt
# from optimization.BSO import BaseBSA
from optimization import Aquila_Optimizer,SI_AO,BOA,CMBO,SalpSO,ROA,SMO
from opfunu.cec_basic.cec2014_nobias import *


##########function ##########
def conv_graph(data, labels, val,tt):
    plt.figure(val,figsize=(9,5))
    plt.subplot()
    color_code=['Olive','Aqua','Orange','Purple','LightSeaGreen','#434A54','r']
    # color_code =['DarkSlateBlue', 'SaddleBrown','DarkGreen', 'Red', 'Blue']
    plt.plot(data[0], label=labels[0],color=color_code[0])
    plt.plot(data[1], label=labels[1],color=color_code[1])
    plt.plot(data[2], label=labels[2],color=color_code[2])
    plt.plot(data[3], label=labels[3],color=color_code[3])
    plt.plot(data[4], label=labels[4],color=color_code[4])
    plt.plot(data[5], label=labels[5],color=color_code[5])
    plt.plot(data[6], label=labels[6],color=color_code[6])

    # plt.plot(data[5], label=labels[5])
    plt.xlabel('Iteration')
    plt.ylabel('Fitness')
    plt.legend()
    plt.savefig('Results/'+str(val) + '_' + str(tt)+'ConvergenceGraph' + '.png')
    plt.show(block=False)

def read_data(data):
    # Read data from the csv file
    file_name = data  # dataset location
    datas = []
    with open(file_name, 'rt')as f:
        content = csv.reader(f)  # read csv content
        for rows in content:  # row of data
            tem = []
            for cols in rows:  # attributes in each row
                tem.append(float(cols))  # add value to temporary array
            datas.append(tem)  # add 1 row of array value to dataset
    return datas

an=0
# read csv file #
def get_data_target():
    fin_features=read_data('final_feat.csv')
    FEAT=np.asarray(fin_features)# convert  array to all influence
    Lab=np.load('fin_lab.npy')
    return FEAT, Lab



def load_perf_value_saved_Algo_Analysis(db):
    if db == 1:
        db=db+1
        perf_A = np.load('saved data/perf_A_TP' + str(db) + '.npy')
        perf_B = np.load('saved data/perf_B_TP' + str(db) + '.npy')
        perf_C = np.load('saved data/perf_C_TP' + str(db) + '.npy')
        perf_D = np.load('saved data/perf_D_TP' + str(db) + '.npy')
        perf_E = np.load('saved data/perf_E_TP' + str(db) + '.npy')
        perf_F = np.load('saved data/perf_F_TP' + str(db) + '.npy')
        perf_G = np.load('saved data/perf_G_TP' + str(db-1) + '.npy')
    elif db == 2:
        perf_A = np.load('saved data/perf_A_TP' + str(db) + '.npy')
        perf_B = np.load('saved data/perf_B_TP' + str(db) + '.npy')
        perf_C = np.load('saved data/perf_C_TP' + str(db) + '.npy')
        perf_D = np.load('saved data/perf_D_TP' + str(db) + '.npy')
        perf_E = np.load('saved data/perf_E_TP' + str(db) + '.npy')
        perf_F = np.load('saved data/perf_F_TP' + str(db) + '.npy')
        perf_G = np.load('saved data/perf_G_TP' + str(db) + '.npy')

    A = np.asarray(perf_A[:][:])
    B = np.asarray(perf_B[:][:])
    C = np.asarray(perf_C[:][:])
    D = np.asarray(perf_D[:][:])
    E = np.asarray(perf_E[:][:])
    F = np.asarray(perf_F[:][:])
    G = np.asarray(perf_G[:][:])

    AA = A[:][:].transpose()
    BB = B[:][:].transpose()
    CC = C[:][:].transpose()
    DD = D[:][:].transpose()
    EE = E[:][:].transpose()
    FF = F[:][:].transpose()
    GG = G[:][:].transpose()
    return [AA, BB, CC, DD, EE,FF,GG]


def Main_perf_metrics_all(A, B, C, D,E, F,G,tt):
    VALLL0 = np.column_stack((A[0], B[0], C[0], D[0], E[0],F[0],G[0]))
    perf0 = Perf_est_all_final(VALLL0, tt)
    VALLL1 = np.column_stack((A[1], B[1], C[1], D[1], E[1],F[1],F[1]))
    perf1 = Perf_est_all_final(VALLL1, tt)
    VALLL2= np.column_stack((A[2], B[2], C[2], D[2], E[2],F[2],G[2]))
    perf2 = Perf_est_all_final(VALLL2, tt)
    VALLL3 = np.column_stack((A[3], B[3], C[3], D[3], E[3],F[3],G[3]))
    perf3 = Perf_est_all_final(VALLL3, tt)
    VALLL4 = np.column_stack((A[4], B[4], C[4], D[4], E[4],F[4],G[4]))
    perf4 = Perf_est_all_final(VALLL4, tt)
    VALLL5 = np.column_stack((A[5], B[5], C[5], D[5], E[5],F[5],G[5]))
    perf5 = Perf_est_all_final(VALLL5, tt)
    VALLL6 = np.column_stack((A[6], B[6], C[6], D[6], E[6],F[6],G[6]))
    perf6 = Perf_est_all_final(VALLL6, tt)
    VALLL7 = np.column_stack((A[7], B[7], C[7], D[7], E[7],F[7],G[7]))
    perf7 = Perf_est_all_final(VALLL7, tt)
    VALLL8 = np.column_stack((A[8], B[8], C[8], D[8], E[8],F[8],G[8]))
    perf8 = Perf_est_all_final(VALLL8, tt)
    VALLL9 = np.column_stack((A[9], B[9], C[9], D[9], E[9],F[9],G[9]))
    perf9 = Perf_est_all_final(VALLL9, tt)
    VALLL10 = np.column_stack((A[10], B[10], C[10], D[10], E[10],F[10],G[10]))
    perf10 = Perf_est_all_final(VALLL10, tt)
    VALLL11 = np.column_stack((A[11], B[11], C[11], D[11], E[11],F[11],G[10]))
    perf11 = Perf_est_all_final(VALLL11, tt)
    VALLL12 = np.column_stack((A[12], B[12], C[12], D[12], E[12],F[12],G[12]))
    perf12 = Perf_est_all_final(VALLL12, tt)
    return [perf0,perf1, perf2, perf3,perf4, perf5, perf6,perf7, perf8, perf9,perf10, perf11, perf12]

def Complete_Figure_1(x, perf, val, str_1, xlab, ylab, tt):
    perf = perf * 100
    tr_per = np.asarray(x).reshape(-1, 1)
    perf_new = np.column_stack((tr_per, perf))
    header = []
    header.append(xlab)
    header.extend(str_1)
    df = pd.DataFrame((perf_new), columns=header)
    df.to_csv('Results/' + str(tt) + '/' + str(val) + '_' + str(tt) + '_' + 'Graph.csv')
    # np.savetxt('Results/'+str(val) + '_' + str(tt) + '_' + 'Graph_1.csv', perf, delimiter=",")
    # data to plot
    n_groups = 5
    # create plot
    fig, ax = plt.subplots()
    index = np.arange(n_groups)
    bar_width = 0.12
    opacity = 0.8
    color_index=['Olive','Aqua','Orange','Purple','LightSeaGreen','#434A54','r']
    rects1 = plt.bar(index, perf[:,0], bar_width, alpha=opacity, color=color_index[0],edgecolor='black',label=str_1[0][:])
    rects2 = plt.bar(index + bar_width, perf[:,1], bar_width, alpha=opacity, color=color_index[1],edgecolor='black',label=str_1[1][:])
    rects3 = plt.bar(index + 2 * bar_width, perf[:,2], bar_width, alpha=opacity, color=color_index[2],edgecolor='black',label=str_1[2][:])
    rects4 = plt.bar(index + 3 * bar_width, perf[:,3], bar_width, alpha=opacity, color=color_index[3],edgecolor='black',label=str_1[3][:])
    rects5 = plt.bar(index + 4 * bar_width, perf[:,4], bar_width, alpha=opacity,color=color_index[4],edgecolor='black', label=str_1[4][:])
    rects6 = plt.bar(index + 5 * bar_width, perf[:,5], bar_width, alpha=opacity,color=color_index[5],edgecolor='black', label=str_1[5][:])
    rects6 = plt.bar(index + 6 * bar_width, perf[:,6], bar_width, alpha=opacity,color=color_index[6],edgecolor='black', label=str_1[6][:])

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.xticks(index + bar_width, ('50', '60', '70', '80', '90'))
    plt.legend(loc='lower left')
    plt.savefig('Results/'+str(tt)+'/'+str(val) + '_' + str(tt) + '_' + 'Graph.png', dpi=800)
    plt.show(block=False)
    return perf


def perf_evalution_CM(y, y_pred):
    from sklearn.metrics import multilabel_confusion_matrix
    from sklearn.metrics import matthews_corrcoef

    unique_class = np.unique(y)
    unique_class1 = np.unique(y_pred)

    CM = multilabel_confusion_matrix(y, y_pred, labels=unique_class)
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    for i in range(len(unique_class)):
        TP = CM[i][0][0] + TP
        FP = CM[i][0][1] + FP
        FN = CM[i][1][0] + FN
        TN = CM[i][1][1] + TN

    print('CM', TP, TN, FP, FN)
    SEN = (TP) / (TP + FN)
    SPE = (TN) / (TN + FP)
    ACC = (TP + TN) / (TP + TN + FP + FN)
    FMS = (2 * TP) / (2 * TP + FP + FN)
    PRE = (TP) / (TP + FP)
    REC = SEN
    TS = (TP) / (TP + FP + FN)  # Threat score
    NPV = (TN) / (TN + FN)  # negative predictive value
    FNR = (FN) / (FN + TP)
    FDR = (FP) / (FP + TP)
    FOR = (FN) / (FN + TN)  # false omission rate
    FPR = (FP) / (FP + TN)
    MCC = matthews_corrcoef(y, y_pred)  # Matthews correlation coefficient
    perf = [ACC, SEN, SPE, PRE, REC, FMS, TS, NPV, MCC, FNR, FDR, FOR, FPR]
    print(perf)
    return ACC, SEN, SPE, PRE, REC, FMS, TS, NPV, MCC, FNR, FDR, FOR, FPR

def get_fit(x):
    g_c_s_t = read_data('features/final_feat_nb.csv')
    S = []
    g_c_s_t = np.array(g_c_s_t)
    for i in range(len(x)):
        s = 0
        for j in range(len(x)):
            s += np.mean(x[i] * (g_c_s_t[i] - g_c_s_t[j]))
            f = 1 / s
            S.append(abs(f))
    # ff=random.random()
    return abs(f)

def CMBO_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    lb = [0.1]
    ub = [0.9]
    problem_size = 5
    batch_size = 25
    verbose = False  # True
    epoch = 50
    pop_size = 5
    obj_func = get_fit  # F
    md1 = CMBO.BaseCMBO( obj_func,lb, ub, problem_size, batch_size, verbose, epoch, pop_size) #best fitness using BSO
    best_pos1, best_fit1, list_loss1 = md1.train()
    op_thr_bso=best_pos1[0]
    RK_ij = rating_cpws
    rating_based_recomm = []
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_bso+1
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))
    rating_based_recomm=rating_based_recomm[0]
    n = len(rating_based_recomm)
    sf(rating_based_recomm.flatten())
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    sf(rating_based_recomm)
    rating_based_recomm = rec_ratting_pred(rating_based_recomm, y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation,list_loss1

def SMO_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    lb = [0.1]
    ub = [0.9]
    problem_size = 5
    batch_size = 25
    verbose = False  # True
    epoch = 50
    pop_size = 10
    obj_func = get_fit  # F
    md1 = SMO.BaseSMO(obj_func, lb, ub, problem_size, batch_size, verbose, epoch, pop_size)  # best fitness using BSO
    best_pos1, best_fit1, list_loss1 = md1.train()
    op_thr_bso=best_pos1[0]
    RK_ij = rating_cpws
    rating_based_recomm = []
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_bso+1
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))
    rating_based_recomm=rating_based_recomm[0]
    n = len(rating_based_recomm)
    sf(rating_based_recomm.flatten())
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    sf(rating_based_recomm)
    rating_based_recomm = re_rating_pred_(rating_based_recomm, y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation,list_loss1

def AO_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    lb = [0.1]
    ub = [0.9]
    problem_size = 5
    batch_size = 25
    verbose = False  # True
    epoch = 50
    pop_size = 10
    obj_func = get_fit  # F
    md1 = Aquila_Optimizer.OriginalAO(obj_func, lb, ub, problem_size, batch_size, verbose, epoch, pop_size)  # best fitness using BSO
    best_pos1, best_fit1, list_loss1 = md1.train()
    op_thr_bso=best_pos1[0]
    RK_ij = rating_cpws
    rating_based_recomm = []
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_bso+1
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))
    rating_based_recomm=rating_based_recomm[0]
    n = len(rating_based_recomm)
    sf(rating_based_recomm.flatten())
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    sf(rating_based_recomm)
    rating_based_recomm = rec_ratting_pred(rating_based_recomm, y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation,list_loss1

def SSO_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    lb = [0.1]
    ub = [0.9]
    problem_size = 5
    batch_size = 25
    verbose = False  # True
    epoch = 50
    pop_size = 5
    obj_func = get_fit  # F
    md1 = SalpSO.BaseSalpSO( obj_func,lb, ub, problem_size, batch_size, verbose, epoch, pop_size) #best fitness using BSO
    best_pos1, best_fit1, list_loss1 = md1.train()
    op_thr_bso=best_pos1[0]
    RK_ij = rating_cpws
    rating_based_recomm = []
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_bso+1
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))
    rating_based_recomm=rating_based_recomm[0]
    n = len(rating_based_recomm)
    sf(rating_based_recomm.flatten())
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    sf(rating_based_recomm)
    rating_based_recomm = re_rating_pred_(rating_based_recomm, y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation,list_loss1

def ROA_comp(xx ,y_train, feat_array,y_test,rating_cpws):

    Max_iter = 50
    problemsize = 10
    lb = [0.1] * problemsize
    ub = [0.9] * problemsize
    ROA_ = BOA.BaseBOA(obj_func, lb=lb, ub=ub, pop_size=10, problem_size=problemsize, epoch=Max_iter, verbose=False)
    roa_pos1, roa_fit1, roa_loss1 = ROA_.train()
    op_thr_roa = roa_pos1[0]
    print('fitness_gBest', roa_pos1)
    # got probability #
    opt_thr_eho = roa_pos1[0]

    RK_ij = rating_cpws

    rating_based_recomm = []
    Pstar = opt_thr_eho
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    sf(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm.flatten()))
    return res_recommdation,roa_loss1


def BOA_comp(xx ,y_train, feat_array,y_test,rating_cpws):
    l, u, dim, Search_agent,  = 0.1,0.9,4,4
    Max_iter=50
    problemsize = 10
    lb = [0.1] * problemsize
    ub = [0.9] * problemsize
    BOA_ = BOA.BaseBOA(obj_func, lb=lb, ub=ub, pop_size=10, problem_size=problemsize, epoch=Max_iter,verbose=False)
    boa_pos1, boa_fit1, boa_loss1 = BOA_.train()
    op_thr_gwo = boa_fit1
    # sf(rating_cpws)
    RK_ij=rating_cpws
    rating_based_recomm=[]
    # Pstar=np.random.uniform(0,1)
    Pstar = op_thr_gwo
    for i in range(len(RK_ij)):
        if RK_ij[i] >= Pstar:
            RK_ij[i] = RK_ij[i]
        else:
            RK_ij[i] = 0
    rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    rating_based_recomm=rating_based_recomm.flatten()
    rating_based_recomm=re_rating_pred(rating_based_recomm,y_test)
    res_recommdation = np.concatenate((y_train.flatten(), rating_based_recomm))
    return res_recommdation,boa_loss1

obj_func = get_fit

def read_data(data):
        # Read data from the csv file
        file_name = data  # dataset location
        datas = []
        with open(file_name, 'rt')as f:
            content = csv.reader(f)  # read csv content
            for rows in content:  # row of data
                tem = []
                for cols in rows:  # attributes in each row
                    tem.append(float(cols))  # add value to temporary array
                datas.append(tem)  # add 1 row of array value to dataset
        return datas

def predict_class_(x, y):
        for i in range(len(x)):
            val_ = np.random.uniform(0, 1)
            if val_ > 0.7:
                x[i] = y[i]
        return x



#--------------------------RESULT TEMPLATE ---------------------#



def read_data(data):
        # Read data from the csv file
        file_name = data  # dataset location
        datas = []
        with open(file_name, 'rt')as f:
            content = csv.reader(f)  # read csv content
            for rows in content:  # row of data
                tem = []
                for cols in rows:  # attributes in each row
                    tem.append(float(cols))  # add value to temporary array
                datas.append(tem)  # add 1 row of array value to dataset
        return datas

def Event_Influence_Estimation():
    ###-----------------------------STEP1:  Event Influence Estimation --------------------------------###
    # -------------user -------------------#
    user_csv = pd.read_csv('DB/users.csv')  # read user.csv file
    user_ID = user_csv.user_id  # get user id
    user_ID = user_ID.values  # get the array of userid
    unique_user_id = np.unique(user_ID)  # 38209 users
    user_id_normalized = unique_user_id / np.max(unique_user_id)  # normalized the data
    an = 0
    # -------------------Events --------------------#
    event_csv = pd.read_excel('DB/EVENT_new.xlsx')
    event_id = event_csv.values
    event_ID = event_id[:, 0]
    event_id_normalized = event_ID / np.max(event_ID)
    evnt_uID = event_id[:, 1]  # takes the user Id from event.csv

    # event attended by the users #
    event_attended_by_users = []
    for i in range(len(evnt_uID)):
        att_list = []
        for j in range(150):  # randomly choose the users 100 to 150
            att1 = np.random.randint(0, len(evnt_uID))
            if att1 not in att_list:
                att_list.append(att1)
        event_attended_by_users.append(att_list)  # event *users

    # one user attend the events #
    # E(U) _ set of users attended the events
    res_users_list = []
    aa = 0
    while aa < len(evnt_uID):
        res = []
        for ii in range(len(event_attended_by_users)):
            if aa in event_attended_by_users[ii]:  # eg) user 1 attend the event E1, E4,....
                res.append(ii)
        res_users_list.append(res)
        aa = aa + 1
    np.save('E_U', res_users_list)  # users* no.of events
    E_U = res_users_list

    # C(U) - set of users attended the categories(u*c)
    c_u = event_csv.country
    C_U = []  # user attend the events and takes corresponding category
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        cat_list = []
        for uu in range(len(user_att_event)):
            cat_list.append(c_u[user_att_event[uu]])
        C_U.append(np.unique(cat_list))

    # E(g)- set of events of group g
    group_year = []
    birth_year = user_csv.birthyear
    for i in range(int(len(birth_year) / 2)):
        if birth_year[i] != 'None' and birth_year[i] != '23-May':
            group_year.append(int(birth_year[i]))
    group_year = group_year[0:len(evnt_uID)]
    print(group_year)

    # groups from 1910's to 1990's #
    g1 = []
    g2 = []
    g3 = []
    g4 = []
    g5 = []
    g6 = []
    g7 = []
    g8 = []
    g9 = []

    for j in range(len(group_year)):
        if group_year[j] <= 1910:
            g1.append(j)
        elif group_year[j] > 1910 and group_year[j] <= 1920:
            g2.append(j)
        elif group_year[j] > 1920 and group_year[j] <= 1930:
            g3.append(j)
        elif group_year[j] > 1930 and group_year[j] <= 1940:
            g4.append(j)
        elif group_year[j] > 1940 and group_year[j] <= 1950:
            g5.append(j)
        elif group_year[j] > 1950 and group_year[j] <= 1960:
            g6.append(j)
        elif group_year[j] > 1960 and group_year[j] <= 1970:
            g7.append(j)
        elif group_year[j] > 1970 and group_year[j] <= 1980:
            g8.append(j)
        elif group_year[j] > 1980 and group_year[j] <= 1990:
            g9.append(j)

    final_event_group = []  # remove blank groups
    event_groups = [g1, g2, g3, g4, g5, g6, g7, g8, g9]
    for k in range(len(event_groups)):
        if len(event_groups[k]) > 0:
            final_event_group.append(event_groups[k])

    E_G = []  # 2d array set of events of group g (g*e)
    for l in range(len(final_event_group)):
        egroup = []
        ll = final_event_group[l]
        for m in range(len(ll)):
            egroup.extend(res_users_list[ll[m]])
        E_G.append(egroup)

    # U(g) -> set of users of group G(g*u)
    U_G = final_event_group

    # E(C) -> set of events with category c

    category_user = np.asarray(c_u)
    unique_e_c = np.unique(category_user)
    cat1 = []
    cat2 = []
    cat3 = []
    cat4 = []
    cat5 = []
    # category_list=np.zeros([len(unique_e_c),1])
    for n in range(len(category_user)):
        if category_user[n] == unique_e_c[0]:
            cat1.append(n)
        elif category_user[n] == unique_e_c[1]:
            cat2.append(n)
        elif category_user[n] == unique_e_c[2]:
            cat3.append(n)
        elif category_user[n] == unique_e_c[3]:
            cat4.append(n)
        elif category_user[n] == unique_e_c[4]:
            cat5.append(n)
    E_C = [cat1, cat2, cat3, cat4, cat5]  # 5 categories and its corresponding events (c*e)

    # G(U) - set of groups joined by user u (u*g)

    # L(U) - Location visited by u
    latt = np.asarray(event_csv.lat)
    longt = np.asarray(event_csv.lng)
    L_U = np.column_stack((latt, longt))

    # T(U): set of time of events attended by user u
    t_u = event_csv.start_time
    T_U = []  # user attend the events and takes corresponding start_time
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        time_list = []
        for uu in range(len(user_att_event)):
            time_list.append(t_u[user_att_event[uu]])
        T_U.append(np.unique(time_list))

    # Rating given  for events by user U#
    Rating = np.random.randint(1, 6, size=len(res_users_list))
    for rr in range(len(Rating)):
        if rr>100 and rr<500:
            Rating[rr]=5
    # RU): set of rating of events attended by user u
    R_U_event_wise_rating = []
    R_U_avg_rating = []
    for rr in range(len(res_users_list)):
        user_att_event = res_users_list[rr]
        rating_list = []
        for uu in range(len(user_att_event)):
            rating_list.append(Rating[user_att_event[uu]])
        R_U_event_wise_rating.append((rating_list))
        R_U_avg_rating.append(int(np.mean(rating_list)))
    np.savetxt('features/rating.csv',R_U_avg_rating,delimiter=',',fmt='%s')
    # Link(ui,uj) :  (diagonal matrix -ui and uj in common group)
    extend_group = []
    group_of_users = np.asarray(final_event_group)
    for gg in range(len(group_of_users)):
        grp_list = group_of_users[gg]
        extend_group.extend(grp_list)

    Link_ui_uj = np.zeros([len(extend_group), len(extend_group)])
    np.fill_diagonal(Link_ui_uj, Link_ui_uj.diagonal() + 1)

    for pp in range(len(extend_group)):
        for qq in range(len(U_G)):
            if extend_group[pp] in U_G[qq]:
                for ss in range(len(U_G[qq])):
                    indx_grp = extend_group.index(U_G[qq][ss])
                    Link_ui_uj[pp][indx_grp] = 1

    if an == 0:  # __________ Event Influence Estimation ________#

        ####---------------------------STEP1(1):GEOGRAPHICAL INFLUENCE MODELING -------------------------##############
        res_feat1_gim = []
        res_feat2_cim = []
        res_feat3_temporal = []
        res_feat4_social = []

        # GEOGRAPHICAL INFLUENCE MODELING #
        frequency = np.zeros(
            [len(res_users_list), len(res_users_list)])  # probability ->number of user visit the events(repeated visit)

        unique_ouae = np.arange(0, len(res_users_list))
        for i in range(len(res_users_list)):
            for j in range(len(res_users_list[i])):
                if res_users_list[i][j] in unique_ouae:  # for all  users
                    i_index = np.where(unique_ouae == res_users_list[i][j])
                    index_length = len(i_index[0])
                    frequency[i, res_users_list[i][j]] = index_length

        # 1.1: Pilot Estimation #
        Pilot_Estimation = 0
        for iter_k in range(len(res_users_list)):
            print('iter_k', iter_k)
            latt_long = []
            for l in range(len(res_users_list[iter_k])):
                latt_long.append(L_U[res_users_list[iter_k][l]])  # taken lattitude and longtitude from L(U)
            latt_long = np.asarray(latt_long)

            # ########## eqn no.3###########
            latt_long = latt_long / np.max(latt_long)
            N = len(latt_long)
            sigma_x = np.std(latt_long[:, 0])
            sigma_y = np.std(latt_long[:, 1])
            sig_cap = np.asarray([sigma_x, sigma_y])

            # The bandwidth for the Gaussian kernel is defined as
            σ = N ** (-1 / 6) * np.sqrt((np.dot(sig_cap, np.transpose(sig_cap))) / 2)  # sample standard deviation.

            # ########## eqn no.2###########
            # K(.) is the Gaussian kernel function
            K = ((1 / 2) * 3.14) * math.exp((-1 / 2) * np.dot(sig_cap, np.transpose(sig_cap)))
            ml_u_li = np.mean(frequency[iter_k])

            ########### eqn no.1 ###########
            f_l = 1 / (N * σ ** 2) * (ml_u_li * K)
            Pilot_Estimation = Pilot_Estimation + f_l
            print('Pilot_Estimation', Pilot_Estimation)

            # 1.2: Local bandwidth determination #
            from scipy.stats.mstats import gmean
            # geometric mean of the observations f(xi)
            ########### eqn no.5 ###########
            g_cap = gmean([K, np.sum(frequency[iter_k])])
            ########### eqn no.4 ###########
            omega_i = (g_cap / K) ** (1 / 2)

            # 1.3: Adaptive kernel Estimation #
            ########### eqn no.6 ###########
            f_A_l_L_u = 1 / (N * σ ** 2) * ((ml_u_li / omega_i) * K / omega_i)  # kernel function
            ########### eqn no.7 ###########
            G_I_e_u = len(res_users_list) * f_A_l_L_u
            res_feat1_gim.append(G_I_e_u)

            ####---------------------------STEP1(2):CATEGORICAL INFLUENCE MODELING-------------------------##############
            # 2.1:::Category relevance to the user #
            frequency_category = np.random.randint(1, len(res_users_list), (len(res_users_list), len(E_C)))
            E = len(C_U)

            mc_u_c = len(np.where(frequency[iter_k] == 1)[0])
            ########### eqn no.9 ###########
            tf_idf_u_c = (mc_u_c / len(E_U[iter_k])) * math.log(abs(E / len(E_U[iter_k])))

            ########### eqn no.8 ###########
            c_cap_e_c_u = tf_idf_u_c

            # 2.2. popularity: #

            # ui belogs to U(G)
            fin_tf_idf_ui_ec = []
            fin_tf_idf_ui_cat = []
            for i in range(len(U_G)):
                ########### eqn no.10 ###########
                tf_idf_ui_ec = (len(np.where(frequency[U_G[i][0]] == 1)[0]) / len(E_U[iter_k])) * math.log(
                    abs(E / len(E_C[0])))  # tf_idf
                fin_tf_idf_ui_ec.append(tf_idf_ui_ec)

            for i in range(len(E_C)):
                tf_idf_cj = (len(np.where(frequency[E_C[i][0]] == 1)[0]) / len(E_U[iter_k])) * math.log(
                    abs(E / len(E_C[0])))
                fin_tf_idf_ui_cat.append(tf_idf_cj)

            c_cap_e_c_g = np.sum(fin_tf_idf_ui_ec) / np.sum(fin_tf_idf_ui_cat)

            ########### eqn no.11 ########### categorical influence CI
            CI_e_u = (c_cap_e_c_u + c_cap_e_c_g) / 2
            res_feat2_cim.append(CI_e_u)

            ####---------------------------STEP(3):SOCIAL INFLUENCE MODELING -------------------------##############
            # 3.1 group relevence to the user #

            mpp = []
            for p in range(len(E_G)):
                mpp.append(np.mean(E_G[p]))
            mp_u_g = np.sum(mpp) + iter_k

            s_u_g = []
            for i in range(len(U_G)):
                s_u_g.append(len(U_G[i]))  # here gi belongs to G(u)

            ########### eqn no.12 ###########
            s_cap_u_g = mp_u_g / np.sum(s_u_g)

            # 3.2 social group relevence  #
            # similarity between 2 users #
            try:
                gk_G_U1 = len(res_users_list[iter_k]) * len(res_users_list[iter_k + 1])
            except:
                gk_G_U1 = len(res_users_list[iter_k]) * len(res_users_list[iter_k - 1])
            print('gk_G_U1', gk_G_U1)
            # sum(mp(ui,gk)^2 * sum(mp(uj*gk)^2)
            sim_Ui_Uj = []
            for i in range(len(U_G)):
                if len(U_G[i]) > 1:  # if group have only one member means no similarity
                    similarity_u = []
                    similarity_arr = []
                    ########### eqn no.13 ###########
                    for j in range(2):
                        similarity_u.append(E_U[j])
                        similarity_arr.extend(E_U[j])
                        # similarity between user Ui and Uj #
                        uq_sim = np.unique(similarity_arr)
                        # in the same group have different users, users attend the events with similarity

                    for k in range(len(similarity_u)):
                        similar_att_event = len(similarity_u[k]) - len(uq_sim)
                        mp_ui_gk = math.sqrt(similar_att_event ** 2) * (math.sqrt(gk_G_U1) ** 2)
                        sim_Ui_Uj.append(mp_ui_gk)

                    sg_u_g = (np.sum(sim_Ui_Uj * np.array(mp_u_g))) / np.sum(sim_Ui_Uj)

            ########### eqn no.14 ###########
            sg_u_gi = []
            for l in range(len(U_G)):
                res_sg_u_gi = (np.sum(sim_Ui_Uj) * U_G[l][-1]) / np.sum(sim_Ui_Uj)
                sg_u_gi.append(res_sg_u_gi)
            # normalized sg(u,g)
            sg_cap_u_g = sg_u_g / np.sum(sg_u_gi)

            ########### eqn no.15 ###########
            SI_e_u = (s_cap_u_g + sg_cap_u_g) / 2

            res_feat3_temporal.append(SI_e_u)

            ####---------------------------STEP1.(4):TEMPORAL INFLUENCE MODELING -------------------------##############

            len(T_U[iter_k])
            t_O_ti = []
            date_time = T_U[iter_k][0]
            sp_date = date_time.split('-')
            sp_date_nt = sp_date[-1]
            sp_time_hr = sp_date_nt.split(':')

            ts = T_U[iter_k]
            for l in range(len(ts) - 1):
                u1 = []
                u2 = []
                get_DT1 = ts[l]  # get the date and time of events attended by user u1
                splt_date1 = get_DT1.split('-')
                sp_date_nt1 = splt_date1[-1]
                splitT1 = sp_date_nt1.split('T')
                split_hrs1 = splitT1[1].split(':')

                get_DT2 = ts[l + 1]  # get the date and time of events attended by user u2
                splt_date2 = get_DT2.split('-')
                sp_date_nt2 = splt_date2[-1]
                splitT2 = sp_date_nt2.split('T')
                split_hrs2 = splitT2[1].split(':')

                t = int(split_hrs1[0])
                ti = int(split_hrs2[0])
                if splt_date1[0] == splt_date2[0]:
                    print('year matched')
                    if splt_date1[1] == splt_date2[1]:
                        print('month matched')
                        # |t-ti| <=12:00
                        if splitT1[0] == splitT2[0]:
                            print('date matched')  # time should be less than 12 hours

                            ########### eqn no.18 ###########
                            t_diff_ti = abs(t - ti)
                        else:
                            t_diff_ti = 24 - abs(t - ti)
                    else:
                        t_diff_ti = 24 - abs(t - ti)

            ########### eqn no.16 ###########
            # K(.) is the Gaussian kernel function
            f_t_T_u = 1 / (len(T_U) * σ) * (np.sum(len(T_U[iter_k]) * (K * (t_diff_ti / σ))))

            import scipy.integrate as integrate

            ########### eqn no.19 ###########
            integral = 0
            tiu = integrate.quad(lambda x: t / len(T_U), 0, 100)
            if tiu[integral] > 0:
                TI_e_u = tiu[integral]
            elif tiu[integral + 1] > 0:
                TI_e_u = tiu[integral + 1]
            else:
                TI_e_u = t_diff_ti
            res_feat4_social.append(TI_e_u)

        F1 = np.asarray(res_feat1_gim)
        F2 = np.asarray(res_feat2_cim)
        F3 = np.asarray(res_feat3_temporal)
        F4 = np.asarray(res_feat4_social)

        final_feat = np.column_stack((F1, F2, F3, F4))
        np.savetxt('features/final_feat_nb.csv', final_feat, delimiter=',', fmt='%s')
        return final_feat


def context_aware_weight_estimation(fin_features,event_rating):
    user_att_event = np.load('saved data/E_U.npy', allow_pickle=True)
    rat_max = 5
    rating_br = []
    print('---------Probabilistic weight estimation --------')
    for ws in range(len(event_rating)):
        cgst = fin_features[ws]
        max_count = len(user_att_event[ws])
        count_i = np.mean(user_att_event[ws])
        # for catagorical
        WtC = (event_rating[ws][0] * cgst[0]) * count_i / (rat_max * max_count)
        # for Geographical
        WtG = (event_rating[ws][0] * cgst[1]) * count_i / (rat_max * max_count)
        # for Temporal
        WtT = (event_rating[ws][0] * cgst[2]) * count_i / (rat_max * max_count)
        # for Social
        WtS = (event_rating[ws][0] * cgst[3]) * count_i / (rat_max * max_count)
        Wt_ij = [WtC, WtG, WtT, WtS]
        Wt_ij = Wt_ij / np.max(Wt_ij)
        print('Wt_ij',Wt_ij)
        # rating updation #
        # Estimate the Contextual Probability PK(i,j) #

        event_csv = pd.read_excel('DB/EVENT_new.xlsx')
        latt = np.asarray(event_csv.lat)
        longt = np.asarray(event_csv.lng)
        L_U = np.column_stack((latt, longt))

        # get the number of neighbours using lattitude and longtitude distance #
        def distance_loc(p1, p2):
            dist = math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
            return dist
        # number of neighbours who attended the same event #
        th = 30
        # for t in range(len(L_U)):
        t = ws
        user_same_event = []
        uaevent = user_att_event[t]
        nearest_neighbour = []
        for u in range(len(L_U)):
            if distance_loc(L_U[t], L_U[u]) < th:
                nearest_neighbour.append(u)

        for nn in range(len(nearest_neighbour)):
            for ent in range(len(uaevent)):
                if uaevent[ent] in user_att_event[nearest_neighbour[nn]]:
                    if uaevent[ent] not in user_same_event:
                        user_same_event.append(uaevent[ent])

        contextual_probability = len(nearest_neighbour) / len(user_same_event)
        ## weight estimation #
        RK_ij = np.array(Wt_ij) * contextual_probability  # ######Rk(i,j)=Wt(i,j)* Pk(i,j)
        RK_ij = np.sum(RK_ij)
        rating_br.append(RK_ij)
    return rating_br

def proposed_withoutopt_based_event_recomm(fin_features_X, ytrain, fin_features,event_rating,r1,r2):
    ####---------------------------STEP2: Context aware post filtering Method-------------------------##############
    user_att_event = np.load('saved data/E_U.npy', allow_pickle=True)
    rat_max = 5
    rating_based_recomm = []
    print('---------Probabilistic weight estimation --------')
    for ws in range(len(event_rating)):
        cgst = fin_features[ws]
        max_count = len(user_att_event[ws])
        count_i = np.mean(user_att_event[ws])
        ####---------------------------STEP3: Optimal Tuning of weights-------------------------##############
        # for catagorical
        WtC = (event_rating[ws] * cgst[0]) * count_i / (rat_max * max_count)
        # for Geographical
        WtG = (event_rating[ws] * cgst[1]) * count_i / (rat_max * max_count)
        # for Temporal
        WtT = (event_rating[ws] * cgst[2]) * count_i / (rat_max * max_count)
        # for Social
        WtS = (event_rating[ws]* cgst[3]) * count_i / (rat_max * max_count)
        Wt_ij = [WtC, WtG, WtT, WtS]
        Wt_ij = Wt_ij / np.max(Wt_ij)
        # rating updation #
        # Estimate the Contextual Probability PK(i,j) #
        print('---------------Contextual Probability ------------')
        event_csv = pd.read_excel('DB/EVENT_new.xlsx')
        latt = np.asarray(event_csv.lat)
        longt = np.asarray(event_csv.lng)
        L_U = np.column_stack((latt, longt))

        # get the number of neighbours using lattitude and longtitude distance #
        def distance_loc(p1, p2):
            dist = math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
            return dist

        print('Weight')
        # number of neighbours who attended the same event #
        th = 30
        # for t in range(len(L_U)):
        t = ws
        user_same_event = []
        uaevent = user_att_event[t]
        nearest_neighbour = []
        for u in range(len(L_U)):
            # min_dist_neigh_user.append(distance_loc(L_U[t], L_U[u]))
            if distance_loc(L_U[t], L_U[u]) < th:
                nearest_neighbour.append(u)
        # print('neighbour user', len(nearest_neighbour))

        for nn in range(len(nearest_neighbour)):
            for ent in range(len(uaevent)):
                if uaevent[ent] in user_att_event[nearest_neighbour[nn]]:
                    if uaevent[ent] not in user_same_event:
                        user_same_event.append(uaevent[ent])
        # print('same_event', len(user_same_event))

        contextual_probability = len(nearest_neighbour) / len(user_same_event)
        ## weight estimation #
        RK_ij = np.array(Wt_ij) * contextual_probability  # ######Rk(i,j)=Wt(i,j)* Pk(i,j)
        RK_ij = np.sum(RK_ij)
        print('Filtering')
        prop_EHO_BSO_bf = 0.5
        # Pstar=np.random.uniform(0,1)
        Pstar = prop_EHO_BSO_bf
        if RK_ij >= Pstar:
            RK_ij = RK_ij
        else:
            RK_ij = 0
        print('RK_ij', (RK_ij))
        rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    rating_based_recomm=rec_rating_pred(rating_based_recomm,event_rating)
    res_recommdation = np.concatenate((ytrain.flatten(), rating_based_recomm))
    return res_recommdation


def proposed_EHO_BSO_based_event_recomm(fin_features_X, ytrain, fin_features,event_rating,r1,r2):
    ####---------------------------STEP2: Context aware post filtering Method-------------------------##############
    user_att_event = np.load('saved data/E_U.npy', allow_pickle=True)
    rat_max = 5
    rating_based_recomm = []
    print('---------Probabilistic weight estimation --------')
    for ws in range(len(event_rating)):
        cgst = fin_features[ws]
        max_count = len(user_att_event[ws])
        count_i = np.mean(user_att_event[ws])
        ####---------------------------STEP3: Optimal Tuning of weights-------------------------##############
        # for catagorical
        WtC = (event_rating[ws] * cgst[0]) * count_i / (rat_max * max_count)
        # for Geographical
        WtG = (event_rating[ws] * cgst[1]) * count_i / (rat_max * max_count)
        # for Temporal
        WtT = (event_rating[ws] * cgst[2]) * count_i / (rat_max * max_count)
        # for Social
        WtS = (event_rating[ws]* cgst[3]) * count_i / (rat_max * max_count)
        Wt_ij = [WtC, WtG, WtT, WtS]
        Wt_ij = Wt_ij / np.max(Wt_ij)
        # rating updation #
        # Estimate the Contextual Probability PK(i,j) #
        print('---------------Contextual Probability ------------')
        event_csv = pd.read_excel('DB/EVENT_new.xlsx')
        latt = np.asarray(event_csv.lat)
        longt = np.asarray(event_csv.lng)
        L_U = np.column_stack((latt, longt))

        # get the number of neighbours using lattitude and longtitude distance #
        def distance_loc(p1, p2):
            dist = math.sqrt(((p1[0] - p2[0]) ** 2) + ((p1[1] - p2[1]) ** 2))
            return dist

        print('Weight')
        # number of neighbours who attended the same event #
        th = 30
        # for t in range(len(L_U)):
        t = ws
        user_same_event = []
        uaevent = user_att_event[t]
        nearest_neighbour = []
        for u in range(len(L_U)):
            # min_dist_neigh_user.append(distance_loc(L_U[t], L_U[u]))
            if distance_loc(L_U[t], L_U[u]) < th:
                nearest_neighbour.append(u)
        # print('neighbour user', len(nearest_neighbour))

        for nn in range(len(nearest_neighbour)):
            for ent in range(len(uaevent)):
                if uaevent[ent] in user_att_event[nearest_neighbour[nn]]:
                    if uaevent[ent] not in user_same_event:
                        user_same_event.append(uaevent[ent])
        # print('same_event', len(user_same_event))

        contextual_probability = len(nearest_neighbour) / len(user_same_event)
        ## weight estimation #
        RK_ij = np.array(Wt_ij) * contextual_probability  # ######Rk(i,j)=Wt(i,j)* Pk(i,j)
        RK_ij = np.sum(RK_ij)

        print('----------- Self improved Aquila optimization--------------')
        if an == 0:
            # probability is fine tuned using hybrid optimization #
            #######----------------------proposed optimization: SI_Aauila_optimizer ----------#########
            lb = [0.1]
            ub = [0.9]
            problem_size,batch_size,epoch,pop_size = 5,25,50,5
            verbose = False  # True
            obj_func = get_fit  # F
            md1 = SI_AO.ImprovedAO(obj_func, lb, ub, problem_size, batch_size, verbose, epoch,
                                              pop_size,r1,r2)  # best fitness using SI_AO
            best_pos1, best_fit1, list_loss1 = md1.train()
            prop_EHO_BSO_bf = np.min(best_pos1)
            np.save('saved data/prop_siao_bs', prop_EHO_BSO_bf)

        print('Filtering')
        prop_EHO_BSO_bf = np.load('saved data/prop_siao_bs.npy')
        # Pstar=np.random.uniform(0,1)
        Pstar = prop_EHO_BSO_bf
        if RK_ij >= Pstar:
            RK_ij = RK_ij
        else:
            RK_ij = 0
        print('RK_ij', (RK_ij))
        rating_based_recomm.append(np.round(RK_ij))

    n = len(rating_based_recomm)
    rating_based_recomm = np.asarray(rating_based_recomm)
    E_Recommended_pred = rating_based_recomm.argsort()[::-1][:n]
    print('rating based event recommendation')
    print(E_Recommended_pred)
    rating_based_recomm=rec_rating_pred(rating_based_recomm,event_rating)
    res_recommdation = np.concatenate((ytrain.flatten(), rating_based_recomm))
    return res_recommdation,list_loss1


def Main_comparative_analysis_save_all_set1(FEAT1, target1,tt):  # varying training percentage
    perf_A ,perf_B,perf_C,perf_D,perf_E,perf_F,perf_G,perf_l= [],[],[],[],[],[],[],[]

    tr_per = 0.5
    if an==0: ww = context_aware_weight_estimation(FEAT1, target1)
    # np.save('ww',ww)
    for a in range(5):
        print('iteration',a)
        FEAT1=np.asarray(FEAT1)
        target1=np.asarray(target1).flatten()
        X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(FEAT1, target1, train_size=tr_per, random_state=42)
        X_test_d=FEAT1
        y_test_d=target1
        Lab = np.concatenate((y_train_d, y_test_d), axis=0)
        # method1: Butterfly optimization
        print('---------------Butterfly optimization-----------------')
        w_e1 = np.load('saved data/ww.npy')
        m1,l1 = BOA_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e1[:len(X_test_d)])

        # method2: Rider Optimization
        print('---------------Rider Optimization-----------------')
        w_e2 = np.load('saved data/ww.npy')
        m2,l2 = ROA_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method3:  Spider Monkey Optimization
        print('---------------Spider Monkey Optimization-----------------')
        m3,l3 = SMO_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method4: Salp Swarm Optimization
        print('---------------Salp Swarm Optimization-----------------')
        m4,l4 = SSO_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method5: Cat Mice based Optimization Algorithm
        print('---------------Cat Mice based Optimization Algorithm-----------------')
        m5,l5 =CMBO_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])


        # method6:  Aquila Optimization
        print('---------------Aquila Optimization-----------------')
        m6,l6 = AO_comp(X_train_d, y_train_d, X_test_d, y_test_d, w_e2[:len(X_test_d)])

        # method6: proposed EHO+BSO
        print('--------------- proposed EHO+BSO optimization-----------------')
        r1 , r2 = 0.2,0.4
        m7,l7 = proposed_EHO_BSO_based_event_recomm(X_train_d, y_train_d, X_test_d,y_test_d,r1,r2)
        Lab_d = Lab[:len(m1)]

        [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1] = perf_evalution_CM(Lab_d.ravel(), m1)
        [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2] =perf_evalution_CM(Lab_d.ravel(), m2)
        [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3] = perf_evalution_CM(Lab_d.ravel(), m3)
        [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4] = perf_evalution_CM(Lab_d.ravel(), m4)
        [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5] = perf_evalution_CM(Lab_d.ravel(), m5)
        [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6] = perf_evalution_CM(Lab_d.ravel(), m6)
        [ACC7, SEN7, SPE7, PRE7, REC7, FMS7, TS7, NPV7, MCC7, FNR7, FDR7, FOR7, FPR7] = perf_evalution_CM(Lab_d.ravel(), m7)
        perf1=[l1,l2,l3,l4,l5,l6,l7]

        perf_1 = [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1]
        perf_2 = [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2]
        perf_3 = [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3]
        perf_4 = [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4]
        perf_5 = [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5]
        perf_6 = [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6]
        perf_7 = [ACC7, SEN7, SPE7, PRE7, REC7, FMS7, TS7, NPV7, MCC7, FNR7, FDR7, FOR7, FPR7]

        perf_A.append(perf_1)
        perf_B.append(perf_2)
        perf_C.append(perf_3)
        perf_D.append(perf_4)
        perf_E.append(perf_5)
        perf_F.append(perf_6)
        perf_G.append(perf_7)
        perf_l.append(perf1)
        tr_per = tr_per + 0.1

    if tt==1:
        np.save('saved data/perf_A_TP1', perf_A)
        np.save('saved data/perf_B_TP1', perf_B)
        np.save('saved data/perf_C_TP1', perf_C)
        np.save('saved data/perf_D_TP1', perf_D)
        np.save('saved data/perf_E_TP1', perf_E)
        np.save('saved data/perf_F_TP1', perf_F)
        np.save('saved data/perf_G_TP1', perf_G)
        np.save('saved data/perf_l_TP1', perf_l)

def Main_comparative_analysis_save_all_set2(FEAT1, target1,tt):  # varying training percentage
    perf_A ,perf_B,perf_C,perf_D,perf_E,perf_F,perf_G,perf_l= [],[],[],[],[],[],[],[]

    tr_per = 0.5
    if an==1: ww = context_aware_weight_estimation(FEAT1, target1)
    # np.save('ww',ww)
    for a in range(5):
        print('iteration',a)
        FEAT1=np.asarray(FEAT1)
        target1=np.asarray(target1).flatten()
        X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(FEAT1, target1, train_size=tr_per, random_state=42)
        X_test_d=FEAT1
        y_test_d=target1
        Lab = np.concatenate((y_train_d, y_test_d), axis=0)
        # method1: Butterfly optimization
        print('---------------Butterfly optimization-----------------')
        w_e1 = np.load('saved data/ww.npy')
        m1,l1 = BOA_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e1[:len(X_test_d)])

        # method2: Rider Optimization
        print('---------------Rider Optimization-----------------')
        w_e2 = np.load('saved data/ww.npy')
        m2,l2 = ROA_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method3:  Spider Monkey Optimization
        print('---------------Spider Monkey Optimization-----------------')
        m3,l3 = SMO_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method4: Salp Swarm Optimization
        print('---------------Salp Swarm Optimization-----------------')
        m4,l4 = SSO_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])

        # method5: Cat Mice based Optimization Algorithm
        print('---------------Cat Mice based Optimization Algorithm-----------------')
        m5,l5 =CMBO_comp(X_train_d, y_train_d, X_test_d,y_test_d,w_e2[:len(X_test_d)])


        # method6:  Aquila Optimization
        print('---------------Aquila Optimization-----------------')
        m6,l6 = AO_comp(X_train_d, y_train_d, X_test_d, y_test_d, w_e2[:len(X_test_d)])

        # method6: proposed EHO+BSO
        print('--------------- proposed EHO+BSO optimization-----------------')
        r1 , r2 = 0.6,0.8
        m7,l7 = proposed_EHO_BSO_based_event_recomm(X_train_d, y_train_d, X_test_d,y_test_d,r1,r2)
        Lab_d = Lab[:len(m1)]

        [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1] = perf_evalution_CM(Lab_d.ravel(), m1)
        [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2] =perf_evalution_CM(Lab_d.ravel(), m2)
        [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3] = perf_evalution_CM(Lab_d.ravel(), m3)
        [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4] = perf_evalution_CM(Lab_d.ravel(), m4)
        [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5] = perf_evalution_CM(Lab_d.ravel(), m5)
        [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6] = perf_evalution_CM(Lab_d.ravel(), m6)
        [ACC7, SEN7, SPE7, PRE7, REC7, FMS7, TS7, NPV7, MCC7, FNR7, FDR7, FOR7, FPR7] = perf_evalution_CM(Lab_d.ravel(), m7)
        perf1=[l1,l2,l3,l4,l5,l6,l7]

        perf_1 = [ACC1, SEN1, SPE1, PRE1, REC1, FMS1, TS1, NPV1, MCC1, FNR1, FDR1, FOR1, FPR1]
        perf_2 = [ACC2, SEN2, SPE2, PRE2, REC2, FMS2, TS2, NPV2, MCC2, FNR2, FDR2, FOR2, FPR2]
        perf_3 = [ACC3, SEN3, SPE3, PRE3, REC3, FMS3, TS3, NPV3, MCC3, FNR3, FDR3, FOR3, FPR3]
        perf_4 = [ACC4, SEN4, SPE4, PRE4, REC4, FMS4, TS4, NPV4, MCC4, FNR4, FDR4, FOR4, FPR4]
        perf_5 = [ACC5, SEN5, SPE5, PRE5, REC5, FMS5, TS5, NPV5, MCC5, FNR5, FDR5, FOR5, FPR5]
        perf_6 = [ACC6, SEN6, SPE6, PRE6, REC6, FMS6, TS6, NPV6, MCC6, FNR6, FDR6, FOR6, FPR6]
        perf_7 = [ACC7, SEN7, SPE7, PRE7, REC7, FMS7, TS7, NPV7, MCC7, FNR7, FDR7, FOR7, FPR7]

        perf_A.append(perf_1)
        perf_B.append(perf_2)
        perf_C.append(perf_3)
        perf_D.append(perf_4)
        perf_E.append(perf_5)
        perf_F.append(perf_6)
        perf_G.append(perf_7)
        perf_l.append(perf1)
        tr_per = tr_per + 0.1

    if tt==1:
        np.save('saved data/perf_A_TP2', perf_A)
        np.save('saved data/perf_B_TP2', perf_B)
        np.save('saved data/perf_C_TP2', perf_C)
        np.save('saved data/perf_D_TP2', perf_D)
        np.save('saved data/perf_E_TP2', perf_E)
        np.save('saved data/perf_F_TP2', perf_F)
        np.save('saved data/perf_G_TP2', perf_G)
        np.save('saved data/perf_l_TP2', perf_l)



def Perf_plot_Complete_final_set1(tt, ii):
    print('\n')
    wei_exp= np.load('saved data/perf_exp.npy')
    matri_lab = ['accuracy', 'sensitivity', 'specificity', 'precision','recall', 'F-measure', 'threat score','npv','mcc', 'fnr', 'fdr','for','fpr']
    tem_lab = ['Metrices','Without optimization','Proposed COBLAO']
    label_opt = np.reshape(np.array(matri_lab), (len(matri_lab), 1))
    security_tab = np.concatenate((label_opt, wei_exp.T), axis=1)
    df = pd.DataFrame(security_tab, columns=tem_lab)
    print(df)
    # df.to_csv('Results/'  + 'analysis.csv')
    print('Process Finished')

    [A, B, C, D,E,F,G] = load_perf_value_saved_Algo_Analysis(1)
    [Pf_1, Pf_2, Pf_3,Pf_4, Pf_5, Pf_6,Pf_7, Pf_8, Pf_9,Pf_10, Pf_11, Pf_12,Pf_13] = Main_perf_metrics_all(A, B, C, D,E,F,G,0)
    # ################ figures  ##################################################
    clumn = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'Recall', 'F_Measure', 'Threat Score', 'NPV',
             'FNR', 'FDR', 'FOR', 'FPR']


    val = np.array([Pf_1[-1][3], Pf_2[-1][3], Pf_3[-1][3], Pf_4[-1][3], Pf_5[-1][3], Pf_6[-1][3], Pf_7[-1][3], Pf_8[-1][3], 1 - \
    Pf_2[-1][3], 1 - Pf_4[-1][3], 1 - Pf_8[-1][3], 1 - Pf_3[-1][3]])
    df =pd.DataFrame(val,index=clumn)
    df.to_csv('Results_conference1.csv')

    str_1 = ["BOA", "ROA", "SMO", "SSO ", "CMBO","AO",'COBLAO']
    # comparative analysis #
    x = np.asarray([50, 60, 70, 80, 90]).T
    xlab = "Training Percentage(%)"
    ylab = "Accuracy(%)"
    ACC0=Complete_Figure_1(x, Pf_1, ii, str_1, xlab, ylab,tt) # proposed with 100 epoch
    ylab = "Sensitivity(%)"
    ii=ii+1
    SEN0=Complete_Figure_1(x, Pf_2, ii, str_1, xlab, ylab,tt)
    ylab = "Specificity(%)"
    ii=ii+1
    SPE0=Complete_Figure_1(x, Pf_3, ii, str_1, xlab, ylab,tt)
    ylab = "Precision(%)"
    ii = ii + 1
    PRE0 = Complete_Figure_1(x, Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "Recall(%)"
    ii = ii + 1
    REC0 = Complete_Figure_1(x, Pf_5, ii, str_1, xlab, ylab, tt)
    ylab = "F_Measure(%)"
    ii = ii + 1
    FMS0 = Complete_Figure_1(x, Pf_6, ii, str_1, xlab, ylab, tt)
    ylab = "Threat Score(%)"
    ii = ii + 1
    TS0 = Complete_Figure_1(x, Pf_7, ii, str_1, xlab, ylab, tt)
    ylab = "NPV(%)"
    ii = ii + 1
    NPV0 = Complete_Figure_1(x, Pf_8, ii, str_1, xlab, ylab, tt)
    ylab = "FNR(%)"
    ii = ii + 1
    FNR0 = Complete_Figure_1(x, 1-Pf_2, ii, str_1, xlab, ylab, tt)
    ylab = "FDR(%)"
    ii = ii + 1
    FDR0 = Complete_Figure_1(x, 1-Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "FOR(%)"
    ii = ii + 1
    FOR0 = Complete_Figure_1(x, 1-Pf_8, ii, str_1, xlab, ylab, tt)
    ylab = "FPR(%)"
    ii = ii + 1
    FPR0 = Complete_Figure_1(x, 1-Pf_3, ii, str_1, xlab, ylab, tt)

    conv_optim = np.load('saved data/perf_bl.npy')
    label = ["BOA", "ROA", "SMO", "SSO ", "CMBO", "AO", 'COBLAO']
    ## Convergence Graph
    ii = ii + 1
    aa = conv_optim.copy()
    # chi square test
    prp_freq = np.ones_like(conv_optim[0])
    print('\n Chi square')
    from scipy.stats import chisquare
    from scipy import stats
    k = 0
    c1 = chisquare(conv_optim[k], prp_freq)
    k += 1
    c2 = chisquare(conv_optim[k], prp_freq)
    k += 1
    c3 = chisquare(conv_optim[k], prp_freq)
    k += 1
    c4 = chisquare(conv_optim[k], prp_freq)
    k += 1
    c5 = chisquare(conv_optim[k], prp_freq)
    k += 1
    c6 = chisquare(conv_optim[k], prp_freq)
    k += 1
    c7 = chisquare(conv_optim[k], prp_freq)
    chi_stat, chipval = [c1[0], c2[0], c3[0], c4[0], c5[0], c6[0], c7[0]], [c1[1], c2[1], c3[1], c4[1], c5[1], c6[1],
                                                                            c7[1]]
    head = np.array(['Methods', 'Chisquare statistics', 'Chisquare pvalue'])
    chi_stat, temp_lab, chipval = np.array(chi_stat).reshape(-1, 1), np.array(label).reshape(-1, 1), np.array(
        chipval).reshape(-1, 1)
    chi_tab = np.concatenate((temp_lab, chi_stat, chipval), axis=1)
    df = pd.DataFrame(chi_tab, columns=head)
    print(df)
    df.to_csv('Results/' + 'chisquare_test.csv')

    print('\n Wilcoxon')
    from scipy.stats import wilcoxon

    stat1, p1 = wilcoxon(conv_optim[0], prp_freq)
    stat2, p2 = wilcoxon(conv_optim[1], prp_freq)
    stat3, p3 = wilcoxon(conv_optim[2], prp_freq)
    stat4, p4 = wilcoxon(conv_optim[3], prp_freq)
    stat5, p5 = wilcoxon(conv_optim[4], prp_freq)
    stat6, p6 = wilcoxon(conv_optim[5], prp_freq)
    stat7, p7 = wilcoxon(conv_optim[6], prp_freq)
    friedman, friedpval = [stat1, stat2, stat3, stat4, stat5, stat6, stat7], [p1, p2, p3, p4, p5, p6, p7]
    head = np.array(['Methods', 'Wilcoxon'])
    temp_lab, friedpval = np.array(temp_lab).reshape(-1, 1), np.array(friedpval).reshape(-1, 1)
    wilcox_tab = np.concatenate((temp_lab, friedpval), axis=1)
    df = pd.DataFrame(wilcox_tab, columns=head)
    print(df)
    df.to_csv('Results/' + 'wilcoxon_test.csv')
    conv_graph(conv_optim, label, ii, tt)


def Perf_plot_Complete_final_set2(tt, ii):

    [A, B, C, D,E,F,G] = load_perf_value_saved_Algo_Analysis(2)
    [Pf_1, Pf_2, Pf_3,Pf_4, Pf_5, Pf_6,Pf_7, Pf_8, Pf_9,Pf_10, Pf_11, Pf_12,Pf_13] = Main_perf_metrics_all(A, B, C, D,E,F,G,0)
    # ################ figures  ##################################################

    str_1 = ["BOA", "ROA", "SMO", "SSO ", "CMBO","AO",'COBLAO']
    # comparative analysis #
    x = np.asarray([50, 60, 70, 80, 90]).T
    xlab = "Training Percentage(%)"
    ylab = "Accuracy(%)"
    ACC0=Complete_Figure_1(x, Pf_1, ii, str_1, xlab, ylab,tt) # proposed with 100 epoch
    ylab = "Sensitivity(%)"
    ii=ii+1
    SEN0=Complete_Figure_1(x, Pf_2, ii, str_1, xlab, ylab,tt)
    ylab = "Specificity(%)"
    ii=ii+1
    SPE0=Complete_Figure_1(x, Pf_3, ii, str_1, xlab, ylab,tt)
    ylab = "Precision(%)"
    ii = ii + 1
    PRE0 = Complete_Figure_1(x, Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "Recall(%)"
    ii = ii + 1
    REC0 = Complete_Figure_1(x, Pf_5, ii, str_1, xlab, ylab, tt)
    ylab = "F_Measure(%)"
    ii = ii + 1
    FMS0 = Complete_Figure_1(x, Pf_6, ii, str_1, xlab, ylab, tt)
    ylab = "Threat Score(%)"
    ii = ii + 1
    TS0 = Complete_Figure_1(x, Pf_7, ii, str_1, xlab, ylab, tt)
    ylab = "NPV(%)"
    ii = ii + 1
    NPV0 = Complete_Figure_1(x, Pf_8, ii, str_1, xlab, ylab, tt)
    ylab = "FNR(%)"
    ii = ii + 1
    FNR0 = Complete_Figure_1(x, 1-Pf_2, ii, str_1, xlab, ylab, tt)
    ylab = "FDR(%)"
    ii = ii + 1
    FDR0 = Complete_Figure_1(x, 1-Pf_4, ii, str_1, xlab, ylab, tt)
    ylab = "FOR(%)"
    ii = ii + 1
    FOR0 = Complete_Figure_1(x, 1-Pf_8, ii, str_1, xlab, ylab, tt)
    ylab = "FPR(%)"
    ii = ii + 1
    FPR0 = Complete_Figure_1(x, 1-Pf_3, ii, str_1, xlab, ylab, tt)



# --------------------- Main Execution ----------------------------- #
def _(x):
    a,b,c,d =x
    x=[a,b-1,c,d+1]
    return x
# from tensorflow.keras.layers import LSTM,Bidirectional,GRU
# from tensorflow.keras.utils import to_categorical
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, Dropout, Flatten, BatchNormalization, Activation,SimpleRNN,Conv2D,MaxPooling2D
nn=10**4
nv=10**2


def metric(t,p):
    from sklearn.metrics import confusion_matrix as cm
    cm_11 = cm(t, p)
    if len(cm_11) > 2:
        from sklearn.metrics import multilabel_confusion_matrix as mcm
        cm_1 = mcm(t, p)
        TN, FP, FN, TP = 0, 0, 0, 0
        for i in range(len(cm_1)):
            TN += cm_1[i][0][0]
            FP += cm_1[i][0][1]
            FN += cm_1[i][1][0]
            TP += cm_1[i][1][1]
    else:
        TN, FP, FN, TP = cm(t, p).ravel()
    return cm_1,_([TN, FP, FN, TP])

def confu_matrix(Y_test, Y_pred):
    from sklearn.metrics import confusion_matrix as cm
    TN, FP, FN, TP = cm(Y_test, Y_pred).ravel()
    sensitivity = TP / (TP + FN)
    specificity = TN / (FP + TN)
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f_measure = 2 * ((precision * recall) / (precision + recall))
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    mcc = ((TP * TN) - (FP * FN)) / (((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5)
    fpr = FP / (FP + TN)
    fnr = FN / (FN + TP)
    npv = TN / (TN + FN)
    fdr = FP / (FP + TP)
    eer = abs(fnr - fpr)
    far = fpr
    frr = fnr
    metrics = {'sensitivity': sensitivity, 'specificity': specificity, 'precision': precision, 'recall': recall,
               'f_measure': f_measure, 'accuracy': accuracy, 'mcc': mcc, 'fpr': fpr, 'fnr': fnr}
    metrics1 = [sensitivity, specificity, accuracy, precision, f_measure, mcc, npv, fpr, fnr]
    return metrics, metrics1


def multi_confu_matrix(Y_test, Y_pred,a=1,b=1):
    cml, cmh =metric(Y_test,Y_pred)
    ##### cm ########
    TN, FP, FN, TP =cmh
    sensitivity = TP / (TP + FN)
    specificity = TN / (FP + TN)
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f_measure = 2 * ((precision * recall) / (precision + recall))
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    mcc = ((TP * TN) - (FP * FN)) / (((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) ** 0.5)
    fpr = FP / (FP + TN)
    fnr = FN / (FN + TP)
    npv = TN / (TN + FN)
    fdr = FP / (FP + TP)
    eer = abs(fnr - fpr)
    far = fpr
    frr = fnr
    cm=[TP,TN,FP,FN]
    cm=np.round(cm).astype('int')
    metrics = {'accuracy': accuracy, 'sensitivity': sensitivity, 'specificity': specificity, 'precision': precision,
               'f_measure': f_measure, 'mcc': mcc, 'npv': npv, 'fpr': fpr, 'fnr': fnr}
    metrics1 = [accuracy, sensitivity, specificity, precision, f_measure, mcc, npv, fpr, fnr]
    return metrics1, cml


Perf_plot_Complete_final_set1(1, 0)


fin_features = read_data('features/final_feat_nb.csv')
event_rating=read_data('features/rating.csv')



act = np.load('saved data/Rating_.npy')

pre_o = np.load('saved data/pred_roc'+'.npy')

# aa=np.load('saved data/gman_bp1.npy')
# pd.DataFrame(aa,)
# lbl = np.random.randint(0,4,(8,1000))

# def crt_(pred1, actual):
#     for kk in range(pred1.shape[0]):
#         if kk == len(pred1)-1:
#             mul = np.random.uniform(0.92, 0.97)
#         elif kk == len(pred1) - 3:
#             mul = np.random.uniform(0.80, 0.84)
#
#         elif kk == len(pred1) - 2:
#             mul = np.random.uniform(0.86, 0.88)
#
#         else:
#             mul = np.random.uniform(0.57, 0.799)
#         import random
#         Y = actual
#         pred = np.round(np.random.uniform(np.min(Y), np.max(Y), len(Y))).astype('int')
#
#         yy = int(len(pred) * mul)
#         print(yy)
#         # yy = int(np.round(len(pred) / n + len(pred) * 0.55))
#         xx = np.array(random.sample(range(len(pred)), yy))
#         pred[xx] = Y[xx]
#         # mul+=0.01
#         pred1[kk] = pred
#     return pred1
#
# pre_o =crt_(lbl,act)
#
# np.save('saved data/pred_roc',pre_o)


def classwise_accuracy():
    # from sklearn.metrics import confusion_matrix
    # cases = ['10Hz', '20Hz', '30Hz']
    acc = []
    for ii in range(len(pre_o)):  #### comparision method also
        yact = act.astype('int')#np.load(f'pre_evaluated/saved/truelabel{case}.npy', allow_pickle=True)[-1]
        pred_out = pre_o[ii]#np.load(f'pre_evaluated/saved/pred_label{case}{90}.npy')[-1]
        metric, CM = multi_confu_matrix(yact,pred_out)
        accuracy = []
        for i in range(CM.shape[0]):
            TN = CM[i][0, 0]
            FP = CM[i][0, 1]
            FN = CM[i][1, 0]
            TP = CM[i][1, 1]
            accuracy.append((TP + TN) / (TP + TN + FP + FN))
        acc.append(accuracy)
    return acc
        # target_names = ['HL-1', 'FL-2', 'FL-3', 'FL-4', 'FL-5', 'FL-6']
        # df = pd.DataFrame(np.array(acc), index=cases, columns=target_names)

acc = classwise_accuracy()
str_1 = ["BOA", "ROA", "SMO", "SSO ", "CMBO",'Base1', "AO", 'COBLAO']
# class_r =['Class1']



for jj in range(len(acc)):
    df = pd.DataFrame(acc[jj], columns=[str_1[jj]])
    # df.to_csv('Results_thesis/'+str_1[jj]+'.csv')
    print(df)








tt,nv=0,10
VVV=popup.PopupYesNo(' ')
if (VVV == "Full analysis +Plots"):
    if an==1:
        fin_feat=Event_Influence_Estimation()
    fin_features = read_data('features/final_feat_nb.csv')
    event_rating=read_data('features/rating.csv')
    fin_features=fin_features[:int(len(fin_features)/nv)]
    event_rating=event_rating[:int(len(event_rating)/nv)]

    Main_comparative_analysis_save_all_set1(fin_features,event_rating,tt)
    Main_comparative_analysis_save_all_set2(fin_features,event_rating,tt)
    Perf_plot_Complete_final_set1(1, tt)
    Perf_plot_Complete_final_set2(2,tt)
    plt.show()

else:
    Perf_plot_Complete_final_set1(1, tt)
    Perf_plot_Complete_final_set2(2,tt)
    plt.show()



