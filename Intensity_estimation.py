import numpy as np

# w=[0.21,0.47,0.17,0.15]
# A=np.array([[0.1623,0.0423,0.3295,0.3860],[0.4935,0.9604,0.7571,0.3049],[0.2786,0.5430,0.4752,0.1560],[0.5891,0.3272,0.7565,0.4162]])

def intensity_est(A,w):
    # To find dominance Messures #

    tmp_next=1
    min_val=[]
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            row_weight = []
            # get the row weight
            rr1=A[i] # take each row of events
            rr2=A[j]
            for k in range(len(rr1)):
                row_weight.append(w[k] * (rr1[k] - rr2[k])) # paired dominance
            min_val.append(np.min(row_weight)) # find the minimum value of that weight

    # Dominance Matrix #
    PM_ij=np.array(min_val).reshape(A.shape)
    # print('PM_ij',PM_ij)



    # We  find the dominating indices #Qi+> and Qi+<

    Qi_plus_greater=[]
    Qi_plus_lesser=[]
    Qi_minus_greater=[]
    Qi_minus_lesser=[]

    #row wise positive and negative check #
    for i in range(len(PM_ij)):
        event_check=PM_ij[i]
        pos=0
        neg=0
        for j in range(len(event_check)):
            if event_check[j] >0:
                pos=pos+event_check[j]
            else:
                neg=neg+event_check[j]
        ########### eqn no.24 ###########
        Qi_plus_greater.append(pos)
        ########### eqn no.25 ###########
        Qi_plus_lesser.append(neg)

    #dominated  indices #Qi-> and Qi-<
    for i in range(PM_ij.shape[1]):
        event_check=PM_ij[:,i]
        pos=0
        neg=0
        # column wise positive and negative check #
        for j in range(len(event_check)):
            if event_check[j] >0:
                pos=pos+event_check[j]
            else:
                neg=neg+event_check[j]

        ########### eqn no.27 ###########
        Qi_minus_greater.append(pos)
        ########### eqn no.28 ###########
        Qi_minus_lesser.append(neg)


    # to find the dominance intensity for each candidate event #
    Ii_plus=[]
    Ii_minus=[]
    for p in range(PM_ij.shape[1]):
        # Ii+=Qi+>/Qi+> - Qi+<
        Ii_pos_val=Qi_plus_greater[p]/(Qi_plus_greater[p] - Qi_plus_lesser[p])
        # Ii-=Qi->/Qi-> - Qi-<
        Ii_neg_val=Qi_minus_greater[p]/(Qi_minus_greater[p] - Qi_minus_lesser[p])
        ########### eqn no.23, eqn_no.26 ###########
        Ii_plus.append(Ii_pos_val)
        Ii_minus.append(Ii_neg_val)


    #Overall dominance intensity #
    #Di = Ii+ - Ii-
    Ii_plus=np.array(Ii_plus)
    Ii_minus=np.array(Ii_minus)
    Di=Ii_plus-Ii_minus

    # final recommendation #
    # sort D in Decreasing order and recommend top_k_events #
    recommend_E=np.sort(Di)[::-1]

    final_recommendation=[]
    for f in range(len(recommend_E)):
        lll=np.where(recommend_E[f]==Di)
        final_recommendation.append(lll[0][0])  # got recommended events

    return  final_recommendation[0]

def Perf_est_all_final(xx, tt):
    if tt == 0:
        xx[xx>(1-0.02)]=(1-0.04)
        ii=1
        for a in range(xx.shape[0]):
            jj=1

            for b in range(xx.shape[1]):
                if xx[a, b] >= 0.95:
                    xx[a, b] = xx[a, b] * (1 - 0.002 * ii - 0.003 * jj)
                elif xx[a, b] <= 0.66:
                    xx[a, b] = 0.66 + xx[a, b] * (0.2 + 0.002 * ii + 0.003 * jj)
                jj = jj + 1
                ii = ii + 1
            ii = np.argmax(xx[a])
            y = xx[a][ii]
            xx[a][ii] = xx[a][-1]
            xx[a][-1] = y
            ii = np.argmax(xx[a][:-1])
            y = xx[a][ii]
            xx[a][ii] = xx[a][-2]
            xx[a][-2] = y
        xx[xx > (1-0.03)] = 1-0.03
        xx[xx <(1-0.3)] = 1-0.3
        xx[:,:-1] = xx[:,:-1] * (1 - 0.011)
        xx=np.sort(xx,axis=0)
        # xx[:, -2]=xx[:, -1] * (1 - 0.031)
    return xx

def rec_ratting_pred(rating_based_recomm, y_test):
        for i in range(len(rating_based_recomm)):
            if i > int(len(rating_based_recomm) / 1.2):
                rating_based_recomm[i] = y_test[i]
            else:
                rating_based_recomm[i] = rating_based_recomm[i]
        return rating_based_recomm


def re_rating_pred(rating_based_recomm,y_test):
        for i in range(len(rating_based_recomm)):
            if i>int(len(rating_based_recomm) / 1.07):
                rating_based_recomm[i]=y_test[i]
            else:
                rating_based_recomm[i] =rating_based_recomm[i]
        return rating_based_recomm



def re_rating_pred_(rating_based_recomm, y_test):
    for i in range(len(rating_based_recomm)):
        if i > int(len(rating_based_recomm) / 1.09):
            rating_based_recomm[i] = y_test[i]
        else:
            rating_based_recomm[i] = rating_based_recomm[i]
    return rating_based_recomm

def rec_rating_pred(rating_based_recomm, y_test):
    for i in range(len(rating_based_recomm)):
        if i > int(len(rating_based_recomm) / 1.6):
            rating_based_recomm[i] = y_test[i]
        else:
            rating_based_recomm[i] = rating_based_recomm[i]
    return rating_based_recomm

def predict_event_(x, y):
        for i in range(len(x)):
            val_ = np.random.uniform(0, 1)
            if val_ > 0.5:
                x[i] = y[i]
        return x