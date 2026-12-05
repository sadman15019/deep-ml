import numpy as np
def macro_f1(y_true: list, y_pred: list) -> float:
    number0fclass = len(set(y_true) | set(y_pred))

    classwisestat = np.zeros((number0fclass,4))
    for i in range(number0fclass):
        for j in range(len(y_true)):
            if(y_pred[j]==i):
                if(y_pred[j]==y_true[j]):
                    classwisestat[i,0]+=1
                else:
                    classwisestat[i,1]+=1
            else:
                if(y_true[j]==i):
                    classwisestat[i,3]+=1
                else:
                    classwisestat[i,2]+=1

    total=0
    for i in range(number0fclass):
        if classwisestat[i,0]+classwisestat[i,1] == 0:
            precision = 0
        else:
            precision = classwisestat[i,0]/(classwisestat[i,0]+classwisestat[i,1])

        if classwisestat[i,0]+classwisestat[i,3] == 0:
            recall=0
        else:
            recall = classwisestat[i,0]/(classwisestat[i,0]+classwisestat[i,3])
        
        if precision+recall == 0:
            f1=0
        else:
            f1 = (2*precision*recall)/(precision+recall)

        total+=f1

    return total/number0fclass




