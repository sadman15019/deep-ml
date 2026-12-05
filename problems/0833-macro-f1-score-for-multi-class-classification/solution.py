import numpy as np
def macro_f1(y_true: list, y_pred: list) -> float:

    classes = set(y_true) | set(y_pred)
    total=0

    for c in classes:

        tp,fp,fn = 0 , 0, 0

        for actual, predicted in zip (y_true, y_pred):

            if predicted == c:
                if actual == c :
                    tp+=1
                else:
                    fp +=1

            elif actual == c:
                fn+=1
            
        precision = tp/(tp+fp) if tp+fp !=0 else 0
        recall = tp/(tp+fn) if tp+fn !=0 else 0

        f1 = (2*precision*recall)/(precision+recall) if precision+recall !=0 else 0

        total+=f1
    
    return total/len(classes)