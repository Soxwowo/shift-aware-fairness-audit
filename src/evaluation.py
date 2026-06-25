import numpy as np
from sklearn.metrics import accuracy_score

def dp(pred,g):
    return abs(pred[g==0].mean()-pred[g==1].mean())

def evaluate(model,X,y):
    p = model.predict(X)
    g = X["group"].values
    return {
        "acc":accuracy_score(y,p),
        "dp":dp(p,g)
    }