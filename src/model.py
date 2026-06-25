import numpy as np

class FairModel:
    def __init__(self, model):
        self.model = model
        self.t = {}

    def fit(self,X,y):
        p = self.model.predict_proba(X)[:,1]
        g = X["group"].values
        for gi in [0,1]:
            best=0.5
            for t in [0.3,0.4,0.5,0.6,0.7]:
                pred = (p[g==gi]>t).astype(int)
                score = pred.mean()
                best = t if score>0 else best
            self.t[gi]=best

    def predict(self,X):
        p = self.model.predict_proba(X)[:,1]
        g = X["group"].values
        return (p > np.array([self.t[i] for i in g])).astype(int)