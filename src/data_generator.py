import numpy as np
import pandas as pd

def generate_data(n=2000, shift=False):
    np.random.seed(0)
    g = np.random.binomial(1,0.5,n)
    x1 = np.random.normal(g,1)
    x2 = np.random.normal(0,1,n)

    logit = 0.7*x1 - 0.4*x2 + 0.5*g
    p = 1/(1+np.exp(-logit))
    y = np.random.binomial(1,p)

    if shift:
        x1 += np.random.normal(0.3,0.2,n)

    return pd.DataFrame({"x1":x1,"x2":x2,"group":g,"y":y})