from sklearn.linear_model import LogisticRegression

def train_baseline(X,y):
    m = LogisticRegression()
    m.fit(X,y)
    return m