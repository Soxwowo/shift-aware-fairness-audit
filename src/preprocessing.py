from sklearn.model_selection import train_test_split

def split(df):
    X = df[["x1","x2","group"]]
    y = df["y"]
    return train_test_split(X,y,test_size=0.3,random_state=1)