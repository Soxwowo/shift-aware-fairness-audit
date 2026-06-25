import matplotlib.pyplot as plt

def plot(b,i):
    keys=["acc","dp"]
    plt.bar([0,1],[b["acc"],i["acc"]])
    plt.savefig("outputs/out.png")