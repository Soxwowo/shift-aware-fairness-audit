from src.data_generator import generate_data
from src.preprocessing import split
from src.baseline import train_baseline
from src.model import FairModel
from src.evaluation import evaluate

def main():
    tr = generate_data(2000)
    te = generate_data(1000,shift=True)

    Xtr,Xte,ytr,yte = split(tr)

    base = train_baseline(Xtr,ytr)
    bres = evaluate(base,Xte,yte)

    fm = FairModel(base)
    fm.fit(Xtr,ytr)
    fres = evaluate(fm,Xte,yte)

    print("baseline",bres)
    print("fair",fres)

if __name__=="__main__":
    main()