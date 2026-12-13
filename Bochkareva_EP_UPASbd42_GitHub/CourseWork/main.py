import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

OUT = Path(__file__).parent

def run(depth, activation, seed=42):
    rng = np.random.default_rng(seed)
    sizes = [64] + [64]*depth + [10]
    W = [rng.normal(0, np.sqrt(1/a), (a,b)) for a,b in zip(sizes,sizes[1:])]
    B = [np.zeros(b) for b in sizes[1:]]
    def forward(x):
        A = [x]
        for w,b in zip(W[:-1],B[:-1]):
            z = A[-1] @ w + b
            A.append(1/(1+np.exp(-np.clip(z,-50,50))) if activation=='Sigmoid' else np.maximum(z,0))
        z = A[-1] @ W[-1] + B[-1]
        p = np.exp(z-z.max(axis=1,keepdims=True)); A.append(p/p.sum(axis=1,keepdims=True))
        return A
    history=[]; first=None
    for epoch in range(80):
        for idx in np.array_split(rng.permutation(len(X_train)),23):
            A=forward(X_train[idx]); delta=A[-1].copy(); delta[np.arange(len(idx)),y_train[idx]]-=1; delta/=len(idx)
            gw=[]; gb=[]
            for i in reversed(range(len(W))):
                gw.insert(0,A[i].T@delta); gb.insert(0,delta.sum(axis=0))
                if i: delta=(delta@W[i].T)*(A[i]*(1-A[i]) if activation=='Sigmoid' else (A[i]>0))
            if first is None: first=[np.linalg.norm(g) for g in gw]
            for i in range(len(W)): W[i]-=.15*gw[i]; B[i]-=.15*gb[i]
        p=forward(X_train)[-1]; v=forward(X_val)[-1]
        history.append([-np.log(p[np.arange(len(p)),y_train]+1e-12).mean(), accuracy_score(y_val,v.argmax(1))])
    pred=forward(X_test)[-1].argmax(1)
    return np.array(history),first,pred

if __name__=='__main__':
    X,y=load_digits(return_X_y=True); X=X/16
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    X_train,X_val,y_train,y_val=train_test_split(X_train,y_train,test_size=.25,stratify=y_train,random_state=42)
    rows=[]; histories={}; grads={}; preds={}
    for depth in [1,3,5]:
        for act in ['Sigmoid','ReLU']:
            h,g,p=run(depth,act); name=f'{act}, L={depth}'; histories[name]=h; grads[name]=g; preds[name]=p
            rows.append([name,g[0],g[-1],g[0]/g[-1],h[-1,0],h[-1,1],accuracy_score(y_test,p)])
    df=pd.DataFrame(rows,columns=['Model','First gradient','Last gradient','Ratio','Train loss','Validation accuracy','Test accuracy']); df.to_csv(OUT/'results.csv',index=False); print(df.to_string(index=False))
    for col,name,yl in [(0,'loss','Cross-entropy'),(1,'validation','Validation accuracy')]:
        plt.figure(figsize=(8,4.5))
        for label,h in histories.items(): plt.plot(range(1,81),h[:,col],label=label)
        plt.xlabel('Epoch'); plt.ylabel(yl); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(OUT/(name+'.png'),dpi=160); plt.close()
    plt.figure(figsize=(8,4.5))
    for name,g in grads.items(): plt.semilogy(range(1,len(g)+1),g,'o-',label=name)
    plt.xlabel('Layer (input to output)'); plt.ylabel('Gradient Frobenius norm'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(OUT/'gradients.png',dpi=160); plt.close()
    best=df.loc[df['Validation accuracy'].idxmax(),'Model']; ConfusionMatrixDisplay(confusion_matrix(y_test,preds[best])).plot(cmap='Blues'); plt.title(best); plt.tight_layout(); plt.savefig(OUT/'confusion.png',dpi=160); plt.close()
    fig,axes=plt.subplots(2,5,figsize=(7,3))
    for j,ax in enumerate(axes.flat): ax.imshow(X[y==j][0].reshape(8,8),cmap='gray'); ax.set_title(str(j)); ax.axis('off')
    fig.tight_layout(); fig.savefig(OUT/'digits.png',dpi=160); plt.close(fig)
