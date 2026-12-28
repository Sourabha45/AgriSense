import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

def magnitude_prune(weights,sparsity):
    a=np.asarray(weights,dtype=float).copy();flat=a.reshape(-1);count=int(flat.size*np.clip(sparsity,0,1));flat[np.argsort(abs(flat),kind='stable')[:count]]=0;return a
def compute_sparsity(weights):
    a=np.asarray(weights);return float(np.mean(a==0)) if a.size else 0.
def structured_prune_neurons(weight_matrix,fraction):
    W=np.asarray(weight_matrix);count=int(W.shape[1]*np.clip(fraction,0,1));keep=np.ones(W.shape[1],dtype=bool);keep[np.argsort(np.linalg.norm(W,axis=0))[:count]]=False;return W[:,keep]
def quantize_int8(weights):
    W=np.asarray(weights,dtype=float);maximum=float(np.max(np.abs(W))) if W.size else 0.;scale=maximum/127 if maximum else 1.;return np.clip(np.rint(W/scale),-127,127).astype(np.int8),scale
def dequantize(q,scale):return np.asarray(q,dtype=float)*scale
def lora_decompose(W,rank):
    U,s,V=np.linalg.svd(np.asarray(W),full_matrices=False);r=min(rank,len(s));root=np.sqrt(s[:r]);return U[:,:r]*root,root[:,None]*V[:r]
def train_teacher(X,y):return RandomForestClassifier(n_estimators=200,random_state=42).fit(X,y)
def train_student(X,teacher,max_depth=5):return DecisionTreeClassifier(max_depth=max_depth,random_state=42).fit(X,teacher.predict(X))
def distillation_fidelity(student,teacher,X):return float(np.mean(student.predict(X)==teacher.predict(X)))
