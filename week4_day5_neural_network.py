import numpy as np

def sigmoid(x): return 1/(1+np.exp(-np.clip(np.asarray(x,dtype=float),-500,500)))
def sigmoid_derivative(s): return np.asarray(s)*(1-np.asarray(s))
def tanh(x): return np.tanh(np.asarray(x,dtype=float))
def relu(x): return np.maximum(0,np.asarray(x,dtype=float))
def relu_derivative(x): return (np.asarray(x)>0).astype(float)
def leaky_relu(x,alpha=0.01):
    x=np.asarray(x,dtype=float);return np.where(x>0,x,alpha*x)
def softmax(x):
    x=np.asarray(x,dtype=float);z=np.exp(x-np.max(x,axis=-1,keepdims=True));return z/z.sum(axis=-1,keepdims=True)
def mse_loss(y_pred,y_true): return float(np.mean((np.asarray(y_pred).reshape(-1)-np.asarray(y_true).reshape(-1))**2))
def binary_cross_entropy(y_pred,y_true):
    p=np.clip(np.asarray(y_pred,dtype=float).reshape(-1),1e-12,1-1e-12);y=np.asarray(y_true,dtype=float).reshape(-1)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
def initialize_parameters(n_input,n_hidden,n_output=1,seed=42):
    rng=np.random.RandomState(seed)
    return {'W1':rng.randn(n_input,n_hidden)*np.sqrt(2/n_input),'b1':np.zeros((1,n_hidden)),'W2':rng.randn(n_hidden,n_output)*np.sqrt(1/n_hidden),'b2':np.zeros((1,n_output))}
def forward_propagation(x,params):
    X=np.asarray(x,dtype=float)
    if X.ndim==1:X=X.reshape(1,-1)
    Z1=X@params['W1']+params['b1'];A1=relu(Z1);A2=sigmoid(A1@params['W2']+params['b2'])
    return A2,{'X':X,'Z1':Z1,'A1':A1,'A2':A2}
def backward_propagation(params,cache,y):
    X,Z1,A1,A2=(cache[k] for k in ('X','Z1','A1','A2'));n=len(X);dz2=A2-np.asarray(y).reshape(-1,1);dz1=(dz2@params['W2'].T)*relu_derivative(Z1)
    return {'W1':X.T@dz1/n,'b1':dz1.sum(axis=0,keepdims=True)/n,'W2':A1.T@dz2/n,'b2':dz2.sum(axis=0,keepdims=True)/n}
def train_mlp(x,y,n_hidden=8,epochs=100,lr=0.1,seed=42):
    X=np.asarray(x,dtype=float);y=np.asarray(y).reshape(-1);p=initialize_parameters(X.shape[1],n_hidden,seed=seed);losses=[]
    for _ in range(epochs):
        output,cache=forward_propagation(X,p);losses.append(binary_cross_entropy(output,y));grads=backward_propagation(p,cache,y)
        for key in p:p[key]-=lr*grads[key]
    return p,losses
def predict(x,params): return forward_propagation(x,params)[0].reshape(-1)
