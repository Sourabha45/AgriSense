import numpy as np

def create_sequences(series,window):
    a=np.asarray(series)
    if window>=len(a):return np.empty((0,max(window,0))),np.array([])
    return np.asarray([a[i:i+window] for i in range(len(a)-window)]),a[window:]
def min_max_scale(series):
    a=np.asarray(series,dtype=float);lo=float(a.min());hi=float(a.max());return ((a-lo)/(hi-lo) if hi!=lo else np.zeros_like(a)),lo,hi
def conv1d_forward(signal,kernel):
    x=np.asarray(signal);k=np.asarray(kernel);return np.array([np.dot(x[i:i+len(k)],k) for i in range(max(0,len(x)-len(k)+1))])
def max_pooling1d(x,size):
    a=np.asarray(x);return np.array([a[i:i+size].max() for i in range(0,len(a),size)])
def early_stopping_check(val_losses,patience):
    a=np.asarray(val_losses);return bool(len(a)>patience and len(a)-1-np.argmin(a)>=patience)
def init_lstm_params(n_input,n_hidden,seed=42):
    rng=np.random.RandomState(seed);d=n_input+n_hidden;scale=1/np.sqrt(d);p={}
    for name in ('f','i','o','c'):p['W'+name]=rng.randn(d,n_hidden)*scale;p['b'+name]=np.zeros(n_hidden)
    return p
def lstm_cell_forward(x_t,h_prev,c_prev,params):
    x=np.concatenate([np.asarray(h_prev),np.asarray(x_t)]);sig=lambda z:1/(1+np.exp(-z))
    f=sig(x@params['Wf']+params['bf']);i=sig(x@params['Wi']+params['bi']);o=sig(x@params['Wo']+params['bo']);candidate=np.tanh(x@params['Wc']+params['bc']);c=f*np.asarray(c_prev)+i*candidate;h=o*np.tanh(c)
    return h,c,{'f':f,'i':i,'o':o,'c_tilde':candidate,'c_prev':np.asarray(c_prev)}
def rnn_forward(X_seq,params,n_hidden):
    X=np.asarray(X_seq);h=np.zeros(n_hidden);c=np.zeros(n_hidden);states=[]
    for x in X:h,c,_=lstm_cell_forward(x,h,c,params);states.append(h.copy())
    return np.asarray(states).reshape(-1,n_hidden)
