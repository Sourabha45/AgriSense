import numpy as np

def softmax(x,axis=-1):
    a=np.asarray(x,dtype=float);e=np.exp(a-a.max(axis=axis,keepdims=True));return e/e.sum(axis=axis,keepdims=True)
def scaled_dot_product_attention(Q,K,V,mask=None):
    Q=np.asarray(Q);K=np.asarray(K);V=np.asarray(V);scores=Q@K.T/np.sqrt(Q.shape[-1])
    if mask is not None:scores=np.where(mask,scores,-1e9)
    weights=softmax(scores)
    if mask is not None:
        weights*=mask;weights=np.divide(weights,weights.sum(axis=-1,keepdims=True),out=np.zeros_like(weights),where=weights.sum(axis=-1,keepdims=True)!=0)
    return weights@V,weights
def positional_encoding(seq_len,d_model):
    pos=np.arange(seq_len)[:,None];dims=np.arange(d_model)[None,:];angles=pos/np.power(10000,2*(dims//2)/d_model);out=np.zeros((seq_len,d_model));out[:,0::2]=np.sin(angles[:,0::2]);out[:,1::2]=np.cos(angles[:,1::2]);return out
def causal_mask(seq_len):return np.tril(np.ones((seq_len,seq_len),dtype=int))
def layer_norm(x,gamma=None,beta=None,eps=1e-5):
    a=np.asarray(x,dtype=float);return (a-a.mean(axis=-1,keepdims=True))/np.sqrt(a.var(axis=-1,keepdims=True)+eps)*(1 if gamma is None else gamma)+(0 if beta is None else beta)
def feed_forward(x,W1,b1,W2,b2):return np.maximum(0,np.asarray(x)@W1+b1)@W2+b2
def residual_connection(x,sublayer_output):return np.asarray(x)+np.asarray(sublayer_output)
def multi_head_attention(x,Wq,Wk,Wv,num_heads):
    Q=np.asarray(x)@Wq;K=np.asarray(x)@Wk;V=np.asarray(x)@Wv;L,d=Q.shape
    if d%num_heads:raise ValueError('Projection dimension must be divisible by num_heads')
    def split(a):return a.reshape(L,num_heads,d//num_heads).transpose(1,0,2)
    return np.concatenate([scaled_dot_product_attention(q,k,v)[0] for q,k,v in zip(split(Q),split(K),split(V))],axis=-1)
