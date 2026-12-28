import math
import numpy as np

def tensor_matmul(A,B): return np.matmul(np.asarray(A),np.asarray(B))
def tensor_add(A,B): return np.asarray(A)+np.asarray(B)
def tensor_transpose(A): return np.asarray(A).T
class Value:
    def __init__(self,data,_children=()):
        self.data=float(data);self.grad=0.;self._prev=set(_children);self._backward=lambda:None
    def __add__(self,other):
        other=other if isinstance(other,Value) else Value(other);out=Value(self.data+other.data,(self,other))
        def back(): self.grad.__class__;self.grad+=out.grad;other.grad+=out.grad
        out._backward=back;return out
    __radd__=__add__
    def __mul__(self,other):
        other=other if isinstance(other,Value) else Value(other);out=Value(self.data*other.data,(self,other))
        def back(): self.grad+=other.data*out.grad;other.grad+=self.data*out.grad
        out._backward=back;return out
    __rmul__=__mul__
    def __pow__(self,power):
        out=Value(self.data**power,(self,))
        def back(): self.grad+=power*self.data**(power-1)*out.grad
        out._backward=back;return out
    def relu(self):
        out=Value(max(0,self.data),(self,))
        def back(): self.grad+=(self.data>0)*out.grad
        out._backward=back;return out
    def tanh(self):
        t=math.tanh(self.data);out=Value(t,(self,))
        def back(): self.grad+=(1-t*t)*out.grad
        out._backward=back;return out
    def backward(self):
        topo=[];visited=set()
        def visit(node):
            if node not in visited:
                visited.add(node)
                for child in node._prev:visit(child)
                topo.append(node)
        visit(self);self.grad=1.
        for node in reversed(topo):node._backward()
