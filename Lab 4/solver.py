import math
import numpy as np
from numba import njit

EPS = 1e-8

@njit
def cash_change(u, q, fee):
    return -q * (u + fee * abs(u))

@njit
def transition(x, u, rate, q, fee):
    y = x.copy()
    for j in range(3):
        y[j] = (x[j] + q[j]*u[j])*rate[j]
        y[3] += cash_change(u[j], q[j], fee[j])
    return y

@njit
def actions(x, q, minimum, fee):
    #ижние границы задаёт минимальный объём, верхние - весь капитал
    lo = np.empty(3, np.int64)
    hi = np.empty(3, np.int64)
    for j in range(3):
        lo[j] = math.ceil((minimum[j]-x[j]-EPS)/q[j])
        hi[j] = math.floor((x.sum()-x[j]+EPS)/q[j])
    for b in range(lo[1], hi[1]+1):
        cb = x[3]+cash_change(b,q[1],fee[1])
        for c in range(lo[2], hi[2]+1):
            cc = cb+cash_change(c,q[2],fee[2])
            # Из остатка денег выводится точная верхняя граница для ЦБ1.
            if cc >= 0:
                upper = math.floor((cc+EPS)/(q[0]*(1+fee[0])))
            else:
                upper = math.floor((cc+EPS)/(q[0]*(1-fee[0])))
            for a in range(lo[0], min(hi[0],upper)+1):
                yield (a,b,c)

@njit
def last_value(x, prob, rate, q, minimum, fee):
    avg = np.zeros(3)
    for s in range(len(prob)):
        avg += prob[s]*rate[s]
    # Если покупка и продажа снижают ожидаемый капитал, то при
    # достаточных деньгах оптимальны только обязательные покупки.
    u = np.zeros(3, np.int64)
    cash = x[3]
    base = cash
    safe = True
    for j in range(3):
        base += x[j] * avg[j]
        if avg[j] > 1+fee[j]+EPS or avg[j] < 1-fee[j]-EPS:
            safe = False
        u[j] = max(0, math.ceil((minimum[j]-x[j]-EPS)/q[j]))
        cash += cash_change(u[j],q[j],fee[j])
        base += q[j]*(avg[j]*u[j]-u[j]-fee[j]*abs(u[j]))
    if safe and cash >= -EPS:
        return base, (u[0],u[1],u[2])
    best = -np.inf
    choice = (0,0,0)
    for a in actions(x,q,minimum,fee):
        v = x[3]
        for j in range(3):
            v += (x[j]+q[j]*a[j])*avg[j]+cash_change(a[j],q[j],fee[j])
        if v > best+EPS:
            best,choice = v,a
    return best,choice

@njit
def bellman(t,x,prob,rate,q,minimum,fee):
    if t == len(prob)-1:
        return last_value(x,prob[t],rate[t],q,minimum,fee)
    best = -np.inf
    choice = (0,0,0)
    for u in actions(x,q,minimum,fee):
        v = action_value(t,x,u,prob,rate,q,minimum,fee)
        if v > best+EPS:
            best,choice = v,u
    return best,choice

@njit
def action_value(t,x,u,prob,rate,q,minimum,fee):
    value = 0.
    for s in range(prob.shape[1]):
        if prob[t,s] == 0:
            continue
        y = transition(x,u,rate[t,s],q,fee)
        if t+1 == len(prob):
            v = y.sum()
        else:
            v,_ = bellman(t+1,y,prob,rate,q,minimum,fee)
        value += prob[t,s]*v
    return value

class PortfolioSolver:
    def __init__(self, initial, package, minimum, fee, prob, rate):
        self.initial = np.asarray(initial,dtype=float)
        self.package = np.asarray(package,dtype=float)
        self.minimum = np.asarray(minimum,dtype=float)
        self.fee = np.asarray(fee,dtype=float)
        self.prob = np.asarray(prob,dtype=float)
        self.rate = np.asarray(rate,dtype=float)
        if (self.initial.shape != (4,) or any(a.shape != (3,) for a in (self.package,self.minimum,self.fee))
            or self.prob.ndim != 2 or not self.prob.size or self.rate.shape != (*self.prob.shape,3)
            or not all(np.isfinite(a).all() for a in (self.initial,self.package,self.minimum,self.fee,self.prob,self.rate))
            or np.any(self.initial<0) or np.any(self.package<=0) or np.any(self.minimum<0)
            or np.any(self.fee<0) or np.any(self.fee>=1) or np.any(self.prob<0)
            or not np.allclose(self.prob.sum(axis=1),1) or np.any(self.rate<=0)):
            raise ValueError('Некорректные исходные данные')
        self.args = (self.prob,self.rate,self.package,self.minimum,self.fee)

    def solve(self,t=0,x=None):
        return bellman(t,self.initial if x is None else x,*self.args)

    def table(self,t,x):
        for u in actions(x,self.package,self.minimum,self.fee):
            yield u, action_value(t,x,u,*self.args)

    def next_state(self,t,x,u,s):
        return transition(x,u,self.rate[t,s],self.package,self.fee)

    def check(self,x,u):
        assert all(isinstance(a,(int,np.integer)) for a in u)
        assert np.all(x[:3]+self.package*np.array(u)>=self.minimum-EPS)
        assert x[3]+sum(cash_change(a,q,f) for a,q,f in zip(u,self.package,self.fee))>=-EPS
