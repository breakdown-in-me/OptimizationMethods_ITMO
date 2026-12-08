import unittest
from itertools import product
import numpy as np
from solver import PortfolioSolver, EPS
from data import INITIAL, PACKAGE, MINIMUM, FEE, PROB, RATE


def brute(t, x, q, m, f, prob, rate):
    """Независимый полный перебор: только для маленьких тестовых задач."""
    if t == len(prob):
        return sum(x)
    limit = int(sum(x)/min(q))+1
    best = -float('inf')
    for u in product(range(-limit,limit+1),repeat=3):
        a = [x[j]+q[j]*u[j] for j in range(3)]
        cash = x[3]-sum(q[j]*u[j]+q[j]*f[j]*abs(u[j]) for j in range(3))
        if cash < -EPS or any(a[j]<m[j]-EPS for j in range(3)):
            continue
        v = sum(p*brute(t+1,[a[j]*rate[t,s,j] for j in range(3)]+[cash],q,m,f,prob,rate)
                for s,p in enumerate(prob[t]) if p>0)
        best = max(best,v)
    return best


def make(x,rate,minimum=(0,0,0),fee=(0,0,0),prob=None):
    rate=np.array(rate,dtype=float)
    if prob is None:
        prob=np.full(rate.shape[:2],1/rate.shape[1])
    return PortfolioSolver(x,[1,1,1],minimum,fee,prob,rate)


class TestSolver(unittest.TestCase):
    def test_zero_capital(self):
        s=make([0,0,0,0],[[[1.2,1.1,1]]])
        self.assertEqual(s.solve(),(0.,(0,0,0)))

    def test_one_stage_all_to_best(self):
        s=make([0,0,0,2],[[[1.5,1.2,1]]])
        self.assertEqual(s.solve(),(3.,(2,0,0)))

    def test_no_income_and_ties(self):
        s=make([0,0,0,1],[[[1,1,1]]])
        v,_=s.solve()
        ties=[u for u,q in s.table(0,s.initial) if abs(q-v)<EPS]
        self.assertEqual(v,1.)
        self.assertEqual(set(ties),{(0,0,0),(1,0,0),(0,1,0),(0,0,1)})

    def test_sale_funds_purchase(self):
        s=make([2,0,0,0],[[[.8,1.5,1]]])
        self.assertEqual(s.solve(),(3.,(-2,2,0)))
        s.check(s.initial,(-2,2,0))

    def test_required_purchase(self):
        s=make([0,2,0,0],[[[1,1,1]]],minimum=(1,0,0),fee=(.1,.1,.1))
        # Для покупки нужен 1.1, продажа одного пакета даёт 0.9.
        v,u=s.solve()
        self.assertAlmostEqual(v,1.7)
        self.assertEqual(u,(1,-2,0))

    def test_impossible(self):
        s=make([0,0,0,0],[[[1,1,1]]],minimum=(1,0,0))
        self.assertEqual(s.solve()[0],-float('inf'))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            make([0,0,0,-1],[[[1,1,1]]])
        with self.assertRaises(ValueError):
            make([0,0,0,1],[[[1,1]]])

    def test_independent_brute(self):
        s=make([1,0,0,1],[[[1.2,1,1],[.8,1.1,1]],[[1.4,1.1,1],[.7,1.2,1]]],fee=(.1,.05,.05))
        value,_=s.solve()
        expected=brute(0,s.initial,s.package,s.minimum,s.fee,s.prob,s.rate)
        self.assertAlmostEqual(value,expected,places=8)
        print(f'Независимый перебор: {expected:.8f}; Беллман: {value:.8f}')

    def test_main_problem(self):
        s=PortfolioSolver(INITIAL,PACKAGE,MINIMUM,FEE,PROB,RATE)
        v,u=s.solve()
        self.assertAlmostEqual(v,2033.9888838,places=7)
        self.assertEqual(u,(23,0,0))

if __name__=='__main__':
    unittest.main()
