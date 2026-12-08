"""Независимая аналитическая проверка для заданного варианта.
Не использует solver.py и не перебирает все дерево сценариев.
"""
from decimal import Decimal as D, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path
from data import INITIAL, PACKAGE, FEE, MINIMUM, PROB, RATE, NAMES


def dec(x):
    return D(str(x))


def floor(x):
    return int(x.to_integral_value(rounding=ROUND_FLOOR))


def ceil(x):
    return int(x.to_integral_value(rounding=ROUND_CEILING))


def check():
    # Данные варианта. Десятичная арифметика сохраняет точные суммы.
    p = [[dec(v) for v in row] for row in PROB]
    r = [[[dec(v) for v in row] for row in stage] for stage in RATE]
    x0 = [dec(v) for v in INITIAL]
    q, f, m = ([dec(v) for v in a] for a in (PACKAGE,FEE,MINIMUM))
    mu = [[sum(p[t][s]*r[t][s][j] for s in range(3)) for j in range(3)] for t in range(3)]
    k = [mu[1][j]*mu[2][j] for j in range(3)]
    w = [(1-f[0])*mu[0][0],k[1]*mu[0][1],k[2]*mu[0][2]]
    base = x0[3]+sum(w[j]*x0[j] for j in range(3))-(1-f[0]-k[0])*m[0]
    gains = [q[j]*(w[j]-1-f[j]) for j in range(3)]
    buy_cost = [q[j]*(1+f[j]) for j in range(3)]
    sell_cash = [q[j]*(1-f[j]) for j in range(3)]
    sale_loss = [q[j]*(w[j]-1+f[j]) for j in range(3)]
    ratio = max(gains[j]/buy_cost[j] for j in range(3))
    bound_sale = base+ratio*x0[3]-min(sale_loss[j]-ratio*sell_cash[j] for j in range(3))
    bound_cb2 = base+gains[1]+ratio*(x0[3]-buy_cost[1])
    # Сначала исключаем продажи и покупку ЦБ2 с помощью верхних оценок.
    # Для оставшихся случаев фиксируем число купленных пакетов депозита.
    groups=[]
    for d in range(floor(x0[3]/buy_cost[2])+1):
        a=floor((x0[3]-d*buy_cost[2])/buy_cost[0])
        groups.append((a,d,base+gains[0]*a+gains[2]*d))
    lines=[f'Средние коэффициенты: {mu}',f'Базовая оценка: {base}',
           f'Верхняя граница при наличии продажи: {bound_sale:.9f}',
           f'Верхняя граница при покупке ЦБ2 без продаж: {bound_cb2:.9f}',
           'u1 | u3 | Верхняя граница (u2=0, без продаж)']
    lines.extend(f'{a} | {d} | {v:.9f}' for a,d,v in groups)
    results=[]
    for a,d,ub in groups[:3]:
        cash=x0[3]-buy_cost[0]*a-buy_cost[2]*d
        values=[]
        lines.append(f'\nНачальное управление ({a},0,{d}), остаток {cash}')
        for s in range(3):
            assets=[(x0[j]+q[j]*u)*r[0][s][j] for j,u in enumerate((a,0,d))]
            sold=floor((assets[0]-m[0])/q[0])
            cash2=cash+sold*sell_cash[0]
            assets[0]-=sold*q[0]
            values3=[]
            for z in range(3):
                b=[assets[j]*r[1][z][j] for j in range(3)]
                needed=max(0,ceil((m[0]-b[0])/q[0]))
                assert b[1]>=m[1] and b[2]>=m[2] and cash2>=buy_cost[0]*needed
                values3.append(cash2+sum(mu[2][j]*b[j] for j in range(3))-
                               needed*q[0]*(1+f[0]-mu[2][0]))
            v=sum(p[1][z]*values3[z] for z in range(3))
            values.append(v)
            lines.append(f'{NAMES[s]}: продать {sold}; остаток ЦБ1 {assets[0]}; деньги {cash2}; V3 = '+
                         ', '.join(f'{v:.9f}' for v in values3)+f'; V2 = {v:.9f}')
        result=sum(p[0][s]*values[s] for s in range(3))
        results.append((result,(a,0,d)))
        lines.append(f'V1 = {result:.9f}')
    best,u=max(results)
    assert bound_sale<best and bound_cb2<best
    assert all(v<best for _,_,v in groups[3:])
    assert all(v-gains[0]<best for _,_,v in groups[:3])
    lines.append(f'\nАналитически: V1 = {best:.9f}; u1 = {u}; доход = {best-sum(x0):.9f}')
    return best,u,'\n'.join(lines)+'\n'

if __name__=='__main__':
    _,_,text=check()
    print(text)
    (Path(__file__).parent/'results'/'manual_check.txt').write_text(text,encoding='utf-8')
