from pathlib import Path
import csv
from time import perf_counter
from data import INITIAL, PACKAGE, MINIMUM, FEE, PROB, RATE, NAMES
from solver import PortfolioSolver, EPS

def history_name(history):
    return '-'.join(NAMES[s] for s in history) or 'начало'

def main():
    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    solver = PortfolioSolver(INITIAL, PACKAGE, MINIMUM, FEE, PROB, RATE)
    start = perf_counter()
    root, _ = solver.solve()
    elapsed = perf_counter()-start
    nodes, leaves, tables = {}, [], []
    def forward(t, x, history=(), probability=1.):
        if t == len(PROB):
            leaves.append((history, probability, float(x.sum())))
            return
        value,u = solver.solve(t,x)
        solver.check(x,u)
        rows = list(solver.table(t,x))
        assert abs(max(v for _,v in rows)-value) < EPS
        ties = [a for a,v in rows if abs(v-value)<EPS]
        u = ties[0]
        nodes[history] = (x,value,u,len(rows),len(ties))
        for a,v in rows:
            tables.append([t+1,history_name(history),*x,*a,v,int(abs(v-value)<EPS)])
        for s,p in enumerate(PROB[t]):
            forward(t+1,solver.next_state(t,x,u,s),history+(s,),probability*p)
    forward(0,INITIAL)
    expectation = sum(p*w for _,p,w in leaves)
    assert abs(expectation-root)<EPS
    assert abs(sum(p for _,p,_ in leaves)-1)<EPS
    lines = [f'Начальный капитал: {INITIAL.sum():.2f}',
             f'Оптимальный ожидаемый капитал: {root:.6f}',
             f'Максимальный ожидаемый доход: {root-INITIAL.sum():.6f}',
             f'Минимальный / максимальный капитал: {min(w for _,_,w in leaves):.6f} / {max(w for _,_,w in leaves):.6f}',
             f'Время первого решения (включая JIT): {elapsed:.3f} с', '',
             'Этап | История | Состояние | Управление | V | Допустимо | Оптимальных']
    for h,(x,v,u,n,k) in sorted(nodes.items(),key=lambda z:(len(z[0]),z[0])):
        lines.append(f'{len(h)+1} | {history_name(h)} | {tuple(round(float(a),6) for a in x)} | {u} | {v:.6f} | {n} | {k}')
    lines.extend(['','Сценарий | Вероятность | Итоговый капитал'])
    lines.extend(f'{history_name(h)} | {p:.6f} | {w:.6f}' for h,p,w in leaves)
    lines.append(f'\nПроверка прямого прохода: {expectation:.6f}')
    result='\n'.join(lines)+'\n'
    (out/'decision_tree.txt').write_text(result,encoding='utf-8')
    print(result)
    with (out/'bellman_tables.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow(['Этап','История','ЦБ1','ЦБ2','Депозит','Деньги','u1','u2','u3','Q','Оптимум'])
        writer.writerows(tables)
if __name__ == '__main__':
    main()
