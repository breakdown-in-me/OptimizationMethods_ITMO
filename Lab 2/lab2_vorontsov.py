import math
import time
import numpy as np
import matplotlib.pyplot as plt


def make_function(expr):
    #ввод математического выражения
    code = compile(expr, '<function>', 'eval')
    env = {name: getattr(math, name) for name in
           ('sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'pi', 'e')}
    env['abs'] = abs
    if any(name not in env and name != 'x' for name in code.co_names):
        raise ValueError('Неизвестное имя в выражении')
    return lambda x: float(eval(code, {'__builtins__': {}}, dict(env, x=x)))


def estimate_l(f, a, b):
    xs = np.linspace(a, b, 2001)
    ys = np.array([f(x) for x in xs])
    return max(1e-8, 1.5 * np.max(np.abs(np.diff(ys) / np.diff(xs))))


def intersection(left, right, L):
    x1, y1 = left
    x2, y2 = right
    x = (x1 + x2) / 2 + (y1 - y2) / (2 * L)
    y = (y1 + y2 - L * (x2 - x1)) / 2
    return x, y


def minimize(f, a, b, eps, L):
    if not all(map(math.isfinite, (a, b, eps, L))) or not (a < b and eps > 0 and L > 0):
        raise ValueError('Проверьте a, b, eps и L')
    start = time.perf_counter()
    points = [(a, f(a)), (b, f(b))]
    iterations = 0
    while True:
        if any(not math.isfinite(y) for x, y in points):
            raise ValueError('Функция должна быть конечной')
        if any(abs(q[1]-p[1]) > L*(q[0]-p[0]) + 1e-12
               for p, q in zip(points, points[1:])):
            raise ValueError('Увеличьте L')
        vertices = [intersection(p, q, L) for p, q in zip(points, points[1:])]
        i = min(range(len(vertices)), key=lambda j: vertices[j][1])
        x, lower = vertices[i]
        best = min(points, key=lambda p: p[1])
        gap = best[1] - lower
        if gap <= eps:
            break
        if iterations >= 10000 or not points[i][0] < x < points[i+1][0]:
            raise RuntimeError('Точность не достигнута')
        points.insert(i + 1, (x, f(x)))
        iterations += 1
    return best, points, vertices, iterations, time.perf_counter()-start, gap


def run(expr, a, b, eps, L=None, filename=None):
    f = make_function(expr)
    if not (math.isfinite(a) and math.isfinite(b) and a < b and math.isfinite(eps) and eps > 0):
        raise ValueError('Неверный отрезок или точность')
    if L is None:
        L = estimate_l(f, a, b)
        print('L оценена численно; гарантия точности условна.')
    best, points, vertices, n, elapsed, gap = minimize(f, a, b, eps, L)
    print(f'x* = {best[0]:.8f}; f(x*) = {best[1]:.8f}')
    print(f'L = {L:.6f}; итераций = {n}; время = {elapsed:.6f} с; разрыв = {gap:.8f}')
    line = [points[0]]
    for v, p in zip(vertices, points[1:]):
        line.extend([v, p])
    xs = np.linspace(a, b, 1000)
    plt.figure(figsize=(8, 4.5))
    plt.plot(xs, [f(x) for x in xs], label='Исходная функция')
    plt.plot(*zip(*line), '--', label='Итоговая ломаная')
    plt.scatter(*zip(*points), s=9, label='Вычисленные точки')
    plt.scatter(*best, marker='*', s=130, zorder=5, label='Найденный минимум')
    plt.xlabel('x'); plt.ylabel('f(x)'); plt.grid(alpha=.3); plt.legend()
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=160)
    plt.show()
    return best, n, elapsed, gap, L


if __name__ == '__main__':
    expr = input('f(x) = ')
    a = float(input('a = ')); b = float(input('b = '))
    eps = float(input('eps = '))
    value = input('L (Enter — автоматическая оценка) = ').strip()
    run(expr, a, b, eps, float(value) if value else None)
