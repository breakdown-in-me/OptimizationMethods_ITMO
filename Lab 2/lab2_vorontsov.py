import math
import time
import numpy as np
import matplotlib.pyplot as plt


def make_function(expr):
    code = compile(expr.replace('^', '**'), '<function>', 'eval')
    env = {name: getattr(math, name) for name in
           ('sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'pi', 'e')}
    env['abs'] = abs
    if any(name not in env and name != 'x' for name in code.co_names):
        raise ValueError('Неизвестное имя в выражении')
    def f(x):
        y = float(eval(code, {'__builtins__': {}}, dict(env, x=float(x))))
        if not math.isfinite(y):
            raise ValueError('Функция должна быть конечной')
        return y
    return f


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


class LipschitzError(ValueError):
    def __init__(self, slope):
        self.slope = slope
        super().__init__('Увеличьте L: нарушено условие Липшица')


def minimize(f, a, b, eps, L, max_iter=10000):
    if not all(map(math.isfinite, (a, b, eps, L))) or not (a < b and eps > 0 and L > 0):
        raise ValueError('Проверьте a, b, eps и L')
    start = time.perf_counter()
    points = [(a, f(a)), (b, f(b))]
    iterations = 0
    while True:
        if any(not math.isfinite(y) for x, y in points):
            raise ValueError('Функция должна быть конечной')
        slope = max(abs(q[1]-p[1])/(q[0]-p[0])
                    for p, q in zip(points, points[1:]))
        if slope > L:
            raise LipschitzError(slope)
        vertices = [intersection(p, q, L) for p, q in zip(points, points[1:])]
        i = min(range(len(vertices)), key=lambda j: vertices[j][1])
        x, lower = vertices[i]
        best = min(points, key=lambda p: p[1])
        gap = best[1] - lower
        if gap <= eps:
            break
        if iterations >= max_iter or not points[i][0] < x < points[i+1][0]:
            break
        points.insert(i + 1, (x, f(x)))
        iterations += 1
    return best, points, vertices, iterations, time.perf_counter()-start, gap


def run(expr, a, b, eps, L=None, filename=None, max_iter=10000, auto_increase=True):
    f = make_function(expr)
    if not (math.isfinite(a) and math.isfinite(b) and a < b and math.isfinite(eps) and eps > 0):
        raise ValueError('Неверный отрезок или точность')
    if L is None:
        L = estimate_l(f, a, b)
        print('L оценена численно; гарантия точности условна.')
    start = time.perf_counter()
    for attempt in range(11):
        try:
            best, points, vertices, n, _, gap = minimize(f, a, b, eps, L, max_iter)
            break
        except LipschitzError as error:
            if not auto_increase or attempt == 10:
                raise
            new_L = 1.5 * max(L, error.slope)
            print(f'Нарушено условие Липшица: L = {L:.6g}. '
                  f'Увеличиваем L до {new_L:.6g} и повторяем поиск.')
            L = new_L
    elapsed = time.perf_counter() - start
    print('Точность достигнута' if gap <= eps else 'Точность не достигнута')
    print('Гарантия точности действует при корректной L.')
    print(f'x* = {best[0]:.8f}; f(x*) = {best[1]:.8f}')
    print(f'L = {L:.8g}; итераций = {n}; время = {elapsed:.6f} с; разрыв = {gap:.8f}')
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


def main():
    try:
        expr = input('f(x) = ')
        a = float(input('a = ')); b = float(input('b = '))
        eps = float(input('eps = '))
        value = input('L (Enter — автоматическая оценка) = ').strip()
        run(expr, a, b, eps, float(value) if value else None)
    except (ValueError, ArithmeticError, SyntaxError, TypeError) as error:
        print(f'Ошибка ввода или вычисления: {error}')


if __name__ == '__main__':
    main()
