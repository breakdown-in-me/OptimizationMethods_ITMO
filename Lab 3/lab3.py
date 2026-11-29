import sympy as sp

EPS = 1e-8
x, y, lam = sp.symbols('x y lambda', real=True)
variables = [x, y]
f = x**2 + 2*y**2
h = x**2 + y**2 - 1
L = f + lam*h
equations = [sp.diff(L, v) for v in variables] + [h]

print('Целевая функция:', f)
print('Ограничение:', h, '= 0')
print('Функция Лагранжа:', L)
print('Уравнения стационарности:')
for eq in equations:
    print(' ', eq, '= 0')

solutions = sp.solve(equations, [x, y, lam], dict=True)
candidates = []
for solution in solutions:
    if not all(solution[v].is_real is True for v in [x, y, lam]):
        continue
    point = (solution[x], solution[y])
    residual = sp.simplify(h.subs(solution))
    value = sp.simplify(f.subs(solution))
    valid = abs(float(residual)) <= EPS
    print(f'\nТочка: {point}; lambda: {solution[lam]}')
    print(f'  f = {value}; невязка = {residual}')
    print('  Допустимость:', 'да' if valid else 'нет')
    if valid:
        candidates.append((point, value))

if candidates:
    minimum = min(value for point, value in candidates)
    maximum = max(value for point, value in candidates)
    for name, result in [('минимум', minimum), ('максимум', maximum)]:
        points = [point for point, value in candidates if value == result]
        print(f'Глобальный {name}: {result}; точки: {points}')
    print('Основание: компактность окружности, непрерывность f и регулярность h.')


