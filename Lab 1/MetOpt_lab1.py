"""Лабораторная работа №1. Двухфазный симплекс-метод: min/max."""
import argparse
import json

EPS = 1e-9


class InfeasibleProblem(ValueError):
    pass


class UnboundedProblem(ValueError):
    pass


def pivot(table, basis, r, s):
    # Пересчёт симплекс-таблицы
    p = table[r][s]
    table[r] = [v / p for v in table[r]]
    for i in range(len(table)):
        if i == r:
            continue
        k = table[i][s]
        table[i] = [table[i][j] - k * table[r][j] for j in range(len(table[i]))]
    basis[r] = s


def simplex(table, basis, allowed):
    # Внутренне решаем задачу на max
    for _ in range(10000):
        s = next((j for j in allowed if table[-1][j] < -EPS), None)
        if s is None:
            return
        candidates = [(table[i][-1] / table[i][s], i)
                      for i in range(len(basis)) if table[i][s] > EPS]
        if not candidates:
            raise UnboundedProblem("целевая функция не ограничена")
        _, r = min(candidates)
        pivot(table, basis, r, s)
    raise RuntimeError("Превышено число итераций")


def solve(c, A, signs, b, direction="min"):
    if direction not in ("min", "max"):
        raise ValueError("Направление должно быть min или max")
    m, n = len(b), len(c)
    if not m or not n or len(A) != m or len(signs) != m or any(len(row) != n for row in A):
        raise ValueError("Некорректные размеры матрицы ограничений")
    if any(sign not in ("<=", "=", ">=") for sign in signs):
        raise ValueError("Допустимые знаки: <=, =, >=")
    A = [list(map(float, row)) for row in A]
    b = list(map(float, b))
    signs = list(signs)
    for i in range(m):
        if b[i] < 0:
            b[i] = -b[i]
            A[i] = [-v for v in A[i]]
            signs[i] = {"<=": ">=", ">=": "<=", "=": "="}[signs[i]]

    extra = sum(sign != "=" for sign in signs)
    artificial = sum(sign != "<=" for sign in signs)
    total = n + extra + artificial
    M = [[0.0] * total for _ in range(m)]
    basis, artificial_cols = [], []
    col = n
    for i in range(m):
        M[i][:n] = A[i]
        if signs[i] == "<=":
            M[i][col] = 1.0
            basis.append(col)
            col += 1
        elif signs[i] == ">=":
            M[i][col] = -1.0
            col += 1
            M[i][col] = 1.0
            basis.append(col)
            artificial_cols.append(col)
            col += 1
        else:
            M[i][col] = 1.0
            basis.append(col)
            artificial_cols.append(col)
            col += 1

    table = [M[i] + [b[i]] for i in range(m)]
    table.append([0.0] * (total + 1))
    phase1 = [0.0] * total
    for j in artificial_cols:
        phase1[j] = -1.0
    table[-1] = [-v for v in phase1] + [0.0]
    for i in range(m):
        cb = phase1[basis[i]]
        for j in range(total + 1):
            table[-1][j] += cb * table[i][j]
    simplex(table, basis, range(total))
    if table[-1][-1] < -EPS:
        raise InfeasibleProblem("система ограничений несовместна")

    i = 0
    while i < len(basis):
        if basis[i] in artificial_cols:
            s = next((j for j in range(total)
                      if j not in artificial_cols and abs(table[i][j]) > EPS), None)
            if s is not None:
                pivot(table, basis, i, s)
                i += 1
            else:
                if abs(table[i][-1]) > EPS:
                    raise InfeasibleProblem("искусственная переменная осталась положительной")
                table.pop(i)
                basis.pop(i)
        else:
            i += 1

    keep = [j for j in range(total) if j not in artificial_cols]
    new_indices = {j: k for k, j in enumerate(keep)}
    table = [[row[j] for j in keep] + [row[-1]] for row in table]
    basis = [new_indices[j] for j in basis]
    cost = [0.0] * len(keep)
    for j in range(n):
        cost[j] = float(c[j]) if direction == "max" else -float(c[j])
    table[-1] = [-v for v in cost] + [0.0]
    for i in range(len(basis)):
        cb = cost[basis[i]]
        for j in range(len(table[-1])):
            table[-1][j] += cb * table[i][j]
    simplex(table, basis, range(len(keep)))

    x = [0.0] * n
    for i in range(len(basis)):
        if basis[i] < n:
            x[basis[i]] = max(0.0, table[i][-1])
    return x, sum(float(c[j]) * x[j] for j in range(n))


def interactive_task():
    n = int(input("Количество переменных: "))
    m = int(input("Количество ограничений: "))
    direction = input("Направление (min/max): ").strip().lower()
    c = [float(t) for t in input("Коэффициенты цели через пробел: ").split()]
    A, signs, b = [], [], []
    for i in range(m):
        row = input(f"Ограничение {i + 1}: коэффициенты, знак, RHS: ").split()
        if len(row) != n + 2:
            raise ValueError(f"Ожидалось {n + 2} полей")
        A.append([float(v) for v in row[:n]])
        signs.append(row[n])
        b.append(float(row[-1]))
    return c, A, signs, b, direction


def main():
    parser = argparse.ArgumentParser(description="Задача линейного программирования")
    parser.add_argument("--file", help="JSON с c, A, signs, b, direction")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--direction", choices=["min", "max"])
    args = parser.parse_args()
    try:
        if args.file and args.interactive:
            raise ValueError("Используйте --file либо --interactive")
        if args.file:
            with open(args.file, encoding="utf-8") as f:
                data = json.load(f)
            c, A, signs, b = (data[key] for key in ("c", "A", "signs", "b"))
            direction = data.get("direction", "min")
        elif args.interactive:
            c, A, signs, b, direction = interactive_task()
        else:
            # Вариант 4 по заданию: MAX (не MIN)
            c = [3, 1, 4, 2]
            A = [[2, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1]]
            signs = ["<=", "=", ">="]
            b = [8, 5, 4]
            direction = "max"
        if args.direction:
            direction = args.direction
        x, z = solve(c, A, signs, b, direction)
        print("Оптимальная точка:")
        for i, value in enumerate(x, 1):
            print(f"x{i} = {value:g}")
        print(f"{'Максимальное' if direction == 'max' else 'Минимальное'} значение: {z:g}")
        return 0
    except InfeasibleProblem:
        print("Решений нет: система ограничений несовместна.")
        return 1
    except UnboundedProblem:
        print("Конечного оптимума нет: целевая функция не ограничена.")
        return 1
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"Ошибка входных данных: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
