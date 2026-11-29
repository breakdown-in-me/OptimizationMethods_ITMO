import argparse
import json
import math

EPS = 1e-9

class InfeasibleProblem(ValueError):
    pass

class UnboundedProblem(ValueError):
    pass

def pivot(table, basis, r, s):
    #пересчёт симплекс-таблиц
    p = table[r][s]
    table[r] = [v / p for v in table[r]]
    for i in range(len(table)):
        if i == r:
            continue
        k = table[i][s]
        table[i] = [table[i][j] - k * table[r][j] for j in range(len(table[i]))]
    basis[r] = s


def simplex(table, basis, allowed):
    #внутренне решаем задачу на max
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
    raise RuntimeError("Превышено число итераций симплекс-метода")


def solve(c, A, signs, b, direction="min"):
    direction = direction.lower()
    if direction not in ("min", "max"):
        raise ValueError("Направление должно быть 'min' или 'max'")
    n, m = len(c), len(b)
    if n == 0 or m == 0 or len(A) != m or len(signs) != m:
        raise ValueError("Размеры целевой функции и ограничений некорректны")
    if any(len(row) != n for row in A):
        raise ValueError("В каждой строке A должно быть столько коэффициентов, сколько переменных")
    if any(s not in ("<=", "=", ">=") for s in signs):
        raise ValueError("Знаки ограничений должны быть <=, = или >=")
    if not all(math.isfinite(float(v)) for row in [c, b] + A for v in row):
        raise ValueError("Все коэффициенты должны быть конечными числами")

    A = [[float(v) for v in row] for row in A]
    signs = list(signs)
    b = [float(v) for v in b]
    for i in range(m):
        if b[i] < 0:
            b[i] = -b[i]
            A[i] = [-v for v in A[i]]
            if signs[i] == "<=":
                signs[i] = ">="
            elif signs[i] == ">=":
                signs[i] = "<="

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
                    raise InfeasibleProblem("невозможно удалить искусственную переменную")
                table.pop(i)
                basis.pop(i)
        else:
            i += 1

    keep = [j for j in range(total) if j not in artificial_cols]
    old_to_new = {old: new for new, old in enumerate(keep)}
    table = [[row[j] for j in keep] + [row[-1]] for row in table]
    basis = [old_to_new[j] for j in basis]

    #для min максимизируем -c*x, для max максимизируем c*x.
    cost = [0.0] * len(keep)
    for j in range(n):
        cost[j] = float(c[j]) * (1 if direction == "max" else -1)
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
    value = sum(float(c[j]) * x[j] for j in range(n))
    return x, value


def input_task():
    n = int(input("Количество переменных: "))
    m = int(input("Количество ограничений: "))
    direction = input("Направление (min/max): ").strip().lower()
    c = [float(v) for v in input(f"{n} коэффициентов целевой функции через пробел: ").split()]
    A, signs, b = [], [], []
    for i in range(m):
        parts = input(f"Ограничение {i+1} (коэффициенты, знак <=/=/>=, RHS): ").split()
        if len(parts) != n + 2:
            raise ValueError(f"Ограничение {i+1}: ожидалось {n + 2} полей")
        A.append([float(v) for v in parts[:n]])
        signs.append(parts[n])
        b.append(float(parts[-1]))
    return c, A, signs, b, direction


def main():
    parser = argparse.ArgumentParser(description="Двухфазный симплекс-метод")
    parser.add_argument("--file", help="JSON-файл с полями c, A, signs, b, direction")
    parser.add_argument("--interactive", action="store_true", help="Ввести коэффициенты с клавиатуры")
    parser.add_argument("--direction", choices=["min", "max"], help="Переопределить направление")
    args = parser.parse_args()
    try:
        if args.file and args.interactive:
            raise ValueError("Укажите --file или --interactive, но не оба параметра")
        if args.file:
            with open(args.file, encoding="utf-8") as f:
                task = json.load(f)
            c, A, signs, b = (task[key] for key in ("c", "A", "signs", "b"))
            direction = task.get("direction", "min")
        elif args.interactive:
            c, A, signs, b, direction = input_task()
        else:
            c = [3, 1, 4, 2]
            A = [[2, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1]]
            signs = ["<=", "=", ">="]
            b = [8, 5, 4]
            direction = "min"
        if args.direction:
            direction = args.direction
        x, z = solve(c, A, signs, b, direction)
        print("Оптимальная точка:")
        for i, value in enumerate(x, 1):
            print(f"x{i} = {value:g}")
        print(f"{'Максимальное' if direction == 'max' else 'Минимальное'} значение целевой функции: {z:g}")
        return 0
    except InfeasibleProblem:
        print("Решений нет: система ограничений несовместна.")
        return 1
    except UnboundedProblem:
        print("Конечного оптимума нет: целевая функция не ограничена в выбранном направлении.")
        return 1
    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as e:
        print(f"Ошибка входных данных: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
