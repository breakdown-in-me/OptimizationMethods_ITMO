"""Reproduce the full outcome tree from the optimal policy saved by main.py."""

import csv
from decimal import Decimal
from pathlib import Path
from math import prod

from data import FEE, INITIAL, MINIMUM, NAMES, PACKAGE, PROB, RATE


def number(value, places=None):
    if places is not None:
        return f"{value:.{places}f}".replace(".", ",")
    return format(value.normalize(), "f").replace(".", ",")


def vector(values):
    return "(" + " / ".join(number(Decimal(v)) for v in values) + ")"


def read_policy(path):
    policy = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, delimiter=";"):
            if row["Оптимум"] == "1":
                # main.py selects the first marked action when several tie.
                policy.setdefault(
                    (int(row["Этап"]), row["История"]),
                    tuple(int(row[key]) for key in ("u1", "u2", "u3")),
                )
    return policy


def main():
    output = Path(__file__).parent / "results"
    policy = read_policy(output / "bellman_tables.csv")
    initial, package, minimum, fee = [
        tuple(Decimal(str(value)) for value in array)
        for array in (INITIAL, PACKAGE, MINIMUM, FEE)
    ]
    initial_capital = sum(initial)
    tree = []
    leaves = []
    used = set()

    def visit(assets, cash, history, probability, operations, commissions,
              indent="", edge=""):
        stage = len(history) + 1
        name = "-".join(history) or "начало"
        if stage > len(PROB):
            final = sum(assets) + cash
            profit = final - initial_capital
            leaves.append((name, probability, operations, commissions, final, profit))
            tree.append(f"{indent}{edge}{name}. Капитал {number(final)}")
            return

        key = (stage, name)
        action = policy[key]
        used.add(key)
        trade = tuple(q * u for q, u in zip(package, action))
        commission = sum(abs(change) * rate for change, rate in zip(trade, fee))
        traded_assets = tuple(value + change for value, change in zip(assets, trade))
        traded_cash = cash - sum(trade) - commission
        if traded_cash < 0 or any(v < m for v, m in zip(traded_assets, minimum)):
            raise ValueError(f"Недопустимое управление в узле {name}")

        tree.append(
            f"{indent}{edge}{name}. Этап {stage}. Активы {vector(assets)}, "
            f"деньги {number(cash)}. Сделки {vector(action)}, "
            f"комиссия {number(commission)}, деньги после сделок {number(traded_cash)}"
        )
        child_indent = indent
        if edge:
            child_indent += "│  " if edge.startswith("├") else "   "
        scenarios = zip(NAMES, PROB[stage - 1], RATE[stage - 1])
        for index, (label, prob, rates) in enumerate(scenarios):
            chance = Decimal(str(prob))
            next_assets = tuple(value * Decimal(str(rate))
                                for value, rate in zip(traded_assets, rates))
            last = index == len(NAMES) - 1
            visit(
                next_assets, traded_cash, history + (label,), probability * chance,
                operations + (action,), commissions + (commission,),
                child_indent,
                ("└─ " if last else "├─ ") + f"{label} (p = {number(chance)}) → ",
            )

    visit(initial[:3], initial[3], (), Decimal(1), (), ())
    total_probability = sum(row[1] for row in leaves)
    expected_leaves = prod(len(stage) for stage in PROB)
    if len(leaves) != expected_leaves or total_probability != 1 or used != policy.keys():
        raise ValueError("Дерево не покрывает все исходы или узлы стратегии")
    expected_capital = sum(prob * final for _, prob, _, _, final, _ in leaves)
    expected_profit = expected_capital - initial_capital
    loss_probability = sum(prob for _, prob, _, _, _, profit in leaves if profit < 0)
    worst = min(leaves, key=lambda row: row[-1])
    best = max(leaves, key=lambda row: row[-1])

    lines = [
        "# Бонусное задание к лабораторной работе № 4",
        "",
        "Воронцов Данил Сергеевич, группа К3340, поток 1.2",
        "",
        "## Полное дерево рыночных исходов",
        "",
        f"Начальный капитал — {number(initial_capital)} д.е. "
        f"В дереве {len(used)} узлов принятия решений и {len(leaves)} конечных исходов. "
        "Состояние и свободные деньги в узлах показаны до сделки. Векторы активов "
        "и сделок идут в порядке ЦБ1, ЦБ2, депозит. Сделки указаны в пакетах. "
        "Положительное число означает покупку, отрицательное — продажу. "
        "Б — благоприятный, Н — нейтральный, Нег — негативный сценарий. "
        "На ребре указана вероятность сценария текущего этапа.",
        "",
        "```text",
        *tree,
        "```",
        "",
        "## Конечные исходы",
        "",
        "В столбцах со сделками и комиссиями значения идут по этапам 1, 2 и 3. "
        "Капитал, доход и комиссии указаны в д.е. Доход уже учитывает комиссии, "
        "списанные со свободных средств при сделках.",
        "",
        "| Сценарий | Вероятность | Сделки по этапам | Комиссии по этапам | Комиссия всего | Капитал | Чистый доход | Доходность, % |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, prob, operations, commissions, final, profit in leaves:
        actions = " → ".join(map(vector, operations))
        fees = " → ".join(map(number, commissions))
        lines.append(
            f"| {name} | {number(prob, 6)} | {actions} | {fees} | {number(sum(commissions))} | "
            f"{number(final)} | {number(profit)} | {number(100 * profit / initial_capital, 6)} |"
        )
    lines.extend([
        "",
        "## Итоговые показатели стратегии",
        "",
        "| Показатель | Значение |",
        "| --- | ---: |",
        f"| Сумма вероятностей конечных исходов | {number(total_probability)} |",
        f"| Ожидаемый конечный капитал, д.е. | {number(expected_capital)} |",
        f"| Ожидаемый чистый доход, д.е. | {number(expected_profit)} |",
        f"| Ожидаемая доходность | {number(100 * expected_profit / initial_capital, 6)}% |",
        f"| Вероятность убытка | {number(100 * loss_probability, 2)}% |",
        f"| Минимальный чистый доход, д.е. ({worst[0]}) | {number(worst[-1])} |",
        f"| Максимальный чистый доход, д.е. ({best[0]}) | {number(best[-1])} |",
        "",
        "## Принцип построения",
        "",
        "В каждом узле берётся управление из таблиц Беллмана. Стоимость купленных "
        "пакетов уменьшает свободные деньги, выручка от проданных увеличивает их. "
        "Комиссия равна сумме произведений стоимости проведённых сделок на ставки "
        "по активам и списывается сразу. Затем стоимости активов умножаются на "
        "коэффициенты выбранного сценария. Свободные деньги на рыночном переходе "
        "сохраняются. Вероятность траектории равна произведению вероятностей её рёбер.",
        "",
        "В листе капитал равен сумме стоимостей активов и свободных денег. "
        "Чистый доход равен разности конечного и начального капитала, "
        "а доходность — отношению этого дохода к начальному капиталу. "
        "Ожидаемые показатели взвешены по вероятностям листьев. "
        "Вероятность убытка складывается из вероятностей листьев с отрицательным доходом.",
    ])
    (output / "bonus_tree.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
