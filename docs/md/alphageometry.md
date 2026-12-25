---
title: AlphaGeometry 2
description: Нейро-символьная система AlphaGeometry 2 строит проверяемые доказательства геометрических теорем уровня IMO, комбинируя языковую модель Gemini с движком дедукции DDAR2.
date: 2026-12-25
tags:
  - "Машинное обучение"
  - "Фундаментальные структуры и базовые алгоритмы"
---

# AlphaGeometry 2

AlphaGeometry 2 (AG2) — нейро-символьная система, которая ищет формальные доказательства геометрических теорем уровня Международной математической олимпиады (IMO). Языковая модель на архитектуре Gemini предлагает вспомогательные построения, а символьный движок DDAR2 проверяет вывод и либо закрывает доказательство, либо возвращает управление поиску. В отличие от перебора всех возможных построений, система ранжирует кандидатов по обученной вероятности полезности. На геометрических задачах IMO за 2000–2024 годы AG2 решила 42 из 50 задач (84%) и превзошла средний результат золотого медалиста — 40,9 из 50.

## Подробное описание

**Постановка задачи:**

- **Вход:** формализованное описание геометрической конфигурации на доменном языке AlphaGeometry (точки, прямые, окружности, предикаты равенства длин, углов, коллинеарности, принадлежности окружности) и целевое утверждение. В исследовательском прототипе текст на естественном языке предварительно переводится в этот формат.
- **Выход:** последовательность шагов формального доказательства, включая вспомогательные построения (auxiliary constructions), которые не следуют напрямую из условия.
- **Цель:** построить вывод целевого утверждения из гипотез с помощью набора геометрических правил вывода.
- **Предположения:** задача формализуема в доменном языке системы. Язык AG2 не поддерживает переменное число точек, нелинейные уравнения и неравенства; задачи с этими конструкциями не попадают в пространство поиска.

**Ключевая идея.** Символьный движок DDAR2 (Deductive Database Arithmetic Reasoning) выводит факты, которые однозначно следуют из условия и уже добавленных построений. Если цели нет в замыкании, языковая модель предлагает новое вспомогательное построение: точку, прямую или окружность с заданными свойствами. Затем движок снова выполняет вывод уже на расширенном множестве фактов. Языковая модель не проверяет корректность доказательства и не может подменить символьный вывод: она только сокращает перебор вариантов.

**Корректность.** Каждый шаг, добавленный в доказательство, либо является гипотезой, либо получен применением правил вывода DDAR2. Вспомогательное построение расширяет множество объектов и условий, но цель должна быть выведена из исходных условий и определений этих объектов. Поэтому найденное доказательство проверяемо без доверия к нейросети. Обратное неверно: если поиск не нашёл доказательство, это не означает, что теорема ложна — мог исчерпаться бюджет поиска или конструкция не выразима в доменном языке.

**Исторический контекст.** Первая версия AlphaGeometry, опубликованная в *Nature* в 2024 году, решила 25 из 30 задач набора IMO-AG-30 (2000–2022) и достигла уровня, близкого к среднему золотому медалисту на этом наборе. AG2 расширила язык задач, ускорила символьный движок и заменила одиночное дерево поиска ансамблем с обменом знаниями. Покрытие геометрических задач IMO 2000–2024 формализуемыми условиями выросло с 66% до 88%, а доля решённых задач — с 54% до 84%.

## Принцип работы

### Математическая формулировка

Пусть $P$ — множество фактов, заданных условием задачи, $G$ — целевой факт, а $\operatorname{DDAR2}(F)$ — замыкание множества фактов $F$ по правилам вывода символьного движка. Доказательство ищется как последовательность вспомогательных построений $c_1, \dots, c_k$, для которой выполняется:

$$
G \in \operatorname{DDAR2}\bigl(P \cup \{c_1, \dots, c_k\}\bigr)
$$

Где:

- $P$ — исходные факты задачи: равенства длин и углов, коллинеарности, принадлежности окружностям и другие предикаты;
- $G$ — доказываемое утверждение;
- $c_i$ — определение $i$-го вспомогательного объекта, например «точка $D$ — середина отрезка $BC$»;
- $\operatorname{DDAR2}(F)$ — множество всех фактов, выводимых из $F$ правилами движка.

Языковая модель оценивает вероятность полезности построения $c$ в текущем состоянии поиска $H$:

$$
p_\theta(c \mid H) = p_\theta(c \mid P, G, F, \mathcal{T})
$$

Где:

- $\theta$ — параметры языковой модели;
- $H$ — состояние узла дерева поиска: текущие факты $F$ и применённые построения $\mathcal{T}$;
- $p_\theta(c \mid H)$ — вероятность того, что построение $c$ приблизит вывод цели.

Поиск в дереве устроен так: в узле движок выполняет замыкание DDAR2, проверяет наличие $G$ и, если цели нет, запрашивает у модели кандидатов $c$ для ветвления. Механизм SKEST (Shared Knowledge Ensemble of Search Trees) запускает несколько деревьев с разными языковыми моделями и конфигурациями и передаёт между ними уже выведенные факты. Это позволяет разным стратегиям построений использовать общий накопленный результат и не повторять проверку одних и тех же выводов.

### Блок-схема

```mermaid
flowchart TD
    A["Формализованная задача: P, G"] --> B["Символьное замыкание DDAR2"]
    B --> C{"Цель G выведена?"}
    C -->|Да| D["Проверенное доказательство"]
    C -->|Нет| E["Языковая модель Gemini предлагает построение c"]
    E --> F["Расширенное состояние: P ∪ c"]
    F --> B
    E -.-> G["SKEST: обмен фактами между деревьями"]
    G --> B
```

### Сложность и ограничения

Символьное замыкание DDAR2 реализовано на C++ с вызовом из Python через pybind11; ключевая часть — гауссово исключение. На подборе из 25 задач, которые не решает базовый DDAR, среднее время DDAR1 составило около 1179,6 с, а DDAR2 — около 3,45 с, то есть ускорение более чем в 300 раз. Стоимость полного поиска определяется не только замыканием: число возможных вспомогательных построений не ограничено, поэтому ветвление дерева в худшем случае растёт экспоненциально с глубиной. Языковая модель сокращает эффективную ширину перебора, но не даёт гарантии нахождения доказательства за фиксированное время.

### Пример выполнения

Миниатюрная задача: в треугольнике $ABC$ известно $AB = AC$, требуется доказать $\angle ABC = \angle ACB$. В примере ниже символьный движок умеет применять равенства отрезков и углов, свойства середины и признак равенства треугольников по трём сторонам (SSS).

1. Исходное состояние: факт $AB = AC$, точки $A, B, C$. Угловых фактов нет, цель не выводится.
2. Модель предлагает первое построение: $E$ — середина $AB$. Движок выводит $AE = EB$ и равенства углов при лучах $AE$ и $BE$, но не находит двух треугольников с тремя попарно равными сторонами; доказательство не найдено, в базе 5 фактов.
3. Модель предлагает второе построение: $D$ — середина $BC$. Движок добавляет факт середины и выводит $DB = DC$.
4. Из определения середины лучи $BD$ и $BC$ совпадают, как и $CD$ и $CB$. Поэтому $\angle ABD = \angle ABC$ и $\angle ACD = \angle ACB$.
5. Треугольники $ABD$ и $ACD$ равны по трём сторонам: $AB = AC$ по условию, $BD = CD$ по свойству середины, $AD = AD$ — общая сторона. Значит, $\angle ABD = \angle ACD$.
6. Транзитивность равенства углов даёт $\angle ABC = \angle ACB$. Цель выведена за 2 попытки построения.

### Метрики качества

Основная метрика — доля решённых задач на наборе IMO-AG-50 (45 геометрических задач IMO 2000–2024, разбитых на 50 формализованных условий). AG2 решает 42 из 50 (84%) против 27 из 50 (54%) у AG1; средний золотой медалист решает 40,9 из 50. Покрытие доменного языка выросло с 66% до 88%. При отключении ансамбля деревьев и использовании конфигурации AG1 с одним деревом AG2 решает 38 из 50, что показывает вклад SKEST в 4 задачи.

При обучении и оценке следует смотреть не только на итоговую долю решений, но и на долю формализуемых задач, число использованных вспомогательных построений и время поиска. Типичные ошибки связаны с границами языка: 6 из 8 нерешённых задач IMO-AG-50 не формализуются из-за неравенств и переменного числа точек, а 2 задачи требуют продвинутых геометрических приёмов и остаются нерешёнными после попытки.

## Пример реализации на Python

Код ниже воспроизводит минимальный нейро-символьный цикл: символьный движок хранит факты и выполняет замыкание, а роль языковой модели играет заранее заданный список кандидатов на вспомогательные построения. Реализация не содержит DDAR2 или Gemini и нужна, чтобы показать интерфейс между предлагающим модулем и проверяющим движком. Используется только стандартная библиотека Python.

```python
from itertools import combinations, permutations
from typing import Iterable, List, Optional, Set, Tuple

Segment = Tuple[str, str]
Angle = Tuple[str, str, str]
Fact = Tuple
Construction = Tuple[str, str, str, str]


def segment(a: str, b: str) -> Segment:
    return (a, b) if a <= b else (b, a)


def angle(a: str, b: str, c: str) -> Angle:
    return (a, b, c) if a <= c else (c, b, a)


def seg_equal(a: str, b: str, c: str, d: str) -> Fact:
    s1, s2 = segment(a, b), segment(c, d)
    return ("seg", s1, s2) if s1 <= s2 else ("seg", s2, s1)


def ang_equal(a: str, b: str, c: str, d: str, e: str, f: str) -> Fact:
    g1, g2 = angle(a, b, c), angle(d, e, f)
    return ("ang", g1, g2) if g1 <= g2 else ("ang", g2, g1)


def midpoint(m: str, a: str, b: str) -> Fact:
    a, b = (a, b) if a <= b else (b, a)
    return ("mid", m, a, b)


def fact_points(fact: Fact) -> Set[str]:
    kind = fact[0]
    if kind == "seg":
        return set(fact[1]) | set(fact[2])
    if kind == "ang":
        return set(fact[1]) | set(fact[2])
    if kind == "mid":
        return {fact[1], fact[2], fact[3]}
    return set()


def format_fact(fact: Fact) -> str:
    kind = fact[0]
    if kind == "seg":
        s1, s2 = fact[1], fact[2]
        return f"{s1[0]}{s1[1]} = {s2[0]}{s2[1]}"
    if kind == "ang":
        a1, a2 = fact[1], fact[2]
        return f"{a1[0]}{a1[1]}{a1[2]} = {a2[0]}{a2[1]}{a2[2]}"
    if kind == "mid":
        return f"{fact[1]} midpoint of {fact[2]}{fact[3]}"
    return str(fact)


class SymbolicEngine:
    def __init__(self, facts: Iterable[Fact]):
        self.facts: Set[Fact] = set(facts)
        self.steps: List[str] = []

    def points(self) -> Set[str]:
        result: Set[str] = set()
        for fact in self.facts:
            result |= fact_points(fact)
        return result

    def seg_equal(self, s1: Segment, s2: Segment) -> bool:
        if s1 == s2:
            return True
        fact = ("seg", s1, s2) if s1 <= s2 else ("seg", s2, s1)
        return fact in self.facts

    def ang_equal(self, a1: Angle, a2: Angle) -> bool:
        if a1 == a2:
            return True
        fact = ("ang", a1, a2) if a1 <= a2 else ("ang", a2, a1)
        return fact in self.facts

    def _add(self, fact: Fact, reason: Optional[str] = None) -> bool:
        if fact in self.facts:
            return False
        self.facts.add(fact)
        if reason is not None:
            self.steps.append(reason)
        return True

    def add_construction(self, construction: Construction) -> None:
        kind, new_point, a, b = construction
        if kind != "midpoint":
            raise ValueError(f"Unsupported construction: {kind}")
        self._add(
            midpoint(new_point, a, b),
            f"construction: {new_point} is midpoint of {a}{b}",
        )

    def _expand_midpoints(self) -> None:
        points = sorted(self.points())
        for fact in list(self.facts):
            if fact[0] != "mid":
                continue
            m, a, b = fact[1], fact[2], fact[3]
            self._add(
                seg_equal(m, a, m, b),
                f"midpoint {m} of {a}{b}: {m}{a} = {m}{b}",
            )
            for p in points:
                if p in (a, b, m):
                    continue
                self._add(
                    ang_equal(p, a, m, p, a, b),
                    f"ray {a}{m} coincides with {a}{b}: {p}{a}{m} = {p}{a}{b}",
                )
                self._add(
                    ang_equal(p, b, m, p, b, a),
                    f"ray {b}{m} coincides with {b}{a}: {p}{b}{m} = {p}{b}{a}",
                )

    def _merge_equalities(self, kind: str) -> None:
        facts = [fact for fact in self.facts if fact[0] == kind]
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for fact in facts:
            union(fact[1], fact[2])

        groups = {}
        for value in list(parent):
            groups.setdefault(find(value), []).append(value)

        for group in groups.values():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    value1, value2 = sorted((group[i], group[j]))
                    self._add((kind, value1, value2))

    def _close_equalities(self) -> None:
        self._merge_equalities("seg")
        self._merge_equalities("ang")

    def _apply_sss(self) -> None:
        points = sorted(self.points())
        triangles = list(combinations(points, 3))
        for t1 in triangles:
            a, b, c = t1
            for t2 in triangles:
                if t1 == t2:
                    continue
                for d, e, f in permutations(t2):
                    if not (
                        self.seg_equal(segment(a, b), segment(d, e))
                        and self.seg_equal(segment(b, c), segment(e, f))
                        and self.seg_equal(segment(a, c), segment(d, f))
                    ):
                        continue
                    pairs = (
                        (angle(a, b, c), angle(d, e, f)),
                        (angle(b, c, a), angle(e, f, d)),
                        (angle(c, a, b), angle(f, d, e)),
                    )
                    first = True
                    for x1, x2 in pairs:
                        fact = ("ang", x1, x2) if x1 <= x2 else ("ang", x2, x1)
                        reason = None
                        if first:
                            reason = (
                                f"SSS on triangles {a}{b}{c} and {d}{e}{f}: "
                                f"{a}{b}{c} = {d}{e}{f}"
                            )
                            first = False
                        self._add(fact, reason)

    def solve(self, goal: Fact, max_rounds: int = 20) -> bool:
        for _ in range(max_rounds):
            before = len(self.facts)
            self._expand_midpoints()
            self._close_equalities()
            self._apply_sss()
            self._close_equalities()
            if len(self.facts) == before:
                break
        return goal in self.facts


class ConstructionProposer:
    def __init__(self, candidates: List[Construction]):
        self.candidates = list(candidates)

    def proposals(self) -> List[Construction]:
        return self.candidates


def describe_construction(construction: Construction) -> str:
    kind, new_point, a, b = construction
    return f"{new_point} is the midpoint of {a}{b}"


def find_proof(
    base_facts: Iterable[Fact],
    goal: Fact,
    proposer: ConstructionProposer,
) -> Optional[SymbolicEngine]:
    for attempt, construction in enumerate(proposer.proposals(), start=1):
        engine = SymbolicEngine(base_facts)
        engine.add_construction(construction)
        print(f"Attempt {attempt}: {describe_construction(construction)}")
        if engine.solve(goal):
            return engine
        print(f"  no proof ({len(engine.facts)} facts)")
    return None


if __name__ == "__main__":
    base = [seg_equal("A", "B", "A", "C")]
    goal = ang_equal("A", "B", "C", "A", "C", "B")

    candidates = [
        ("midpoint", "E", "A", "B"),
        ("midpoint", "D", "B", "C"),
    ]
    engine = find_proof(base, goal, ConstructionProposer(candidates))

    if engine is None:
        print("Proof not found")
    else:
        print("Proof found")
        for step in engine.steps:
            print("  " + step)
        print("Goal:", format_fact(goal))
```

Вывод программы:

```text
Attempt 1: E is the midpoint of AB
  no proof (5 facts)
Attempt 2: D is the midpoint of BC
Proof found
  construction: D is midpoint of BC
  midpoint D of BC: DB = DC
  ray BD coincides with BC: ABD = ABC
  ray CD coincides with CB: ACD = ACB
  SSS on triangles ABD and ACD: ABD = ACD
Goal: ABC = ACB
```

## Достоинства и недостатки

**Достоинства:**

1. По сравнению с чисто символьным перебором вспомогательных построений языковая модель сокращает ветвление: она ранжирует кандидатов и позволяет проверять перспективные построения первыми.
2. По сравнению с AlphaGeometry 1 версия AG2 решает 42 из 50 задач вместо 27 и покрывает 88% формализуемых условий вместо 66%; ускорение DDAR2 более чем в 300 раз снижает стоимость одной проверки.
3. По сравнению с системами, которые генерируют ответ без формальной проверки, результат AG2 верифицируем: каждое доказательство состоит из шагов, выведенных символьным движком по правилам.
4. Механизм SKEST повышает полноту поиска: несколько деревьев с разными моделями обмениваются фактами, и при выключенном ансамбле число решённых задач падает с 42 до 38 из 50.
5. Доменный язык AG2 шире, чем у AG1: поддержка движущихся объектов, линейных уравнений для углов, отношений и расстояний, а также неконструктивных формулировок.

**Недостатки:**

1. По сравнению с полной евклидовой геометрией язык AG2 остаётся узким: переменное число точек, нелинейные уравнения и неравенства не поддерживаются, поэтому 6 из 8 нерешённых задач IMO-AG-50 даже не формализуются.
2. По сравнению с ручным доказательством система требует предварительной формализации; перевод условия с естественного языка через Gemini пока остаётся исследовательским этапом, и ошибка формализации ломает весь вывод.
3. По сравнению с локальным символьным движком полный контур AG2 дорог: нужны языковая модель Gemini, несколько деревьев поиска и значительные вычислительные ресурсы.
4. Нейросеть выбирает построения без объяснения причин; формальное доказательство проверяемо, но мотивация выбора конкретной вспомогательной точки остаётся непрозрачной, а сами доказательства могут занимать десятки и сотни шагов.
5. По сравнению с полным решателем задача может остаться нерешённой при исчерпании бюджета поиска: 2 задачи IMO-AG-50 требуют продвинутых приёмов и не были решены, отсутствие доказательства не говорит о ложности теоремы.

## Области применения

1. **Обучение геометрии.** Система может проверять построения ученика и выдавать формальное доказательство шагами, которые можно разобрать на уроке.
2. **Автоматическая проверка геометрических конфигураций.** В CAD- и sketching-системах AG2-подобный движок проверяет, следует ли заявленное свойство (коллинеарность, равенство углов, принадлежность окружности) из заданных ограничений, до перехода к численным методам.
3. **Генерация учебных и тестовых задач.** На синтетических диаграммах можно получать новые теоремы с готовыми проверенными доказательствами, а затем отбирать задачи нужной сложности для тренажёров и бенчмарков.
4. **Помощь в формальной математике.** Поиск вспомогательных построений полезен при формализации геометрических лемм: модель предлагает кандидатов, а символьный движок отбрасывает неверные ветви.
5. **Исследовательские интерфейсы для математики.** В прототипах связка «языковая модель — формализация — символьный движок» позволяет принимать условие на естественном языке и возвращать проверяемое доказательство, хотя надёжность такого интерфейса пока ниже, чем у работы с готовой формализацией.

## Источники

- [Gold-medalist Performance in Solving Olympiad Geometry with AlphaGeometry2](https://arxiv.org/abs/2502.03544) — Y. Chervonyi et al., arXiv:2502.03544, 2025.
- [Solving olympiad geometry without human demonstrations](https://doi.org/10.1038/s41586-023-06747-5) — T. H. Trinh et al., *Nature*, 625, 476–482, 2024.
- [AlphaGeometry: An Olympiad-level AI system for geometry](https://deepmind.google/blog/alphageometry-an-olympiad-level-ai-system-for-geometry/) — Google DeepMind, официальное описание системы и результатов, 2024.
