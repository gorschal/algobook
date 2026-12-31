---
title: Jump Point Search (JPS)
description: Оптимизированный алгоритм поиска кратчайшего пути на равномерных сетках, который пропускает симметричные клетки и ускоряет A*.
date: 2026-12-28
tags:
  - "Игровая разработка"
  - "Робототехника и автономные системы"
  - "ГИС и картография"
---

# Jump Point Search (JPS)

Jump Point Search (JPS) — алгоритм поиска кратчайшего пути на равномерной 8-связной сетке, ускоряющий A\* за счёт пропуска клеток, которые не влияют на оптимальность маршрута. Вместо того чтобы добавлять в открытый список каждого соседа, JPS «прыгает» вдоль направления движения до точки перехода или препятствия. В отличие от A\*, который на открытом поле исследует множество симметричных путей, JPS хранит только точки перехода и сохраняет гарантию кратчайшего пути.

## Подробное описание

**Постановка задачи:**

- **Вход:** прямоугольная сетка, где клетка либо проходима, либо занята препятствием; начальная и целевая координаты.
- **Выход:** последовательность клеток кратчайшего пути от старта до цели или сообщение о недостижимости.
- **Цель:** найти путь минимальной стоимости при цене ортогонального шага 1 и диагонального шага $\sqrt{2}$.
- **Предположения:** сетка равномерная, 8-связная, диагональное перемещение разрешено, если клетка назначения свободна; стоимость входа в клетку не зависит от её координат.

**Ключевая идея.** JPS работает поверх A\* и изменяет только генерацию преемников. Если в клетку $p$ пришли из родителя в направлении $d$, большинство соседей $p$ можно не рассматривать: путь в них через $p$ не лучше пути через одного из канонических соседей. Остаются только «естественные» направления и «принудительные соседи» (forced neighbors), появляющиеся из-за препятствий. Алгоритм «прыгает» в каждом направлении, пока не встретит цель, принудительного соседа или препятствие; найденная клетка становится преемником в открытом списке.

### Корректность

Пусть путь пришёл в клетку $p$ из родителя в направлении $d$. Для любого соседа $q$, который не является естественным или принудительным, существует путь от родителя до $q$, проходящий через одного из соседей $p$, с той же или меньшей стоимостью. Поэтому исключение $q$ не удаляет ни одного кратчайшего маршрута. Если препятствие блокирует этот обходной путь, сосед $q$ становится принудительным и сохраняется в списке преемников. Переход между точками перехода имеет стоимость октадного расстояния, поэтому A\* с допустимой и согласованной эвристикой находит оптимальный путь.

**Исторический контекст:** алгоритм предложили Даниэль Харабор (Daniel Harabor) и Албан Грастиен (Alban Grastien) в 2011 году в работе «Online Graph Pruning for Pathfinding on Grid Maps». JPS развивает идею ускорения A\* на регулярных сетках и не требует предварительной обработки карты.

## Основные принципы

### Математическая формулировка

Стоимость узла $n$ оценивается так же, как в A\*:

$$
f(n) = g(n) + h(n)
$$

Где:

- $g(n)$ — накопленная стоимость пути от старта до узла $n$;
- $h(n)$ — эвристическая оценка стоимости от $n$ до цели.

Для 8-связной сетки используют октадное расстояние:

$$
h(n) = D \cdot \max(dx, dy) + (D_2 - D) \cdot \min(dx, dy)
$$

Где:

- $dx = |x_n - x_{\text{goal}}|$, $dy = |y_n - y_{\text{goal}}|$ — разности координат по осям;
- $D = 1$ — стоимость ортогонального шага;
- $D_2 = \sqrt{2}$ — стоимость диагонального шага.

Эта эвристика не превышает реальную стоимость пути и не меняется быстрее стоимости одного шага, поэтому она допустима и согласована.

### Исключение симметрии и принудительные соседи

Точка перехода — клетка, в которой маршрут может изменить направление или где возникает принудительный сосед. Для направления $d=(dx,dy)$ проверка принудительных соседей в клетке $(x,y)$ сводится к таким условиям:

- при ортогональном движении по оси $x$: клетка $(x, y \pm 1)$ занята, а $(x + dx, y \pm 1)$ свободна;
- при ортогональном движении по оси $y$: клетка $(x \pm 1, y)$ занята, а $(x \pm 1, y + dy)$ свободна;
- при диагональном движении: занята клетка $(x - dx, y)$, а $(x - dx, y + dy)$ свободна, либо занята $(x, y - dy)$, а $(x + dx, y - dy)$ свободна.

Когда хотя бы одно условие выполнено, клетка становится точкой перехода и добавляется в открытый список.

### Блок-схема алгоритма

```mermaid
flowchart TD
    Start[Начало прыжка] --> CheckValid{Клетка проходима?}
    CheckValid -- Нет --> ReturnNull[Вернуть NULL]
    CheckValid -- Да --> CheckGoal{Это цель?}
    CheckGoal -- Да --> ReturnPoint[Вернуть точку перехода]
    CheckGoal -- Нет --> CheckForced{Есть принудительный сосед?}
    CheckForced -- Да --> ReturnPoint
    CheckForced -- Нет --> IsDiagonal{Движение диагональное?}
    IsDiagonal -- Да --> CheckSide{Есть точка на боковом луче?}
    CheckSide -- Да --> ReturnPoint
    CheckSide -- Нет --> NextStep[Перейти к следующей клетке]
    IsDiagonal -- Нет --> NextStep
    NextStep --> CheckValid
```

### Пример выполнения

Рассмотрим сетку 7 × 7, в которой препятствие образует вертикальную стену в столбце 3 при строках 1–4. Старт — $(0,0)$, цель — $(6,6)$:

```text
S......
...#...
...#...
...#...
...#...
.......
......G
```

1. Из старта $(0,0)$ проверяются все 8 направлений. Луч вправо упирается в точку перехода $(0,3)$: клетка $(1,3)$ занята, а $(1,4)$ свободна. Диагональный луч находит $(2,2)$: из неё прыжок вдоль оси $x$ достигает точки $(4,2)$.
2. В очереди остаются $(0,3)$ с $f = 3 + 7.243 = 10.243$ и $(2,2)$ с $f = 2.828 + 5.657 = 8.485$. Сначала раскрывается $(2,2)$.
3. Из $(2,2)$ доступен переход вниз к $(4,2)$: там клетка $(4,3)$ занята, поэтому $(5,3)$ становится принудительным соседом. Стоимость $g(4,2) = 2.828 + 2 = 4.828$.
4. Из $(4,2)$ диагональный прыжок находит $(5,3)$; $g = 4.828 + 1.414 = 6.243$. Из $(5,3)$ диагональный луч находит $(6,4)$, а принудительный сосед $(4,4)$ добавляется в очередь с большей оценкой.
5. Из $(6,4)$ горизонтальный прыжок по строке 6 достигает цели $(6,6)$: $g = 7.657 + 2 = 9.657$.
6. Восстановленный путь состоит из 8 шагов: $(0,0) \to (1,1) \to (2,2) \to (3,2) \to (4,2) \to (5,3) \to (6,4) \to (6,5) \to (6,6)$. Его стоимость $4\sqrt{2} + 4 \approx 9.657$ минимальна.

### Сложность

В худшем случае JPS, как и A\*, выполняет $O(E \log V)$ операций по числу раскрытых точек перехода, но на больших открытых участках пропускает большинство клеток и сокращает размер открытого списка на порядки. Каждая точка перехода хранит только координаты и стоимость, поэтому память пропорциональна числу точек перехода, а не площади всей сетки. На сильно загромождённых картах или сетках с разной стоимостью клеток выигрыш уменьшается, а логика прыжков может работать медленнее обычного A\*.

## Пример реализации на Python

Код использует только стандартную библиотеку Python. Диагональное перемещение разрешено, если клетка назначения проходима; для карт, где запрещено срезать углы, условия принудительных соседей нужно дополнить проверкой боковых клеток.

```python
import heapq
import math
from typing import List, Optional, Set, Tuple

COST_STRAIGHT = 1.0
COST_DIAGONAL = math.sqrt(2.0)
Position = Tuple[int, int]


def heuristic(a: Position, b: Position) -> float:
    """Октадное расстояние для 8-связной сетки."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return COST_STRAIGHT * max(dx, dy) + (COST_DIAGONAL - COST_STRAIGHT) * min(dx, dy)


def is_valid(grid: List[List[int]], pos: Position) -> bool:
    """Проверяет границы сетки и проходимость клетки (0 — свободно)."""
    x, y = pos
    rows = len(grid)
    if rows == 0:
        return False
    cols = len(grid[0])
    return 0 <= x < rows and 0 <= y < cols and grid[x][y] == 0


def forced_directions(grid: List[List[int]], x: int, y: int,
                      dx: int, dy: int) -> List[Position]:
    """Возвращает направления на принудительных соседей клетки."""
    result: List[Position] = []
    if dx != 0 and dy != 0:
        if not is_valid(grid, (x - dx, y)) and is_valid(grid, (x - dx, y + dy)):
            result.append((-dx, dy))
        if not is_valid(grid, (x, y - dy)) and is_valid(grid, (x + dx, y - dy)):
            result.append((dx, -dy))
    elif dx != 0:
        if not is_valid(grid, (x, y + 1)) and is_valid(grid, (x + dx, y + 1)):
            result.append((dx, 1))
        if not is_valid(grid, (x, y - 1)) and is_valid(grid, (x + dx, y - 1)):
            result.append((dx, -1))
    else:
        if not is_valid(grid, (x + 1, y)) and is_valid(grid, (x + 1, y + dy)):
            result.append((1, dy))
        if not is_valid(grid, (x - 1, y)) and is_valid(grid, (x - 1, y + dy)):
            result.append((-1, dy))
    return result


def jump(grid: List[List[int]], current: Position, direction: Position,
         goal: Position) -> Optional[Position]:
    """Ищет следующую точку перехода вдоль заданного направления."""
    dx, dy = direction
    x, y = current

    while True:
        nx, ny = x + dx, y + dy
        nxt = (nx, ny)
        if not is_valid(grid, nxt):
            return None
        if nxt == goal:
            return nxt
        if forced_directions(grid, nx, ny, dx, dy):
            return nxt
        if dx != 0 and dy != 0:
            if jump(grid, nxt, (dx, 0), goal) is not None:
                return nxt
            if jump(grid, nxt, (0, dy), goal) is not None:
                return nxt
        x, y = nx, ny


class Node:
    """Узел открытого списка A*."""

    def __init__(self, position: Position, parent: Optional["Node"] = None,
                 g: float = 0.0, h: float = 0.0):
        self.position = position
        self.parent = parent
        self.g = g
        self.h = h
        self.f = g + h

    def __lt__(self, other: "Node") -> bool:
        if self.f != other.f:
            return self.f < other.f
        return self.h < other.h


def segment_cost(a: Position, b: Position) -> float:
    """Стоимость прямого или диагонального перехода между точками."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return COST_STRAIGHT * max(dx, dy) + (COST_DIAGONAL - COST_STRAIGHT) * min(dx, dy)


def successors(grid: List[List[int]], node: Node, goal: Position) -> List[Position]:
    """Генерирует только естественных и принудительных преемников."""
    x, y = node.position
    if node.parent is None:
        directions = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                      (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        px, py = node.parent.position
        dx = max(-1, min(1, x - px))
        dy = max(-1, min(1, y - py))
        if dx != 0 and dy != 0:
            directions = [(dx, dy), (dx, 0), (0, dy)]
            directions.extend(forced_directions(grid, x, y, dx, dy))
        elif dx != 0:
            directions = [(dx, 0), (dx, 1), (dx, -1)]
        else:
            directions = [(0, dy), (1, dy), (-1, dy)]

    result = []
    for direction in directions:
        jump_point = jump(grid, (x, y), direction, goal)
        if jump_point is not None:
            result.append(jump_point)
    return result


def expand_path(jump_points: List[Position]) -> List[Position]:
    """Разворачивает сжатый путь из точек перехода в последовательность клеток."""
    if not jump_points:
        return []
    path = [jump_points[0]]
    for a, b in zip(jump_points, jump_points[1:]):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
        step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
        x, y = a
        while (x, y) != b:
            x += step_x
            y += step_y
            path.append((x, y))
    return path


def jps_search(grid: List[List[int]], start: Position, goal: Position) -> List[Position]:
    """Ищет кратчайший путь алгоритмом Jump Point Search."""
    if not is_valid(grid, start) or not is_valid(grid, goal):
        return []

    start_node = Node(start, None, 0.0, heuristic(start, goal))
    open_list: List[Node] = [start_node]
    heapq.heapify(open_list)
    best_g = {start: 0.0}
    closed: Set[Position] = set()

    while open_list:
        current = heapq.heappop(open_list)
        if current.position in closed:
            continue
        if current.g > best_g.get(current.position, math.inf) + 1e-9:
            continue
        closed.add(current.position)

        if current.position == goal:
            points: List[Position] = []
            node: Optional[Node] = current
            while node is not None:
                points.append(node.position)
                node = node.parent
            points.reverse()
            return expand_path(points)

        for nxt in successors(grid, current, goal):
            if nxt in closed:
                continue
            tentative_g = current.g + segment_cost(current.position, nxt)
            if tentative_g + 1e-9 < best_g.get(nxt, math.inf):
                best_g[nxt] = tentative_g
                heapq.heappush(
                    open_list,
                    Node(nxt, current, tentative_g, heuristic(nxt, goal)),
                )

    return []


if __name__ == "__main__":
    grid = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    start, goal = (0, 0), (6, 6)
    path = jps_search(grid, start, goal)
    if path:
        cost = sum(segment_cost(a, b) for a, b in zip(path, path[1:]))
        print(f"Путь из {start} в {goal}: {path}")
        print(f"Длина: {len(path) - 1} шагов, стоимость: {cost:.4f}")
        for i, row in enumerate(grid):
            line = []
            for j, cell in enumerate(row):
                if (i, j) == start:
                    line.append("S")
                elif (i, j) == goal:
                    line.append("G")
                elif (i, j) in path:
                    line.append("*")
                elif cell == 1:
                    line.append("#")
                else:
                    line.append(".")
            print(" ".join(line))
```

## Достоинства и недостатки

**Достоинства:**

1. Высокая производительность на открытых сетках: по сравнению с A\* JPS обрабатывает меньше узлов, потому что не хранит промежуточные клетки длинных прямых участков.
2. Оптимальность: JPS сохраняет все маршруты, которые могут оказаться кратчайшими, поэтому при допустимой эвристике находит путь той же стоимости, что и A\*.
3. Экономия памяти: открытый список содержит только точки перехода, а не все исследованные клетки.
4. Простота интеграции: алгоритм заменяет только генерацию преемников в A\*, поэтому остальные структуры поиска остаются прежними.

**Недостатки:**

1. Ограничение по стоимости: JPS рассчитан на равномерные сетки; на весовых картах и произвольных графах теряет преимущество и требует других методов.
2. Сложность реализации: правила принудительных соседей зависят от правил перемещения, особенно от разрешения или запрета срезать углы; ошибка в них даёт неоптимальный или неполный путь.
3. Накладные расходы на маленьких картах: проверка лучей может стоить дороже, чем простой перебор соседей в A\*.
4. Зависимость от геометрии: в лабиринтах с частыми поворотами и препятствиями почти каждая клетка становится точкой перехода, и выигрыш исчезает.

## Области применения

1. Игровая разработка: навигация персонажей и юнитов в стратегиях, RPG и тактических играх на больших открытых картах.
2. Робототехника: планирование маршрута мобильных роботов внутри складов и производственных помещений, где пространство представлено регулярной сеткой.
3. ГИС и картография: построение пешеходных и транспортных маршрутов по сеточным моделям городских кварталов.
4. Логистика: поиск маршрутов внутри складов с регулярной стеллажной разметкой и оценка времени перемещения техники.

## Источники

- [Harabor, D., Grastien, A. Online Graph Pruning for Pathfinding on Grid Maps (2011)](https://doi.org/10.1609/aaai.v25i1.7994)
