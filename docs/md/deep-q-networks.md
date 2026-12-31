---
title: Deep Q-Networks (DQN)
description: Алгоритм глубокого обучения с подкреплением, который приближает Q-функцию нейронной сетью и стабилизирует обучение воспроизведением опыта и целевой сетью.
date: 2026-12-27
tags:
  - "Машинное обучение"
  - "Обучение с подкреплением"
  - "Игровая разработка"
---

# Deep Q-Networks (DQN)

Deep Q-Networks (DQN) — алгоритм обучения с подкреплением, в котором Q-функция аппроксимируется глубокой нейронной сетью вместо таблицы. Он решает задачу выбора действия в среде с большим или непрерывным пространством состояний: на вход сети подаётся состояние (например, кадр игры), а на выходе получаются оценки $Q(s, a)$ для всех действий. В отличие от табличного Q-learning, DQN обобщает опыт между похожими состояниями, но платит за это нестабильным обучением, которое сдерживают буфер воспроизведения опыта и отдельная целевая сеть.

## Подробное описание

**Вход:** марковский процесс принятия решений (MDP) с множеством состояний $S$, множеством действий $A$, функцией награды $r$ и коэффициентом дисконтирования $\gamma$; агент получает наблюдения $s_t$ (вектор признаков, кадр изображения или сенсорные данные), выбирает действие $a_t$ и получает награду $r_t$, следующее состояние $s_{t+1}$ и признак окончания эпизода $d_t$.

**Выход:** нейронная сеть с параметрами $\theta$, приближающая оптимальную функцию ценности действия $Q^*(s, a)$, и жадная политика $\pi_\theta(s) = \arg\max_a Q(s, a; \theta)$, выбирающая лучшее действие для каждого состояния.

**Цель:** максимизировать ожидаемую дисконтированную сумму наград (доход) начиная с текущего состояния, не храня таблицу значений для каждого состояния и не перебирая все пары «состояние — действие».

**Предположения:** среда ведёт себя как марковский процесс, то есть следующее состояние и награда зависят от текущего состояния и действия, а не от всей истории; награды ограничены; $\gamma \in [0, 1)$; агент может многократно взаимодействовать со средой и получать достаточно разнообразного опыта.

**Ключевая идея.** Оптимальная Q-функция удовлетворяет уравнению оптимальности Беллмана, связывающему ценность текущего действия с наградой и максимальной ценностью следующего состояния. DQN минимизирует квадратичную ошибку между предсказанием сети $Q(s, a; \theta)$ и целевым значением $Q(s, a; \theta^-)$, подсчитанным по уравнению Беллмана на случайном мини-батче из буфера воспроизведения опыта. Два приёма — воспроизведение опыта и отдельная целевая сеть — уменьшают корреляцию между последовательными шагами и не позволяют цели обучения меняться на каждом обновлении.

**Обоснование.** Уравнение Беллмана задаёт неподвижную точку оператора оптимальности: если для всех переходов $Q(s, a; \theta)$ равно $r + \gamma \max_{a'} Q(s', a'; \theta^-)$, то сеть представляет оптимальную Q-функцию. В отличие от табличного Q-learning, при аппроксимации нейронной сетью и обучении вне политики (off-policy) с бутстрэпом общая гарантия сходимости не действует. Поэтому DQN — это стохастическая аппроксимация с эмпирическими приёмами стабилизации, а не алгоритм с гарантированным достижением оптимума на любом MDP.

Исторически алгоритм предложен в 2013 году в препринте Mnih и соавторов «Playing Atari with Deep Reinforcement Learning», а в 2015 году в статье для Nature было показано обучение на 49 играх Atari по сырым пикселям одной архитектурой сети. Дальнейшие варианты — Double DQN, приоритетное воспроизведение опыта и архитектуры с преимущественным потоком — развивают этот же подход; для непрерывных пространств действий применяют методы [policy gradient](policy-gradient.md) и actor-critic.

## Основные принципы

### Математическая формулировка

Доход агента начиная с шага $t$:

$$
G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
$$

Целевое значение для перехода $(s, a, r, s', d)$ и функция потерь:

$$
y = r + \gamma (1 - d) \max_{a'} Q(s', a'; \theta^-)
$$

$$
L(\theta) = \mathbb{E}_{(s, a, r, s', d) \sim U(D)}
\left[ \left( y - Q(s, a; \theta) \right)^2 \right]
$$

Периодическое обновление целевой сети:

$$
\theta^- \leftarrow \theta \quad \text{каждые } C \text{ эпизодов}
$$

Переменные:

- $s, a, s'$ — текущее состояние, выбранное действие и следующее состояние;
- $r$ — награда за переход;
- $d \in \{0, 1\}$ — признак окончания эпизода: при $d = 1$ бутстрэп отключается и цель равна $r$;
- $\gamma$ — коэффициент дисконтирования будущих наград;
- $Q(s, a; \theta)$ — оценка ценности действия онлайн-сетью с параметрами $\theta$;
- $\theta^-$ — параметры целевой сети, от которых считается цель $y$;
- $y$ — цель обучения, приближающаяся к оптимальной Q-функции;
- $D$ — буфер воспроизведения опыта с переходами;
- $U(D)$ — равномерная случайная выборка мини-батча из буфера $D$;
- $L(\theta)$ — средняя квадратичная ошибка между целью и предсказанием сети.

### Ключевые механизмы стабилизации

1. **Воспроизведение опыта (experience replay).** Переходы складываются в буфер $D$ и выбираются случайно в мини-батч. Это разрывает сильную временную корреляцию соседних кадров и позволяет использовать один переход в нескольких обновлениях.
2. **Целевая сеть.** Копия онлайн-сети $\theta^-$ обновляется реже, каждые $C$ эпизодов. Цель обучения на это время фиксирована, поэтому обучение напоминает регрессию к неподвижной цели, а не погоню за собственной меняющейся оценкой.
3. **Эпизодическое $\varepsilon$-жадное исследование.** С вероятностью $\varepsilon$ агент выбирает случайное действие, иначе — действие с максимальной оценкой сети. $\varepsilon$ уменьшается каждый эпизод до нижней границы, чтобы агент сначала исследовал среду, а затем использовал выученную политику.

### Схема обучения

```mermaid
flowchart LR
    Env["Среда"] -->|"sₜ"| Agent["Агент DQN"]
    Agent -->|"aₜ"| Env
    Env -->|"rₜ, sₜ₊₁, dₜ"| Agent
    Agent -->|"переход"| Buffer[("Replay Buffer")]
    Buffer -->|"случайный батч"| Train["Расчёт TD-цели и loss"]
    Train -->|"градиент по θ"| Online["Online-сеть θ"]
    Online -->|"Q(sₜ, aₜ; θ)"| Train
    Online -->|"копия каждые C эпизодов"| Target["Target-сеть θ⁻"]
    Target -->|"max Q(sₜ₊₁, ·; θ⁻)"| Train
    Online -->|"Q(s, ·; θ)"| Agent
```

### Пример выполнения

В коде ниже используется среда с двумя состояниями $0$ и $1$ и двумя действиями: действие `0` — неверный ход, он сразу завершает эпизод с наградой $-0.1$; действие `1` в состоянии $0$ переводит агента в состояние $1$ с наградой $0$, а в состоянии $1$ завершает эпизод с наградой $+1$. Состояние кодируется одноимённой диагональной строкой длины 2.

Шаг обучения для перехода $(s = 0, a = 1, r = 0, s' = 1, d = 0)$:

1. Целевая сеть оценивает действия в следующем состоянии: $Q(1, 0; \theta^-) = 0.2$, $Q(1, 1; \theta^-) = 0.8$.
2. Цель равна $y = r + \gamma \max_{a'} Q(1, a'; \theta^-) = 0 + 0.9 \cdot 0.8 = 0.72$.
3. Онлайн-сеть до обновления выдаёт $Q(0, 1; \theta) = 0.5$, ошибка TD равна $0.72 - 0.5 = 0.22$, квадратичная ошибка — $0.0484$.
4. Градиент шага сдвигает $Q(0, 1; \theta)$ в сторону $0.72$, а для перехода из состояния $1$ с действием $1$ признак $d = 1$ задаёт цель $y = 1$ без бутстрэпа.
5. После 200 эпизодов сеть выучивает ценности $Q(0, 0) = -0.1$, $Q(0, 1) = 0.9$, $Q(1, 0) = -0.1$, $Q(1, 1) = 1.0$: из состояния $0$ агент идёт действием $1$ в состояние $1$, а затем действием $1$ получает награду $1$. Средняя награда за первые 20 эпизодов равна $0.45$, за последние 20 — $1.00$.

### Метрики качества

- **Средняя суммарная награда на эпизод** — основная метрика: сравнивайте её с случайной политикой и снимайте оценку без исследования ($\varepsilon = 0$), чтобы отделить качество выученной политики от шумных шагов исследования.
- **Доля успешных эпизодов и длина эпизода** — показывают, насколько быстро агент достигает цели и не зацикливается ли в тупиковых состояниях.
- **TD-ошибка (MSE или Huber loss)** — диагностическая метрика; её рост одновременно с ростом награды нормален, но расходящиеся или скачущие значения сигнализируют о слишком большом шаге обучения или нестабильной целевой сети.
- **$\varepsilon$ и число случайных действий** — контроль баланса исследования и использования; слишком быстрое уменьшение $\varepsilon$ приводит к застреванию в плохой политике.
- **Оценки $Q(s, a)$ и стабильность жадной политики** — полезны для поиска переоценки значений и резких смен поведения; проверяйте их на отдельных состояниях, а не только по средней награде.

Типичные ошибки: обучаться на слишком маленьком буфере, где переходы всё ещё сильно коррелированы; обновлять целевую сеть на каждом шаге или, наоборот, слишком редко; оценивать качество во время обучения с включённым исследованием; использовать одну и ту же шкалу скорости обучения и размера батча без проверки стабильности.

## Пример реализации на Python

Для матричных операций и ручного расчёта градиентов сети используется `numpy` — без него реализация обратного прохода заняла бы заметно больше кода. Пример рассчитан на Python 3.9+.

```python
from collections import deque
from typing import Optional

import numpy as np


class QNetwork:
    """Двухслойная сеть с ReLU для аппроксимации Q-функции."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, rng: np.random.Generator):
        self.w1 = rng.normal(0.0, 0.3, size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0.0, 0.3, size=(hidden_dim, output_dim))
        self.b2 = np.zeros(output_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0.0, x @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2

    def train_step(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
        learning_rate: float,
    ) -> None:
        z = states @ self.w1 + self.b1
        hidden = np.maximum(0.0, z)
        q_values = hidden @ self.w2 + self.b2

        # MSE только по выбранному действию; dL/dQ = 2 * (Q - target)
        dq = np.zeros_like(q_values)
        rows = np.arange(len(states))
        dq[rows, actions] = 2.0 * (q_values[rows, actions] - targets) / len(states)

        dw2 = hidden.T @ dq
        db2 = dq.sum(axis=0)
        dhidden = dq @ self.w2.T
        dz = dhidden * (z > 0.0)
        dw1 = states.T @ dz
        db1 = dz.sum(axis=0)

        self.w1 -= learning_rate * dw1
        self.b1 -= learning_rate * db1
        self.w2 -= learning_rate * dw2
        self.b2 -= learning_rate * db2

    def copy_from(self, other: "QNetwork") -> None:
        self.w1 = other.w1.copy()
        self.b1 = other.b1.copy()
        self.w2 = other.w2.copy()
        self.b2 = other.b2.copy()


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        rng: np.random.Generator,
        gamma: float = 0.9,
        learning_rate: float = 0.05,
        epsilon_decay: float = 0.97,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = epsilon_decay
        self.rng = rng

        self.model = QNetwork(state_dim, 16, action_dim, rng)
        self.target_model = QNetwork(state_dim, 16, action_dim, rng)
        self.target_model.copy_from(self.model)
        self.memory: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=500)
        self.batch_size = 16

    def act(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))
        return int(np.argmax(self.model.forward(state[None, :])[0]))

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def replay(self) -> None:
        if len(self.memory) < self.batch_size:
            return
        indices = self.rng.choice(len(self.memory), size=self.batch_size, replace=False)
        batch = [self.memory[i] for i in indices]
        states = np.array([transition[0] for transition in batch])
        actions = np.array([transition[1] for transition in batch])
        rewards = np.array([transition[2] for transition in batch])
        next_states = np.array([transition[3] for transition in batch])
        dones = np.array([transition[4] for transition in batch], dtype=float)

        next_q = self.target_model.forward(next_states).max(axis=1)
        # Для терминального перехода бутстрэп отключается: цель равна награде.
        targets = rewards + self.gamma * next_q * (1.0 - dones)
        self.model.train_step(states, actions, targets, self.learning_rate)

    def end_episode(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def sync_target(self) -> None:
        self.target_model.copy_from(self.model)


def encode(state: int, state_dim: int = 2) -> np.ndarray:
    vector = np.zeros(state_dim)
    vector[state] = 1.0
    return vector


def step(state: int, action: int) -> tuple[Optional[int], float, bool]:
    if action == 0:
        return None, -0.1, True
    if state == 0:
        return 1, 0.0, False
    return None, 1.0, True


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    agent = DQNAgent(state_dim=2, action_dim=2, rng=rng)
    episodes = 200
    rewards_history = []

    for episode in range(episodes):
        state = 0
        state_vector = encode(state)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.act(state_vector)
            next_state, reward, done = step(state, action)
            next_vector = encode(next_state) if next_state is not None else np.zeros(2)
            agent.remember(state_vector, action, reward, next_vector, done)
            agent.replay()
            total_reward += reward
            state_vector = next_vector
            if next_state is not None:
                state = next_state
        agent.end_episode()
        rewards_history.append(total_reward)
        if episode % 10 == 0:
            agent.sync_target()

    print(f"Средняя награда за первые 20 эпизодов: {np.mean(rewards_history[:20]):.2f}")
    print(f"Средняя награда за последние 20 эпизодов: {np.mean(rewards_history[-20:]):.2f}")
    print(f"Финальное epsilon: {agent.epsilon:.2f}")
    for s in (0, 1):
        q = agent.model.forward(encode(s)[None, :])[0]
        print(f"Q({s}, a=0) = {q[0]:.3f}, Q({s}, a=1) = {q[1]:.3f}")

    state_vector = encode(0)
    path = []
    total_reward = 0.0
    done = False
    state = 0
    while not done:
        action = agent.act(state_vector, explore=False)
        next_state, reward, done = step(state, action)
        path.append(action)
        total_reward += reward
        if next_state is not None:
            state = next_state
            state_vector = encode(state)
    print(f"Жадная политика: действия {path}, награда {total_reward:.2f}")
```

Результат запуска:

```text
Средняя награда за первые 20 эпизодов: 0.45
Средняя награда за последние 20 эпизодов: 1.00
Финальное epsilon: 0.05
Q(0, a=0) = -0.100, Q(0, a=1) = 0.900
Q(1, a=0) = -0.100, Q(1, a=1) = 1.000
Жадная политика: действия [1, 1], награда 1.00
```

## Достоинства и недостатки

**Достоинства:**

1. Работает с сырыми наблюдениями — пикселями, сенсорами или векторами признаков, — тогда как табличный Q-learning требует явно перечислить все состояния и хранит отдельное значение для каждой пары «состояние — действие».
2. Обучение вне политики позволяет переиспользовать переходы из буфера много раз; on-policy методы вроде REINFORCE или A2C не могут так эффективно применять данные, собранные старой политикой.
3. Одношаговая TD-цель с бутстрэпом обычно имеет меньшую дисперсию, чем полная сумма наград Монте-Карло, поэтому обучение идёт стабильнее и быстрее на длинных эпизодах.
4. Одна сеть за один прямой проход оценивает все дискретные действия, что проще и дешевле, чем отдельная модель или actor-critic для небольших наборов действий.

**Недостатки:**

1. Нет общей гарантии сходимости при аппроксимации функции и off-policy бутстрэпе: табличный Q-learning сходится при достаточном посещении состояний, а DQN может осциллировать или расходиться без аккуратно подобранных гиперпараметров.
2. Требует много взаимодействий со средой и вычислений: на задачах с небольшим числом состояний табличный Q-learning обучится быстрее и даст точные значения.
3. Максимум по действиям в цели смещён вверх, поэтому DQN склонен переоценивать ценности; Double DQN уменьшает смещение, разделяя выбор действия и его оценку.
4. Поддерживает только дискретные действия, поскольку выбирает $\arg\max_a Q(s, a)$; для непрерывного управления нужны actor-critic алгоритмы вроде DDPG или SAC.
5. Чувствителен к размеру буфера, скорости обучения, частоте синхронизации целевой сети и расписанию $\varepsilon$; неудачные значения легко приводят к застреванию или расходимости.

## Области применения

1. Игровые среды и симуляторы: управление агентом по кадрам в Atari-подобных играх, обучение поведения NPC и проверка баланса уровней, где решение принимается по пиксельному наблюдению.
2. Рекомендательные системы: последовательный выбор карточки или товара с отложенной наградой — клик даёт промежуточный сигнал, а покупка или удержание пользователя измеряются позже.
3. Робототехника и симуляция: дискретные решения вроде «захватить/отпустить», выбора направления движения или режима манипулятора при обучении в физическом симуляторе.
4. Управление вычислительными и сетевыми ресурсами: выбор действий масштабирования, маршрутизации или распределения задач по телеметрии с дискретным набором команд.
5. Динамическое ценообразование, реклама и продажи: последовательные решения о скидке или показе предложения, где награда приходит с задержкой и зависит от предыдущих шагов.

## Источники

- [Mnih, V. et al. Playing Atari with Deep Reinforcement Learning (arXiv:1312.5602)](https://arxiv.org/abs/1312.5602)
- [Mnih, V. et al. Human-level control through deep reinforcement learning. Nature, 2015](https://doi.org/10.1038/nature14236)
- [van Hasselt, H. et al. Deep Reinforcement Learning with Double Q-learning (arXiv:1509.06461)](https://arxiv.org/abs/1509.06461)
