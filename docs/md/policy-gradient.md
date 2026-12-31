---
title: Policy Gradient (Градиент политики)
description: Policy Gradient — семейство алгоритмов обучения с подкреплением, которые оптимизируют параметризованную политику агента напрямую через градиентный подъём ожидаемой награды.
date: 2026-12-30
tags:
  - "Машинное обучение"
  - "Торговля и коммерция"
  - "Обучение с подкреплением"
---

# Policy Gradient (Градиент политики)

Policy Gradient (PG, градиент политики) — семейство алгоритмов обучения с подкреплением, которые оптимизируют параметризованную политику $\pi_\theta(a|s)$ напрямую, вычисляя градиент ожидаемой награды по параметрам. В отличие от value-based методов вроде Q-learning и DQN, которые сначала оценивают ценность действий, а затем выбирают лучшее, Policy Gradient меняет вероятности действий и естественно работает с непрерывным и стохастическим пространством действий. Базовый вариант REINFORCE оценивает градиент по полным эпизодам, а Actor-Critic и PPO снижают дисперсию и стабилизируют обучение.

## Подробное описание

**Постановка задачи:**

- **Вход:** среда, задающая состояния $s$, действия $a$, награды $r$ и коэффициент дисконтирования $\gamma \in [0, 1]$; параметризованная политика $\pi_\theta(a|s)$; скорость обучения $\alpha$ и число эпизодов.
- **Выход:** параметры $\theta$, задающие политику, которая максимизирует ожидаемую суммарную дисконтированную награду.
- **Цель:** максимизировать $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$, где траектория $\tau$ порождается взаимодействием агента со средой.
- **Предположения:** политика дифференцируема по $\theta$; награда может быть недифференцируемой по действиям; для REINFORCE данные собираются текущей политикой (on-policy), а эпизоды конечны или усечены по горизонту.

**Ключевая идея.** Трюк с логарифмической производной переписывает градиент ожидания как ожидание градиента логарифма вероятности, умноженного на возврат:

$$
\nabla_\theta \pi_\theta(a|s) = \pi_\theta(a|s) \nabla_\theta \log \pi_\theta(a|s)
$$

В результате среда не дифференцируется по $\theta$: достаточно сгенерировать траектории под текущей политикой и взвесить $\nabla_\theta \log \pi_\theta(a_t|s_t)$ фактическим возвратом. Действия с высокой наградой получают большее увеличение вероятности, а неудачные — уменьшение.

**Обоснование.** Теорема о градиенте политики (Policy Gradient Theorem) показывает, что градиент цели зависит от $\theta$ только через $\nabla_\theta \log \pi_\theta(a|s)$, если оценка качества действия $Q^{\pi_\theta}(s,a)$ или возврат $G_t$ известна или оценена выборкой. Вычитание базовой линии $b(s_t)$, не зависящей от действия, не меняет математическое ожидание градиента, так как $\mathbb{E}_{a \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a|s_t)] = 0$, но снижает дисперсию оценки.

**Исторический контекст.** Алгоритм REINFORCE предложил Рональд Уильямс в 1992 году. В 2000 году Саттон, Макаллестер, Сингх и Мансур сформулировали теорему о градиенте политики для функций приближения. Позже появились Actor-Critic, сочетающий политику и оценку ценности, а также TRPO и PPO, ограничивающие шаг обновления политики.

## Основные принципы

### Математическая формулировка

Цель обучения — максимизировать ожидаемую сумму наград вдоль траектории:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} [R(\tau)]
= \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^{T} \gamma^t r_t \right]
$$

Где:

- $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$ — траектория взаимодействия;
- $\pi_\theta(a|s)$ — вероятность выбрать действие $a$ в состоянии $s$ при параметрах $\theta$;
- $\gamma$ — коэффициент дисконтирования будущих наград;
- $R(\tau)$ — суммарная дисконтированная награда эпизода.

Градиент цели по параметрам политики для дисконтированного возврата $G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k$:

$$
\nabla_\theta J(\theta) =
\mathbb{E}_{\pi_\theta} \left[
\sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t|s_t) \, (G_t - b(s_t))
\right]
$$

Где:

- $\nabla_\theta \log \pi_\theta(a_t|s_t)$ — направление изменения параметров, увеличивающее вероятность выбранного действия;
- $G_t$ — возврат от шага $t$ до конца эпизода;
- $b(s_t)$ — базовая линия (baseline), например средний возврат по эпизоду или оценка ценности состояния; она не меняет ожидание градиента, но уменьшает его дисперсию.

Параметры обновляются шагом градиентного подъёма:

$$
\theta \leftarrow \theta + \alpha \, \nabla_\theta J(\theta)
$$

Для дискретной политики с логитами $z_i = w_i^T s$ вероятности задаются softmax:

$$
\pi_\theta(a=i|s) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

Производная логарифма по логиту имеет замкнутый вид:

$$
\frac{\partial \log \pi_\theta(a|s)}{\partial z_j} = \mathbb{1}[j = a] - \pi_\theta(a=j|s)
$$

Где $\mathbb{1}[j = a]$ равно 1 для выбранного действия и 0 для остальных. Поэтому для выбранного действия логит сдвигается пропорционально $1 - p_a$, а для остальных — пропорционально $-p_j$; такой сдвиг не требует ручного дифференцирования среды.

### Блок-схема алгоритма REINFORCE

```mermaid
flowchart TD
    A["Инициализация параметров theta"] --> B["Сгенерировать эпизод по политике pi_theta"]
    B --> C["Для каждого шага t вычислить возврат G_t"]
    C --> D["Вычислить преимущество A_t = G_t - b"]
    D --> E["grad_J = сумма grad_log_pi * A_t"]
    E --> F["Обновить theta: theta = theta + alpha * grad_J"]
    F --> G{"Достигнут лимит эпизодов?"}
    G -->|"Нет"| B
    G -->|"Да"| H["Конец обучения"]
```

### Пример выполнения

Рассмотрим эпизод из двух шагов с одним состоянием и двумя действиями. Политика для этого состояния выдаёт вероятности $\pi(0|s) = 0.6$, $\pi(1|s) = 0.4$; логиты равны $z = (0.405, 0)$, потому что softmax от них даёт $(0.6, 0.4)$. Пусть $\gamma = 0.9$, скорость обучения $\alpha = 0.1$.

1. На шаге 0 выбрано действие $a_0 = 0$ и получена награда $r_0 = 1$; на шаге 1 выбрано действие $a_1 = 1$ и получена награда $r_1 = 0$.
2. Возвраты: $G_0 = r_0 + \gamma r_1 = 1$, $G_1 = r_1 = 0$.
3. Базовая линия по эпизоду: среднее возвратов равно $0.5$, стандартное отклонение — $0.5$, поэтому нормализованные преимущества $A_0 = +1$, $A_1 = -1$.
4. Градиент шага 0 при $a_0 = 0$: для логитов $(z_0, z_1)$ получаем $(1 - 0.6, -0.4) = (0.4, -0.4)$. Градиент шага 1 при $a_1 = 1$: $(-0.6, 1 - 0.4) = (-0.6, 0.6)$.
5. Взвешенная сумма с преимуществами: $\Delta z = 0.1 \cdot (+1 \cdot (0.4, -0.4) - 1 \cdot (-0.6, 0.6)) = (0.1, -0.1)$. Новые логиты $(0.505, -0.1)$ дают вероятности $(0.647, 0.353)$.
6. Вероятность выгодного действия 0 выросла с $0.6$ до $0.647$; на следующей итерации политика будет чаще выбирать его и получать награду.

### Метрики качества

- **Средняя награда эпизода и success rate.** Основная метрика — средний возврат на отложенных эпизодах; при стохастической среде и случайной инициализации сравнивайте несколько запусков с разными seed и доверительными интервалами.
- **Дисперсия оценки градиента.** REINFORCE шумен из-за оценки по полным возвратам; следите за дисперсией преимуществ и сравнивайте с вариантом с baseline или Actor-Critic.
- **Энтропия политики и KL-расстояние.** Падение энтропии до нуля означает преждевременный коллапс в одно действие, а слишком большой KL между старой и новой политикой ведёт к нестабильным обновлениям; PPO ограничивает это отношение.
- **Типичные ошибки.** Масштаб награды и слишком большой шаг обучения разрушают политику; отчёт по одному seed даёт ложную картину; off-policy данные нельзя использовать без весов важности.

## Пример реализации на Python

```python
import math
import random
from typing import List, Sequence, Tuple

State = List[float]


class PolicyNetwork:
    """Линейная политика с softmax для дискретных действий."""

    def __init__(self, state_dim: int, action_dim: int) -> None:
        self.weights = [
            [random.gauss(0.0, 0.1) for _ in range(state_dim)]
            for _ in range(action_dim)
        ]
        self.state_dim = state_dim
        self.action_dim = action_dim

    def get_probs(self, state: Sequence[float]) -> List[float]:
        logits = [
            sum(self.weights[i][j] * state[j] for j in range(self.state_dim))
            for i in range(self.action_dim)
        ]
        max_logit = max(logits)
        exp_logits = [math.exp(z - max_logit) for z in logits]
        total = sum(exp_logits)
        return [value / total for value in exp_logits]

    def choose_action(self, state: Sequence[float]) -> int:
        probs = self.get_probs(state)
        r = random.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                return i
        return self.action_dim - 1

    def update_weights(
        self,
        state: Sequence[float],
        action: int,
        advantage: float,
        lr: float,
    ) -> None:
        probs = self.get_probs(state)
        for j in range(self.state_dim):
            for i in range(self.action_dim):
                # Производная log-вероятности softmax по логиту i
                indicator = 1.0 if i == action else 0.0
                grad = (indicator - probs[i]) * state[j]
                self.weights[i][j] += lr * advantage * grad


class ReinforceAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        lr: float = 0.01,
    ) -> None:
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.gamma = gamma
        self.lr = lr
        self.memory: List[Tuple[State, int, float]] = []

    def act(self, state: Sequence[float]) -> int:
        return self.policy.choose_action(state)

    def remember(self, state: State, action: int, reward: float) -> None:
        self.memory.append((state, action, reward))

    def learn(self) -> None:
        if not self.memory:
            return

        returns = [0.0] * len(self.memory)
        G = 0.0
        for t in range(len(self.memory) - 1, -1, -1):
            G = self.memory[t][2] + self.gamma * G
            returns[t] = G

        mean_return = sum(returns) / len(returns)
        variance = sum((r - mean_return) ** 2 for r in returns) / len(returns)
        std_return = math.sqrt(variance)
        if std_return > 1e-8:
            advantages = [(r - mean_return) / std_return for r in returns]
        else:
            advantages = returns

        for i, (state, action, _) in enumerate(self.memory):
            self.policy.update_weights(state, action, advantages[i], self.lr)

        self.memory = []


if __name__ == "__main__":
    random.seed(42)

    STATE_DIM = 4
    ACTION_DIM = 3
    agent = ReinforceAgent(STATE_DIM, ACTION_DIM)
    test_state = [0.5] * STATE_DIM

    before = agent.policy.get_probs(test_state)
    print("Вероятности действий до обучения:", [round(p, 3) for p in before])

    for episode in range(100):
        state = [random.random() for _ in range(STATE_DIM)]
        total_reward = 0.0

        for _ in range(5):
            action = agent.act(state)
            # Действие 0 выгодно, остальные штрафуются
            reward = 1.0 if action == 0 else -0.5
            agent.remember(state, action, reward)
            total_reward += reward
            state = [random.random() for _ in range(STATE_DIM)]

        agent.learn()

        if episode % 20 == 0:
            print(f"Эпизод {episode:3d}, награда за эпизод: {total_reward:.2f}")

    after = agent.policy.get_probs(test_state)
    print("\nВероятности действий после обучения:", [round(p, 3) for p in after])

    counts = [0] * ACTION_DIM
    for _ in range(1000):
        counts[agent.act(test_state)] += 1
    print("Частота выбора действий на 1000 прогонов:", counts)
```

## Достоинства и недостатки

**Достоинства:**

1. **Непрерывные действия.** В отличие от DQN, который перебирает дискретные действия, политика может выдавать параметры непрерывного распределения, например угол поворота руля или момент сустава.
2. **Естественное исследование.** Стохастическая политика задаёт вероятности действий и исследует среду без внешних эвристик вроде $\epsilon$-greedy.
3. **Прямая оптимизация цели.** Алгоритм максимизирует ожидаемую награду напрямую, тогда как Q-learning косвенно меняет политику через выбор $\arg\max$ и склонен к резким скачкам поведения.
4. **Простая базовая реализация.** REINFORCE не требует модели среды и функции ценности: достаточно градиента $\log \pi_\theta$ и возвратов эпизода.

**Недостатки:**

1. **Высокая дисперсия градиента.** Оценка по полным возвратам шумная, поэтому REINFORCE сходится медленнее и нестабильнее Actor-Critic с пошаговой временной разностью.
2. **Низкая эффективность выборки.** On-policy методы после каждого обновления требуют новых взаимодействий со средой, тогда как off-policy DQN переиспользует буфер опыта.
3. **Локальные оптимумы и чувствительность к шагу.** Градиентный подъём следует локальному направлению и может застрять в субоптимальной политике или схлопнуть энтропию при слишком большой скорости обучения.
4. **Трудное распределение награды.** При редкой отложенной награде возврат взвешивает все действия эпизода одинаково, и определить вклад конкретного шага сложнее, чем при пошаговом TD-обучении.

## Области применения

1. Управление роботами и дронами: политика выдаёт непрерывные моменты суставов или параметры траектории в реальном времени.
2. Рекомендательные системы: выбор следующего контента с наградой за долгосрочную вовлечённость и исследованием новых объектов.
3. Игровой ИИ: обучение стратегий в играх с большим пространством действий и неполной информацией, включая PPO и Actor-Critic.
4. Динамическое ценообразование и рекламные ставки: адаптация цены или ставки по истории показов и отложенной конверсии.
5. Дообучение языковых моделей по обратной связи (RLHF): PPO оптимизирует политику генерации по оценке качества ответа.

## Источники

- [Williams, R. J. Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning (1992)](https://doi.org/10.1007/BF00992696)
- [Sutton, R. S., McAllester, D., Singh, S., Mansour, Y. Policy Gradient Methods for Reinforcement Learning with Function Approximation (2000)](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)
- [Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. Proximal Policy Optimization Algorithms (2017)](https://arxiv.org/abs/1707.06347)
