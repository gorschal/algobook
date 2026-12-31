---
title: SAC-RND (Soft Actor-Critic with Random Network Distillation)
description: Гибридный алгоритм обучения с подкреплением, который добавляет к Soft Actor-Critic внутреннюю награду Random Network Distillation за посещение новых состояний.
date: 2026-12-30
tags:
  - "Машинное обучение"
  - "Обучение с подкреплением"
  - "Робототехника и автономные системы"
---

# SAC-RND (Soft Actor-Critic with Random Network Distillation)

Soft Actor-Critic (SAC) учит стохастическую политику в непрерывном пространстве действий, максимизируя награду и энтропию. Random Network Distillation (RND) даёт внутреннюю награду за состояния, которые обучаемая сеть пока не умеет предсказать по выходу замороженной случайной сети. SAC-RND объединяет оба механизма: SAC работает off-policy с replay buffer, а RND добавляет бонус за новизну, помогая находить сигнал в средах с разреженной внешней наградой. В отличие от связки RND с on-policy алгоритмом вроде PPO, здесь исследовательский бонус используется при обновлении SAC на переиспользованных переходах.

## Подробное описание

**Постановка задачи:**

- **Вход:** среда с состоянием $s_t$, непрерывным действием $a_t$, внешней наградой $r^{ext}_t$ и признаком завершения эпизода $d_t$; внешняя награда может быть нулевой на большей части шагов.
- **Выход:** стохастическая политика $\pi(a \mid s)$, которая максимизирует суммарную награду с учётом энтропии и бонуса за исследование.
- **Цель:** обучить агента достигать цели в среде с разреженной наградой, не теряя исследовательского сигнала после первых удачных действий.
- **Предположения:** действия непрерывны; есть буфер воспроизведения опыта; новизна состояния оценивается ошибкой предсказания фиксированной случайной сети; коэффициент $\beta$ балансирует внешнюю и внутреннюю награды.

**Ключевая идея:** SAC обновляет две Q-функции, целевую политику и температуру энтропии по переходам из replay buffer, а RND вычисляет ошибку между выходом замороженной случайной сети и её обучаемого предиктора. Пока состояние встречается редко, предиктор ошибается сильно, и внутренняя награда $r^{int}$ большая. После нескольких обновлений на посещённых состояниях ошибка падает, поэтому бонус автоматически смещает исследование в ещё не изученные области.

**Обоснование:** целевая сеть RND заморожена и задаёт случайное, но детерминированное отображение состояния. Если два состояния совпадают, ошибка предиктора на них одна и та же; если состояние новое и не встречалось при обучении предиктора, восстановить выход замороженной сети по доступным примерам сложно, и ошибка остаётся высокой. В SAC две Q-функции и их целевые копии уменьшают переоценку стоимости действий, а энтропийная поправка не даёт политике стать детерминированной раньше времени. Суммарная награда $r^{total}$ остаётся скалярной, поэтому RND встраивается в SAC без изменения архитектуры критика.

**Исторический контекст:** SAC предложен в 2018 году Туохой Хаарнойей с соавторами как off-policy алгоритм максимальной энтропии для непрерывных действий. RND появился в работе Юри Бурды с соавторами 2018 года и получил известность как простой способ исследования в средах с разреженной наградой. Комбинация SAC с RND применяется в задачах робототехники и игровых симуляторов, где внешняя награда редка, а действия непрерывны.

## Принцип работы

SAC-RND состоит из среды, агента SAC и модуля RND. На каждом шаге агент выбирает действие, среда возвращает следующее состояние и внешнюю награду, RND считает бонус за следующее состояние, а суммарная награда сохраняется в replay buffer. После накопления достаточного числа переходов предиктор RND и сети SAC обновляются на случайных батчах из буфера.

### Математическая формулировка

**1. Внутренняя награда RND.**

Модуль RND состоит из двух сетей с одинаковой архитектурой:

- **Целевая сеть** $f(s; \phi)$ — случайная сеть с замороженными параметрами $\phi$, которые не обновляются.
- **Предиктор** $\hat{f}(s; \theta)$ — обучаемая сеть с параметрами $\theta$, которая пытается воспроизвести выход целевой сети.

Внутренняя награда для состояния $s$ равна квадрату евклидовой нормы разности выходов:

$$
r^{int}(s) = \left\| \hat{f}(s; \theta) - f(s; \phi) \right\|_2^2
= \sum_{j=1}^{d} \left( \hat{f}_j(s; \theta) - f_j(s; \phi) \right)^2
$$

Где:

- $s$ — вектор состояния среды;
- $f(s; \phi)$ — выход целевой сети размерности $d$;
- $\hat{f}(s; \theta)$ — выход предиктора размерности $d$;
- $d$ — размерность выходного вектора RND.

Предиктор обучается минимизировать среднюю ошибку на батче посещённых состояний:

$$
L_{RND}(\theta) = \frac{1}{|B|} \sum_{s \in B} \left\| \hat{f}(s; \theta) - f(s; \phi) \right\|_2^2
$$

Где $B$ — батч состояний из replay buffer. Градиент течёт только по параметрам $\theta$; параметры $\phi$ остаются фиксированными.

**2. Суммарная награда.**

Внешняя награда среды складывается с внутренним бонусом:

$$
r^{total}_t = r^{ext}_t + \beta \, r^{int}(s_{t+1})
$$

Где:

- $r^{ext}_t$ — внешняя награда за переход $(s_t, a_t, s_{t+1})$;
- $r^{int}(s_{t+1})$ — бонус RND за следующее состояние;
- $\beta$ — коэффициент, задающий вес исследования относительно внешней задачи.

Внутренняя награда в демонстрационной реализации считается по $s_{t+1}$, чтобы агент получал бонус сразу за переход в новое состояние.

**3. Цель SAC.**

Политика SAC максимизирует ожидаемую сумму наград с энтропийной добавкой:

$$
J(\pi) = \mathbb{E}_{\tau \sim \pi} \left[ \sum_{t=0}^{T-1}
\left( r^{total}_t + \alpha \, \mathcal{H}\!\left(\pi(\cdot \mid s_t)\right) \right) \right]
$$

Где:

- $\tau = (s_0, a_0, s_1, a_1, \ldots)$ — траектория, порождённая политикой $\pi$;
- $\mathcal{H}(\pi(\cdot \mid s_t)) = -\mathbb{E}_{a \sim \pi(\cdot \mid s_t)}[\log \pi(a \mid s_t)]$ — энтропия политики в состоянии $s_t$;
- $\alpha$ — коэффициент температуры энтропии; в коде ниже он фиксирован, а в полной версии SAC может настраиваться автоматически.

Критик $Q_\theta$ обучается на цель, в которой используется мягкое минимальное значение двух сетей и энтропийная поправка:

$$
y_t = r^{total}_t + \gamma (1 - d_t) \left(
\min_{j=1,2} Q_{\bar{\theta}_j}(s_{t+1}, a')
- \alpha \log \pi_\psi(a' \mid s_{t+1})
\right)
$$

$$
L_{Q_j}(\theta_j) = \mathbb{E}_{(s_t, a_t, r^{total}_t, s_{t+1}, d_t) \sim D}
\left[ \left( Q_{\theta_j}(s_t, a_t) - y_t \right)^2 \right]
$$

Где:

- $a' \sim \pi_\psi(\cdot \mid s_{t+1})$ — действие, выбранное текущей политикой в следующем состоянии;
- $d_t \in \{0, 1\}$ — признак завершения эпизода;
- $\gamma$ — коэффициент дисконтирования;
- $\bar{\theta}_j$ — параметры целевой сети критика, обновляемой по правилу Поляка:
  $\bar{\theta}_j \leftarrow \tau \theta_j + (1 - \tau) \bar{\theta}_j$;
- $D$ — replay buffer.

Политика в параметризации Гаусса выбирает действие через репараметризацию:

$$
a = \mu_\psi(s) + \sigma_\psi \odot \epsilon,
\qquad \epsilon \sim \mathcal{N}(0, I)
$$

и минимизирует:

$$
L_\pi(\psi) = \mathbb{E}_{s \sim D}
\left[ \alpha \log \pi_\psi(a \mid s) - \min_{j=1,2} Q_{\theta_j}(s, a) \right]
$$

Где:

- $\mu_\psi(s)$ — предсказанное среднее политики;
- $\sigma_\psi$ — стандартное отклонение, положительность которого обеспечивается экспонентой $\log \sigma_\psi$;
- $\odot$ — поэлементное произведение.

### Блок-схема процесса

```mermaid
flowchart TD
    Start(["Начало эпизода"]) --> GetState["Получить состояние s_t"]
    GetState --> SelectAction["SAC: выбрать действие a_t ~ pi"]
    SelectAction --> EnvStep["Шаг среды: s_{t+1}, r_ext"]
    EnvStep --> RND["RND: ошибка на s_{t+1}"]
    RND --> Total["r_total = r_ext + beta * r_int"]
    Total --> Buffer["Сохранить переход в replay buffer"]
    Buffer --> Check{"В буфере достаточно данных?"}
    Check -->|Нет| Done{"Эпизод завершён?"}
    Check -->|Да| UpdateRND["Обновить предиктор RND на батче"]
    UpdateRND --> UpdateSAC["Обновить критика и актора SAC"]
    UpdateSAC --> Done
    Done -->|Нет| GetState
    Done -->|Да| End(["Конец эпизода"])
```

### Пример выполнения

В демонстрации из раздела реализации используется среда `SparsePointEnv`: точка с состоянием $(x, v)$ начинает в $(0, 0)$, действие $a \in [-1, 1]$ меняет скорость по формуле $v' = 0.9v + 0.1a$, а затем координата обновляется как $x' = x + 0.1v'$. Внешняя награда равна $1$, только если $|x' - 0.5| < 0.1$; во всех остальных случаях она равна нулю. Эпизод длится 30 шагов.

Параметры запуска: $\alpha = 0.05$, $\gamma = 0.95$, $\tau = 0.05$, шаг обучения SAC $0.02$, шаг обучения RND $0.05$, $\beta = 0.05$, батч из 64 переходов после заполнения буфера, 15 эпизодов.

1. В первом переходе первого эпизода состояние равно $s_0 = (0, 0)$. Политика ещё не обучена, поэтому $\mu = 0$, $\sigma = 1$, и с фиксированным seed выбирается действие $a_0 = 0.1257$. Среда возвращает $s_1 = (0.00126, 0.01257)$ и $r^{ext}_0 = 0$. Ошибка RND на этом состоянии даёт $r^{int}(s_1) = 0.00201$, поэтому $r^{total}_0 = 0 + 0.05 \cdot 0.00201 = 0.000101$.
2. После того как в буфере накопится 64 перехода, на каждом шаге выбирается случайный батч из 64 записей. Предиктор RND уменьшает ошибку на состояниях из буфера, а SAC обновляет оба критика, их целевые копии и гауссову политику по суммарной награде.
3. За 15 эпизодов суммарная внешняя награда составила 12.0, то есть в среднем 0.800 за эпизод. Это небольшая величина, поскольку демонстрация проверяет прежде всего работоспособность связки SAC и RND на простой модели, а не максимизирует качество на игрушечной среде.
4. Средняя сумма внутренней награды за эпизод падает с 27.207 на первых трёх эпизодах до 6.933 на последних трёх. Предиктор постепенно запоминает посещённые состояния, и бонус за них уменьшается.
5. После обучения средняя ошибка RND на 64 состояниях из буфера равна 0.0691, а на 64 новых состояниях, сгенерированных из $\mathcal{N}(0, I)$, — 5.0746. Разница примерно в 73 раза показывает, что RND различает знакомые и новые состояния.

## Пример реализации на Python

Код использует только `numpy`: матричные операции достаточно наглядны для демонстрации градиентов RND и SAC без фреймворка автоматического дифференцирования. Непрерывная политика здесь одномерная и гауссова, а Q-функции линейны по признакам состояния и действия; это упрощает вычисления, но сохраняет все основные компоненты SAC-RND: две Q-сети, целевые сети, энтропийную поправку, replay buffer и предиктор RND.

```python
import numpy as np


class RNDModule:
    """Линейная версия Random Network Distillation."""

    def __init__(self, state_dim: int, output_dim: int = 8, lr: float = 0.05, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.target = rng.normal(0.0, 1.0, (output_dim, state_dim))
        self.predictor = rng.normal(0.0, 1.0, (output_dim, state_dim))
        self.lr = lr

    def intrinsic_reward(self, states: np.ndarray) -> np.ndarray:
        """Квадрат евклидовой нормы разности выходов сетей для каждого состояния."""
        diff = states @ (self.predictor - self.target).T
        return np.sum(diff ** 2, axis=1)

    def update(self, states: np.ndarray) -> float:
        diff = states @ (self.predictor - self.target).T
        loss = float(np.mean(np.sum(diff ** 2, axis=1)))
        grad = (2.0 / len(states)) * diff.T @ states
        self.predictor -= self.lr * grad
        return loss


class SACAgent:
    """Упрощённый SAC: гауссова политика и две линейные Q-функции."""

    def __init__(self, state_dim: int, action_dim: int = 1, alpha: float = 0.05,
                 gamma: float = 0.95, tau: float = 0.05, lr: float = 0.05, seed: int = 0):
        if action_dim != 1:
            raise ValueError("Демонстрация поддерживает одно непрерывное действие")
        rng = np.random.default_rng(seed)
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.lr = lr

        self.w_mu = rng.normal(0.0, 0.1, (action_dim, state_dim))
        self.b_mu = np.zeros(action_dim)
        self.log_std = np.zeros(action_dim)

        n_features = 1 + state_dim + action_dim + state_dim * action_dim + action_dim
        self.w_q1 = rng.normal(0.0, 0.1, n_features)
        self.w_q2 = rng.normal(0.0, 0.1, n_features)
        self.w_q1_target = self.w_q1.copy()
        self.w_q2_target = self.w_q2.copy()

    def _features(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        batch = len(states)
        return np.concatenate([
            np.ones((batch, 1)),
            states,
            actions,
            states * actions,
            actions ** 2,
        ], axis=1)

    def _q_value(self, weights: np.ndarray, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return self._features(states, actions) @ weights

    def _q_action_grad(self, weights: np.ndarray, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        # Q(s, a) = w0 + w_s * s + w_a * a + w_sa * (s * a) + w_aa * a^2
        state_action_start = 1 + self.state_dim + self.action_dim
        w_state_action = weights[state_action_start: state_action_start + self.state_dim]
        w_action = weights[1 + self.state_dim]
        w_action2 = weights[-1]
        grad = w_action + states @ w_state_action + 2.0 * w_action2 * actions[:, 0]
        return grad.reshape(-1, 1)

    def sample_action(self, states: np.ndarray, rng: np.random.Generator):
        mu = states @ self.w_mu.T + self.b_mu
        std = np.exp(np.clip(self.log_std, -3.0, 1.0))
        eps = rng.normal(0.0, 1.0, mu.shape)
        actions = mu + std * eps
        log_prob = (-0.5 * np.sum(eps ** 2, axis=1)
                    - np.sum(np.log(std))
                    - 0.5 * self.action_dim * np.log(2.0 * np.pi))
        return actions, mu, eps, std, log_prob

    def update(self, batch, rng: np.random.Generator) -> None:
        states, actions, rewards, next_states, dones = batch

        # Сначала обновляем критиков по мягкой цели с энтропийной поправкой
        next_actions, _, _, _, next_log_prob = self.sample_action(next_states, rng)
        next_q = np.minimum(
            self._q_value(self.w_q1_target, next_states, next_actions),
            self._q_value(self.w_q2_target, next_states, next_actions),
        )
        targets = rewards + self.gamma * (1.0 - dones) * (next_q - self.alpha * next_log_prob)
        features = self._features(states, actions)
        for weights in (self.w_q1, self.w_q2):
            pred = features @ weights
            grad = 2.0 * features.T @ (pred - targets) / len(states)
            weights -= self.lr * grad
        for target, source in ((self.w_q1_target, self.w_q1), (self.w_q2_target, self.w_q2)):
            target += self.tau * (source - target)

        # Актор обновляется через репараметризацию: a = mu(s) + sigma * eps
        actions_new, mu, eps, std, _ = self.sample_action(states, rng)
        q1 = self._q_value(self.w_q1, states, actions_new)
        q2 = self._q_value(self.w_q2, states, actions_new)
        use_q1 = (q1 <= q2).reshape(-1, 1)
        grad_q = np.where(
            use_q1,
            self._q_action_grad(self.w_q1, states, actions_new),
            self._q_action_grad(self.w_q2, states, actions_new),
        )
        grad_mu = -grad_q
        grad_log_std = -grad_q * std * eps - self.alpha
        self.w_mu -= self.lr * (grad_mu.T @ states) / len(states)
        self.b_mu -= self.lr * np.mean(grad_mu, axis=0)
        self.log_std = np.clip(
            self.log_std - self.lr * np.mean(grad_log_std, axis=0),
            -3.0,
            1.0,
        )


class SparsePointEnv:
    """Точечная масса с разреженной наградой за попадание в окрестность цели."""

    def __init__(self, target: float = 0.5, window: float = 0.1, max_steps: int = 30):
        self.target = target
        self.window = window
        self.max_steps = max_steps
        self.state = np.zeros(2)
        self.step_count = 0

    def reset(self) -> np.ndarray:
        self.state = np.array([0.0, 0.0])
        self.step_count = 0
        return self.state.copy()

    def step(self, action: float):
        a = float(np.clip(action, -1.0, 1.0))
        v = 0.9 * self.state[1] + 0.1 * a
        x = self.state[0] + 0.1 * v
        self.state = np.array([x, v])
        self.step_count += 1
        reward = 1.0 if abs(x - self.target) < self.window else 0.0
        done = self.step_count >= self.max_steps
        return self.state.copy(), reward, done


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    env = SparsePointEnv()
    rnd = RNDModule(state_dim=2, output_dim=8, lr=0.05, seed=1)
    agent = SACAgent(state_dim=2, action_dim=1, alpha=0.05, lr=0.02, seed=2)

    beta = 0.05
    capacity = 5000
    buffer_states = np.zeros((capacity, 2))
    buffer_actions = np.zeros((capacity, 1))
    buffer_rewards = np.zeros(capacity)
    buffer_next_states = np.zeros((capacity, 2))
    buffer_dones = np.zeros(capacity)
    size = 0
    cursor = 0

    episodes = 15
    total_ext = []
    total_int = []
    for _ in range(episodes):
        state = env.reset()
        ep_ext = 0.0
        ep_int = 0.0
        for _ in range(env.max_steps):
            action, *_ = agent.sample_action(state[None, :], rng)
            next_state, ext_reward, done = env.step(action[0, 0])
            int_reward = rnd.intrinsic_reward(next_state[None, :])[0]
            total_reward = ext_reward + beta * int_reward

            buffer_states[cursor] = state
            buffer_actions[cursor] = action[0]
            buffer_rewards[cursor] = total_reward
            buffer_next_states[cursor] = next_state
            buffer_dones[cursor] = float(done)
            cursor = (cursor + 1) % capacity
            size = min(size + 1, capacity)

            ep_ext += ext_reward
            ep_int += int_reward
            state = next_state

            if size >= 64:
                idx = rng.integers(0, size, size=64)
                rnd.update(buffer_states[idx])
                batch = (
                    buffer_states[idx],
                    buffer_actions[idx],
                    buffer_rewards[idx],
                    buffer_next_states[idx],
                    buffer_dones[idx],
                )
                agent.update(batch, rng)

            if done:
                break
        total_ext.append(ep_ext)
        total_int.append(ep_int)

    known = buffer_states[:64]
    fresh = rng.normal(0.0, 1.0, size=(64, 2))
    print(f"Эпизодов: {episodes}, суммарная внешняя награда: {sum(total_ext):.1f}")
    print(f"Средняя внешняя награда за эпизод: {np.mean(total_ext):.3f}")
    print(f"Средняя сумма r_int за эпизод: старт {np.mean(total_int[:3]):.3f}, "
          f"конец {np.mean(total_int[-3:]):.3f}")
    print(f"RND на 64 состояниях из буфера: {rnd.intrinsic_reward(known).mean():.4f}")
    print(f"RND на 64 новых состояниях: {rnd.intrinsic_reward(fresh).mean():.4f}")
```

## Достоинства и недостатки

**Достоинства:**

1. **Исследование при разреженной награде** — RND даёт ненулевой сигнал до первого попадания в цель, тогда как SAC без бонуса обновляется почти по нулевым наградам и может не найти полезную траекторию.
2. **Off-policy эффективность** — в отличие от RND с on-policy алгоритмом вроде PPO, SAC хранит переходы в replay buffer и учится на них многократно, поэтому один и тот же опыт используется для обновления политики и критиков.
3. **Стохастическая политика и энтропия** — SAC не схлопывается в детерминированное действие слишком рано, что помогает не застрять в локальном исследовании; RND усиливает это, поощряя переходы в новые состояния.
4. **Работа с непрерывными состояниями без таблицы** — RND оценивает новизну через ошибку сети, а не через счётчик посещений, поэтому не требует дискретизации пространства состояний.

**Недостатки:**

1. **Дополнительная модель и гиперпараметры** — предиктор RND требует обучения и памяти; нужно выбирать размерность выхода, скорость обучения и коэффициент $\beta$.
2. **Чувствительность к $\beta$** — слишком большой бонус заставляет агента гоняться за новизной и шумом вместо внешней награды, а слишком маленький не помогает в среде с разреженной наградой.
3. **Проблема шумных сред** — в стохастических средах RND может считать случайный шум новизной и получать высокую внутреннюю награду за непредсказуемость, а не за полезное исследование.
4. **Нестационарная внутренняя награда** — предиктор меняется во время обучения, и масштаб $r^{int}$ падает; это может рассинхронизировать критики и политику при совместном обучении с SAC.

## Области применения

1. Робототехника и автономные системы: обучение манипуляторов и мобильных роботов достижению цели по разреженной награде — толчку, захвату объекта или навигации в незнакомой среде.
2. Игровая разработка: обучение NPC и персонажей сложному поведению в открытых мирах, где награда выдаётся за редкие события или достижения.
3. Машинное обучение и рекомендательные системы: исследование действий в симуляторах пользователей при редкой обратной связи, например подбор последовательности рекомендаций до клика.
4. Научные вычисления и физическое моделирование: поиск конфигураций молекул, материалов или параметров симулятора, где целевая метрика вычисляется редко и дорого.

## Источники

1. [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://arxiv.org/abs/1801.01290) — T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. ICML, 2018.
2. [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905) — T. Haarnoja, A. Zhou, K. Hartikainen, G. Tucker, S. Ha, J. Tan, V. Kumar, H. Zhu, A. Gupta, P. Abbeel, S. Levine, 2018.
3. [Exploration by Random Network Distillation](https://arxiv.org/abs/1810.12894) — Y. Burda, H. Edwards, A. Storkey, O. Klimov. ICLR, 2019.
