---
title: "Трансформерные рекомендации: BERT4Rec и SASRec"
description: "Алгоритмы последовательных рекомендаций на основе Transformer: SASRec с причинным вниманием предсказывает следующий товар, BERT4Rec с двунаправленным вниманием восстанавливает замаскированные."
date: 2026-12-28
tags:
  - Рекомендательные системы
  - Машинное обучение
---

# Transformer-based рекомендации: BERT4Rec и SASRec

BERT4Rec и SASRec — два трансформерных алгоритма для последовательных рекомендаций, которые предсказывают следующий товар по истории взаимодействий пользователя. SASRec использует причинное (однонаправленное) внимание и предсказывает следующий элемент слева направо; BERT4Rec применяет двунаправленное внимание и обучается восстанавливать случайно замаскированные элементы последовательности . Оба превосходят матричную факторизацию и рекуррентные сети на бенчмарках, но различаются компромиссом между качеством и вычислительной стоимостью.

## Подробное описание

**Постановка задачи.**

- **Вход:** последовательность взаимодействий пользователя с товарами $S = (i_1, i_2, \dots, i_n)$, упорядоченная по времени. Взаимодействия неявные (клики, просмотры, покупки).
- **Выход:** ранжированный список товаров-кандидатов для следующего взаимодействия.
- **Цель:** максимизировать вероятность того, что истинный следующий товар окажется в верхней части списка (Hit Rate@K, NDCG@K).
- **Предположения:** порядок взаимодействий несёт информацию о динамике предпочтений; история ограничена фиксированной длиной $L$ (обычно 50–200).

**Ключевая идея.** Оба алгоритма заимствуют архитектуру Transformer из обработки языка, где последовательность товаров рассматривается как «предложение», а товары — как «токены». SASRec обучается предсказывать следующий товар, используя только левый контекст, что соответствует реальному сценарию инференса. BERT4Rec обучается восстанавливать пропущенные товары, используя оба контекста, что даёт более богатые представления, но создаёт разрыв между обучением и инференсом .

**Обоснование корректности.** SASRec сохраняет причинность: при предсказании позиции $t$ модель не видит позиции $> t$, поэтому обучение соответствует инференсу. BERT4Rec на обучении видит будущие элементы, но при инференсе маскирует позицию запроса и использует двунаправленный контекст; это допустимо, поскольку целевой товар ещё не известен.

**Исторический контекст.** SASRec предложен Kang и McAuley в 2018 году как замена RNN для последовательных рекомендаций . BERT4Rec появился в 2019 году (Sun et al.) и адаптировал идею BERT с Cloze-задачей к рекомендациям . Воспроизводимость BERT4Rec оказалась проблемной: Petrov и Macdonald показали, что оригинальные результаты достигаются только при обучении в 30 раз дольше стандартной конфигурации .

## Принцип работы

### Математическая формулировка

Для последовательности $S = (i_1, \dots, i_n)$ эмбеддинг каждого товара $i_t$ получается как сумма item-эмбеддинга и позиционного эмбеддинга:

$$
e_t = E_{i_t} + P_t
$$

где $E_{i_t} \in \mathbb{R}^d$ — обучаемый вектор товара, $P_t \in \mathbb{R}^d$ — позиционный вектор.

**SASRec** применяет причинное self-attention: для позиции $t$ используются только ключи и значения позиций $\le t$. Выход $h_t$ агрегирует информацию о прошлых товарах и используется для скоринга кандидатов:

$$
\hat{y}_t = h_t^\top E_{j}
$$

где $j$ — товар-кандидат. Обучение — бинарная кросс-энтропия: истинный следующий товар противопоставляется случайно выбранному негативному .

**BERT4Rec** применяет двунаправленное self-attention без причинной маски. На обучении случайная доля товаров заменяется на токен `[mask]`, и модель предсказывает исходные товары по обоим контекстам (Cloze task) :

$$
\mathcal{L} = -\sum_{t \in \text{masked}} \log P(i_t \mid S_{\setminus t})
$$

При инференсе в конец последовательности добавляется `[mask]`, и модель предсказывает товар на этой позиции.

### Схема работы

```mermaid
flowchart TD
    A["История: i1, i2, i3, i4"] --> B{"Выбор архитектуры"}
    B -->|SASRec| C["Причинная маска: позиция t видит только позиции <= t"]
    B -->|BERT4Rec| D["Двунаправленное внимание: все позиции видят все"]
    C --> E["Предсказание следующего товара"]
    D --> F["Маскирование случайных позиций"]
    F --> G["Восстановление замаскированных товаров"]
    E --> H["Ранжирование кандидатов"]
    G --> I["Инференс: маска в конце -> предсказание"]
```

### Пример выполнения

Возьмём последовательность из четырёх товаров: `[A, B, C, D]`. Целевой следующий товар — `E`.

**SASRec (причинное внимание):**

1. Позиция 1 (`A`) видит только `A`.
2. Позиция 2 (`B`) видит `A, B`.
3. Позиция 3 (`C`) видит `A, B, C`.
4. Позиция 4 (`D`) видит `A, B, C, D`.
5. Выход позиции 4 используется для скоринга кандидатов; `E` должен получить наивысший скор.

**BERT4Rec (Cloze-задача):**

1. Случайно маскируем позицию 3: `[A, B, [MASK], D]`.
2. Модель видит `A, B` слева и `D` справа.
3. Предсказывает `C` на позиции маски.
4. На инференсе: `[A, B, C, D, [MASK]]` → модель предсказывает `E`.

### Сложность

Обе модели имеют сложность self-attention $O(L^2 d)$ на последовательность, где $L$ — длина истории, $d$ — размерность эмбеддинга. SASRec обрабатывает последовательность за один параллельный проход; BERT4Rec требует больше эпох обучения для сходимости . По данным сравнительного исследования, SASRec обучается за 15 минут и использует 520 МБ памяти, BERT4Rec — за 20 минут и 670 МБ при сопоставимых настройках .

## Пример реализации на Python

```python
import math
import random
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SASRecBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        # Причинная маска: позиция t не видит позиции > t
        attn_out, _ = self.attn(x, x, x, attn_mask=causal_mask, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class SASRec(nn.Module):
    def __init__(self, n_items: int, d_model: int = 64, n_heads: int = 2,
                 n_layers: int = 2, max_len: int = 50, dropout: float = 0.1):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([SASRecBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (batch, L), 0 — padding
        B, L = seq.shape
        positions = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(seq) + self.pos_emb(positions)
        x = self.dropout(x)

        # Причинная маска: True означает "запрещено смотреть"
        causal_mask = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), diagonal=1)
        for block in self.blocks:
            x = block(x, causal_mask)

        # Скоринг всех товаров каталога через скалярное произведение с item-эмбеддингами
        logits = x @ self.item_emb.weight.T  # (B, L, n_items+1)
        return logits


class BERT4Rec(nn.Module):
    def __init__(self, n_items: int, d_model: int = 64, n_heads: int = 2,
                 n_layers: int = 2, max_len: int = 50, dropout: float = 0.1):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 2, d_model, padding_idx=0)  # +1 для [MASK]
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([SASRecBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.mask_token_id = n_items + 1

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        B, L = seq.shape
        positions = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(seq) + self.pos_emb(positions)
        x = self.dropout(x)
        # Двунаправленное внимание: маски нет
        for block in self.blocks:
            x = block(x, None)
        return x @ self.item_emb.weight.T


def train_sasrec(model: SASRec, sequences: List[List[int]], n_items: int,
                 epochs: int = 30, lr: float = 1e-3) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        random.shuffle(sequences)
        for seq in sequences:
            # Вход: seq[:-1], цель: seq[1:]
            x = torch.tensor([seq[:-1]], dtype=torch.long)
            y = torch.tensor([seq[1:]], dtype=torch.long)
            logits = model(x)  # (1, L-1, n_items+1)
            loss = F.cross_entropy(logits.reshape(-1, n_items + 1), y.reshape(-1), ignore_index=0)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_bert4rec(model: BERT4Rec, sequences: List[List[int]], n_items: int,
                   epochs: int = 50, lr: float = 1e-3, mask_prob: float = 0.2) -> None:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        random.shuffle(sequences)
        for seq in sequences:
            masked = seq.copy()
            targets = [-1] * len(seq)
            for i in range(len(seq)):
                if random.random() < mask_prob:
                    targets[i] = seq[i]
                    masked[i] = model.mask_token_id
            if all(t == -1 for t in targets):
                continue
            x = torch.tensor([masked], dtype=torch.long)
            y = torch.tensor([targets], dtype=torch.long)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, n_items + 2), y.reshape(-1), ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    # Синтетический каталог из 20 товаров и 5 пользовательских последовательностей
    n_items = 20
    sequences = [
        [1, 3, 5, 7, 9],
        [2, 4, 6, 8, 10],
        [1, 2, 3, 4, 5],
        [10, 8, 6, 4, 2],
        [3, 6, 9, 12, 15],
    ]

    sasrec = SASRec(n_items=n_items, d_model=32, n_heads=2, n_layers=2, max_len=10)
    train_sasrec(sasrec, sequences, n_items, epochs=20)

    bert4rec = BERT4Rec(n_items=n_items, d_model=32, n_heads=2, n_layers=2, max_len=10)
    train_bert4rec(bert4rec, sequences, n_items, epochs=40)

    # Инференс SASRec: последний товар последовательности [1, 3, 5, 7]
    sasrec.eval()
    with torch.no_grad():
        x = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)
        logits = sasrec(x)[:, -1, :]  # выход последней позиции
        top5 = torch.topk(logits, 5).indices[0].tolist()
    print("SASRec top-5 для [1,3,5,7]:", top5)

    # Инференс BERT4Rec: маска в конце последовательности [1, 3, 5, 7, MASK]
    bert4rec.eval()
    with torch.no_grad():
        x = torch.tensor([[1, 3, 5, 7, bert4rec.mask_token_id]], dtype=torch.long)
        logits = bert4rec(x)[:, -1, :]
        top5 = torch.topk(logits, 5).indices[0].tolist()
    print("BERT4Rec top-5 для [1,3,5,7]:", top5)
```

## Достоинства и недостатки

**Достоинства SASRec:**

- Обучение и инференс согласованы: модель всегда предсказывает следующий товар по левому контексту, без разрыва между режимами.
- Вычислительно эффективнее BERT4Rec: по данным сравнительного исследования, обучение занимает 15 минут против 20, память — 520 МБ против 670 МБ .
- Параллельная обработка последовательности вместо рекуррентного прохода: в 11 раз быстрее Caser и в 18 раз быстрее GRU4Rec+ на эпоху .

**Недостатки SASRec:**

- Причинная маска ограничивает представления: позиция $t$ не использует информацию о будущих элементах, хотя в реальных последовательностях контекст может быть полезен.
- На плотных датасетах уступает BERT4Rec по Hit Rate и NDCG: 58.3% и 42.6% против 65.7% и 48.9% .

**Достоинства BERT4Rec:**

- Двунаправленное внимание даёт более богатые представления: модель видит оба контекста при восстановлении замаскированного товара .
- Cloze-задача генерирует больше обучающих сигналов: каждая позиция может быть замаскирована и предсказана, тогда как SASRec использует только переходы «следующий товар» .
- Превосходит SASRec по метрикам ранжирования на бенчмарках: Hit Rate@10 65.7% против 58.3%, NDCG@10 48.9% против 42.6% .

**Недостатки BERT4Rec:**

- Разрыв между обучением и инференсом: на обучении модель видит будущие элементы, на инференсе — только прошлое и маску в конце.
- Требует значительно большего времени обучения для достижения заявленных результатов: воспроизведение оригинальных результатов возможно при обучении до 30 раз дольше стандартной конфигурации .
- Чувствителен к длине входной последовательности: в разреженных данных длинные последовательности улучшают результат, но требуют больше ресурсов .

## Области применения

1. **Электронная коммерция:** предсказание следующего товара для добавления в корзину по истории просмотров и покупок. BERT4Rec показывает более высокий Conversion Rate на Retailrocket и Instacart (21.2% и 23.1% против 20.5% и 22.5% у SASRec) .
2. **Стриминговые сервисы:** рекомендация следующего фильма или трека по последовательности просмотров; SASRec предпочтителен при жёстких ограничениях на задержку инференса.
3. **Маркетинговые кампании:** персонализация предложений по кликам и поисковым запросам; BERT4Rec даёт более высокий NDCG@10 (48.9% против 42.6%) .
4. **Сессионные рекомендации для анонимных пользователей:** обе модели работают с короткими сессиями без профиля пользователя, используя только текущую последовательность.
5. **Новостные ленты:** предсказание следующей статьи по истории чтения; причинная архитектура SASRec соответствует естественному порядку потребления контента.

## Источники

- [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690) — оригинальная статья, Sun et al., 2019.
- [Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781) — оригинальная статья SASRec, Kang & McAuley, ICDM 2018.
- [A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation](https://arxiv.org/abs/2207.07483) — Petrov & Macdonald, RecSys 2022, анализ воспроизводимости.
