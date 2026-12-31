---
title: Merkle Patricia Trie (MPT)
description: Детерминированное дерево ключ-значение с хеш-ссылками, которое хранит состояние Ethereum и позволяет проверять наличие ключа по корневому хешу.
date: 2026-12-29
tags:
  - "Аналитика данных и базы данных"
  - "Кибербезопасность и криптография"
  - "Блокчейн и децентрализованные системы"
---

# Merkle Patricia Trie (MPT)

Merkle Patricia Trie (MPT) — детерминированная структура данных «ключ-значение», объединяющая сжатое префиксное дерево (Patricia trie) и хеш-дерево Меркла. Она поддерживает поиск и обновление за число шагов, пропорциональное длине ключа, а корневой хеш однозначно фиксирует всё содержимое. В отличие от обычного дерева Меркла, MPT не требует сортировать ключи и работает с разреженным пространством произвольных байтовых ключей.

## Подробное описание

### Постановка задачи

- **Вход:** пары «ключ — значение» с ключами и значениями в виде байтовых строк; операции `get(key)`, `put(key, value)` и корневой хеш состояния.
- **Выход:** значение по ключу или признак отсутствия, а также корневой хеш, зависящий от всех пар.
- **Цель:** обновлять и читать данные за $O(k)$, где $k$ — длина ключа в нибблах, и давать компактные доказательства включения или отсутствия ключа относительно корня.
- **Предположения:** используется стойкая к коллизиям хеш-функция; в Ethereum это Keccak-256, а в учебном примере ниже — SHA3-256 из стандартной библиотеки.

### Ключевая идея

Ключ разбивается на нибблы — полубайты со значениями от 0 до 15. Каждый ниббл задаёт ветвь в дереве с ветвлением до 16, поэтому глубина ограничена длиной ключа, а не числом записей.

Чтобы не создавать узел на каждый символ ключа, используются три типа узлов:

- **Leaf** хранит оставшийся суффикс ключа и значение.
- **Extension** хранит общий префикс пути и ссылку на следующий узел.
- **Branch** хранит 16 ссылок по нибблам и отдельное поле значения для ключа, который заканчивается прямо в этом узле.

Ссылки между узлами заменены хешами их сериализованного содержимого. Из-за этого структура иммутабельна: операция записи создаёт новые узлы только вдоль изменённого пути, а старый корень продолжает ссылаться на прежнюю версию дерева.

### Обоснование корректности

Инвариант дерева: для каждого узла хеш равен $H(\text{encode}(N))$, а путь от корня до значения совпадает с последовательностью нибблов ключа. При поиске алгоритм на каждом шаге сравнивает оставшийся путь с `path` узла Leaf или Extension либо выбирает ветвь Branch по очередному нибблу. Поэтому ключ находится тогда и только тогда, когда он был вставлен с тем же значением.

Любое изменение значения меняет содержимое листа, а значит и хеши всех узлов на пути к корню. Совпадение корневых хешей двух версий означает совпадение их сериализованных деревьев с точностью до стойкости хеш-функции. Сложность одной операции — $O(k)$ узлов и хеширований; память при обновлениях растёт за счёт сохранения старых узлов.

### Модель угроз

MPT защищает от подмены данных недоверенным узлом сети или сервером-доказательством. Проверяющий получает доверенный корневой хеш и пересчитывает хеши вдоль пути; подменить лист, пропустить ветвь или выдать отсутствующий ключ за существующий без коллизии хеш-функции нельзя.

Схема не защищает сам корневой хеш: он должен прийти по доверенному каналу, например из подписанного заголовка блока. Она также не гарантирует доступность узлов и не обнаруживает ошибки реализации, если проверяющий использует неверную сериализацию.

### Исторический контекст

Сжатое префиксное дерево описал Дональд Моррисон в 1968 году для поиска по строкам с общими префиксами. Ральф Меркл в 1979 году предложил хешировать узлы дерева для компактных доказательств. В 2014 году Гэвин Вуд объединил обе идеи в спецификации Ethereum, где MPT хранит состояние аккаунтов и контрактов.

## Основные принципы

### Математическая формулировка

Пусть узел $N$ — один из типов Leaf, Extension или Branch. Его хеш определяется рекурсивно:

$$
H(N) = \text{Keccak256}(\text{RLP}(N))
$$

где:

- $\text{RLP}(N)$ — байтовая сериализация узла по схеме Recursive Length Prefix;
- $H(N)$ — 32-байтовый хеш, которым узел адресуется в хранилище.

Для узла Branch с дочерними ссылками $c_0, \dots, c_{15}$ и значением $v$:

$$
H(\text{Branch}) = H\big(c_0 \Vert c_1 \Vert \dots \Vert c_{15} \Vert v\big)
$$

где $c_i$ — хеш дочернего узла для ниббла $i$ или пустая строка, а $v$ — значение для ключа, заканчивающегося в этой ветви. В Ethereum узел, чьё RLP-представление короче 32 байт, встраивается в родителя целиком, а не заменяется хешем; учебный пример ниже для единообразия хеширует каждый узел.

### Структура узлов

```mermaid
classDiagram
    class Node {
        +type: NodeType
        +hash: str
    }

    class Leaf {
        +path: list[int]
        +value: str
    }

    class Extension {
        +path: list[int]
        +next: str
    }

    class Branch {
        +children: list[16]
        +value: str or None
    }

    Node <|-- Leaf
    Node <|-- Extension
    Node <|-- Branch
    Extension --> Node : hash reference
    Branch --> Node : hash references
```

### Пример выполнения

Вставим в пустое дерево четыре пары; ключи представим нибблами: `do` → `[6,4,6,15]`, `dog` → `[6,4,6,15,6,7]`, `doge` → `[6,4,6,15,6,7,6,5]`, `horse` → `[6,8,6,15,7,2,7,3,6,5]`.

1. `do → verb`: создаётся один Leaf с путём `[6,4,6,15]`.
2. `dog → puppy`: общий префикс ключей `[6,4,6,15]` совпадает с путём листа, поэтому лист превращается в Branch `B1` со значением `verb` и Extension с префиксом `[6,4,6,15]` перед ним. Новая ветвь `B1.children[6]` указывает на Leaf `[7] → puppy`.
3. `doge → coin`: Extension `[6,4,6,15]` пропускается, `B1` выбирает ветвь `6`, после чего Leaf `[7] → puppy` делится на Extension `[7]` и Branch `B2` со значением `puppy` и дочерним Leaf `[5] → coin` в слоте `6`.
4. `horse → stallion`: корневой Extension `[6,4,6,15]` делится по общему префиксу `[6]`. Создаётся Branch `B0`: слот `4` ведёт в Extension `[6,15]` к прежнему поддереву, слот `8` — в Leaf `[6,15,7,2,7,3,6,5] → stallion`, а перед `B0` остаётся Extension `[6]`.

Итоговое дерево: `Extension([6]) → B0`, где `B0.children[4]` указывает на `Extension([6,15]) → B1`, а `B1.value = verb`, `B1.children[6] = Extension([7]) → B2`, `B2.value = puppy`, `B2.children[6] = Leaf([5], coin)`. Запрос `get("doge")` проходит `[6]`, ветвь `4`, `[6,15]`, ветвь `6`, `[7]`, ветвь `6` и попадает в Leaf с путём `[5]`, возвращая `coin`.

## Пример реализации на Python

Пример использует только стандартную библиотеку. Вместо RLP узлы сериализуются в канонический JSON, а вместо Keccak-256 применяется SHA3-256, чтобы показать структуру ссылок и обновление корня без внешних зависимостей.

```python
import hashlib
import json
from typing import Dict, List, Optional, Tuple


def bytes_to_nibbles(data: bytes) -> List[int]:
    nibbles: List[int] = []
    for byte in data:
        nibbles.append(byte >> 4)
        nibbles.append(byte & 0x0F)
    return nibbles


class MerklePatriciaTrie:
    def __init__(self) -> None:
        self.storage: Dict[str, bytes] = {}
        self.root_hash: Optional[str] = None

    @staticmethod
    def _hash(encoded: bytes) -> str:
        # В Ethereum здесь Keccak-256; SHA3-256 из stdlib имеет тот же интерфейс, но другой результат.
        return hashlib.sha3_256(encoded).hexdigest()

    def _store(self, node: dict) -> str:
        # Канонический JSON заменяет RLP, чтобы пример не содержал отдельного кодера.
        encoded = json.dumps(node, sort_keys=True, separators=(",", ":")).encode("utf-8")
        node_hash = self._hash(encoded)
        self.storage[node_hash] = encoded
        return node_hash

    def _load(self, node_hash: str) -> dict:
        return json.loads(self.storage[node_hash].decode("utf-8"))

    def _make_extension(self, path: List[int], child_hash: str) -> str:
        if not path:
            return child_hash
        child = self._load(child_hash)
        # Схлопываем Extension -> Extension, чтобы не создавать цепочку из одиночных узлов.
        if child["type"] == "extension":
            return self._store(
                {
                    "type": "extension",
                    "path": path + child["path"],
                    "next": child["next"],
                }
            )
        return self._store({"type": "extension", "path": path, "next": child_hash})

    def get(self, key: bytes) -> Optional[str]:
        return self._get(self.root_hash, bytes_to_nibbles(key))

    def _get(self, node_hash: Optional[str], nibbles: List[int]) -> Optional[str]:
        if node_hash is None:
            return None
        node = self._load(node_hash)

        if node["type"] == "leaf":
            return node["value"] if node["path"] == nibbles else None

        if node["type"] == "extension":
            prefix = node["path"]
            if nibbles[: len(prefix)] != prefix:
                return None
            return self._get(node["next"], nibbles[len(prefix) :])

        if not nibbles:
            return node["value"]
        return self._get(node["children"][nibbles[0]], nibbles[1:])

    def put(self, key: bytes, value: str) -> None:
        new_hash, _ = self._put(self.root_hash, bytes_to_nibbles(key), value)
        self.root_hash = new_hash

    def _put(
        self, node_hash: Optional[str], nibbles: List[int], value: str
    ) -> Tuple[str, bool]:
        if node_hash is None:
            leaf = {"type": "leaf", "path": nibbles, "value": value}
            return self._store(leaf), True

        node = self._load(node_hash)
        if node["type"] == "leaf":
            return self._put_leaf(node_hash, node, nibbles, value)
        if node["type"] == "extension":
            return self._put_extension(node_hash, node, nibbles, value)
        return self._put_branch(node_hash, node, nibbles, value)

    def _put_leaf(
        self, node_hash: str, node: dict, nibbles: List[int], value: str
    ) -> Tuple[str, bool]:
        path = node["path"]
        common = self._common_prefix_length(path, nibbles)

        if common == len(path) == len(nibbles):
            if node["value"] == value:
                return node_hash, False
            return self._store({"type": "leaf", "path": path, "value": value}), True

        branch = {"type": "branch", "children": [None] * 16, "value": None}

        old_rest = path[common:]
        if old_rest:
            branch["children"][old_rest[0]] = self._store(
                {"type": "leaf", "path": old_rest[1:], "value": node["value"]}
            )
        else:
            branch["value"] = node["value"]

        new_rest = nibbles[common:]
        if new_rest:
            branch["children"][new_rest[0]] = self._store(
                {"type": "leaf", "path": new_rest[1:], "value": value}
            )
        else:
            branch["value"] = value

        branch_hash = self._store(branch)
        return self._make_extension(path[:common], branch_hash), True

    def _put_extension(
        self, node_hash: str, node: dict, nibbles: List[int], value: str
    ) -> Tuple[str, bool]:
        prefix = node["path"]
        common = self._common_prefix_length(prefix, nibbles)

        if common == len(prefix):
            new_child, changed = self._put(node["next"], nibbles[common:], value)
            if not changed:
                return node_hash, False
            return self._make_extension(prefix, new_child), True

        branch = {"type": "branch", "children": [None] * 16, "value": None}

        old_rest = prefix[common:]
        old_index = old_rest[0]
        if len(old_rest) == 1:
            branch["children"][old_index] = node["next"]
        else:
            branch["children"][old_index] = self._make_extension(
                old_rest[1:], node["next"]
            )

        new_rest = nibbles[common:]
        if new_rest:
            branch["children"][new_rest[0]] = self._store(
                {"type": "leaf", "path": new_rest[1:], "value": value}
            )
        else:
            branch["value"] = value

        branch_hash = self._store(branch)
        return self._make_extension(prefix[:common], branch_hash), True

    def _put_branch(
        self, node_hash: str, node: dict, nibbles: List[int], value: str
    ) -> Tuple[str, bool]:
        if not nibbles:
            if node["value"] == value:
                return node_hash, False
            updated = {"type": "branch", "children": node["children"], "value": value}
            return self._store(updated), True

        index = nibbles[0]
        new_child, changed = self._put(node["children"][index], nibbles[1:], value)
        if not changed:
            return node_hash, False

        children = list(node["children"])
        children[index] = new_child
        updated = {"type": "branch", "children": children, "value": node["value"]}
        return self._store(updated), True

    @staticmethod
    def _common_prefix_length(a: List[int], b: List[int]) -> int:
        length = min(len(a), len(b))
        for i in range(length):
            if a[i] != b[i]:
                return i
        return length


if __name__ == "__main__":
    trie = MerklePatriciaTrie()
    entries = [
        (b"do", "verb"),
        (b"dog", "puppy"),
        (b"doge", "coin"),
        (b"horse", "stallion"),
    ]

    for key, value in entries:
        trie.put(key, value)

    print(f"Корневой хеш после вставки: {trie.root_hash[:16]}...")
    for key, value in entries:
        assert trie.get(key) == value
    assert trie.get(b"cat") is None
    print("Все значения найдены, отсутствующий ключ вернул None.")

    old_root = trie.root_hash
    trie.put(b"dog", "big puppy")
    new_root = trie.root_hash
    assert old_root != new_root
    assert trie.get(b"dog") == "big puppy"
    print(f"После обновления: {new_root[:16]}...")
    print("Корневой хеш изменился после записи нового значения.")
```

## Достоинства и недостатки

**Достоинства:**

1. Корневой хеш фиксирует всё состояние, поэтому по нему можно проверить одну пару без загрузки остальных записей — в отличие от обычной хеш-таблицы.
2. Поиск и обновление занимают $O(k)$ шагов по длине ключа, а не $O(\log n)$ сравнений, как в сбалансированном дереве поиска, и при этом не требуют глобальной сортировки ключей.
3. Иммутабельность оставляет старые версии дерева доступными по их корневым хешам, что упрощает хранение истории состояний по сравнению с изменяемым деревом.
4. Сжатие общих префиксов в Extension и Leaf уменьшает число узлов по сравнению с обычным префиксным деревом без сжатия путей.

**Недостатки:**

1. Вставка, удаление и канонизация узлов сложнее, чем в бинарном дереве Меркла или хеш-таблице: нужно поддерживать инварианты трёх типов узлов.
2. Каждая запись требует сериализации и хеширования нескольких узлов вдоль пути; это дороже, чем обновление одной ячейки обычной хеш-таблицы.
3. Иммутабельность порождает новые копии узлов при каждой записи, поэтому без сборки мусора и архивирования старых версий хранилище растёт быстрее изменяемой структуры.
4. Доказательства отсутствия ключа требуют передачи соседних ветвей, и размер доказательства зависит от длины ключа и разреженности дерева, а не только от числа записей.

## Области применения

1. Хранение состояния аккаунтов и контрактов в Ethereum: корневой хеш попадает в заголовок блока, а лёгкие клиенты проверяют баланс по доказательству.
2. Хранение журнала транзакций и квитанций в блоках Ethereum: по корню дерева проверяется включение конкретной транзакции.
3. Аутентифицированные базы данных «ключ — значение»: сервер отдаёт компактное доказательство наличия или отсутствия записи, не раскрывая остальные данные.
4. Аудит истории изменений: каждая версия словаря идентифицируется корневым хешем, поэтому можно сравнивать состояния и восстанавливать прежние снимки.

## Источники

- [Gavin Wood. Ethereum: A Secure Decentralised Generalised Transaction Ledger (Yellow Paper)](https://ethereum.github.io/yellowpaper/paper.pdf)
- [Ethereum Developers. Patricia Merkle Trie](https://ethereum.org/en/developers/docs/data-structures-and-encoding/patricia-merkle-trie/)
- [Ralph C. Merkle. A Certified Digital Signature (CRYPTO '89)](https://doi.org/10.1007/0-387-34805-0_20)
