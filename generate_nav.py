import os
import yaml
from glob import glob

TAG_GROUPS = {
    "Искусственный интеллект и данные": [
        "Машинное обучение",
        "Рекомендательные системы",
        "Обучение с подкреплением",
        "Обработка естественного языка",
        "Компьютерное зрение и обработка сигналов",
        "Временные ряды и прогнозирование",
        "Аналитика данных и базы данных",
        "Графовые модели и социальные сети",
    ],
    "Инженерия и физический мир": [
        "Робототехника и автономные системы",
        "IoT и сетевые технологии",
        "ГИС и картография",
        "Научные вычисления и физическое моделирование",
        "Биотехнологии и медицинская информатика",
    ],
    "Бизнес, продукты и игры": [
        "Игровая разработка",
        "Оптимизация и планирование",
        "Логистика и управление цепочками",
        "Торговля и коммерция",
        "Экономика и финансы",
    ],
    "Основы и безопасность": [
        "Кибербезопасность и криптография",
        "Блокчейн и децентрализованные системы",
        "Фундаментальные структуры и базовые алгоритмы",
    ],
}


def extract_tags_from_md(filepath):
    """Extract tags from Markdown YAML front matter."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    if content.startswith("---"):
        front_matter = content.split("---")[1]
        metadata = yaml.safe_load(front_matter)
        tags = metadata.get("tags", [])
        if isinstance(tags, str):
            tags = [tag.strip() for tag in tags.split(",")]
        return tags
    return []


def generate_nav_by_tags(docs_dir="docs"):
    """Build grouped navigation for mkdocs.yml from article tags."""
    md_files = glob(os.path.join(docs_dir, "md", "*.md"))
    md_files += glob(os.path.join(docs_dir, "*.md"))
    tags_map = {}
    untagged_files = []

    for filepath in md_files:
        rel_path = os.path.relpath(filepath, docs_dir)
        tags = extract_tags_from_md(filepath)
        if not tags:
            untagged_files.append(rel_path)
            continue
        for tag in tags:
            tags_map.setdefault(tag, []).append(rel_path)

    nav = []
    placed_tags = set()

    for group, group_tags in TAG_GROUPS.items():
        group_items = []
        for tag in group_tags:
            if tag in tags_map:
                group_items.append({tag: sorted(tags_map[tag])})
                placed_tags.add(tag)
        if group_items:
            nav.append({group: group_items})

    for tag in sorted(set(tags_map) - placed_tags):
        nav.append({tag: sorted(tags_map[tag])})

    if untagged_files:
        nav.append({"Другое": sorted(untagged_files)})

    return nav


if __name__ == "__main__":
    nav = generate_nav_by_tags()
    print(
        yaml.dump(
            {"nav": nav}, allow_unicode=True, sort_keys=False, default_flow_style=False
        )
    )
