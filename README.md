# Дообучение частотных порогов для распознавания повёрнутых цифр

В готовой сети обучаются только частотные пороги (cutoff), по одному в каждом
из шести свёрточных блоков. Остальные веса не меняются. Мы сравниваем этот способ
с исходной сетью, полным дообучением и дообучением только последних блоков.

## Файлы проекта

- `main.py`: вся реализация и команды экспериментов, разделённые на блоки `# %%`.
- `main.tex`: статья в формате ICLR 2027.
- [`build/main.pdf`](build/main.pdf): собранная статья.
- `references.bib`: 25 источников, на которые есть ссылки в статье.
- `iclr2027_conference.sty`, `iclr2027_conference.bst`: официальные стили ICLR.
- `research_log.tex`: ход исследования и подробные команды.
- `colab.sh`: запуск на Colab через локальный CLI.
- `pyproject.toml`, `uv.lock`, `.python-version`: Python-окружение.
- `flake.nix`, `flake.lock`: окружение для сборки TeX.

## Сборка статьи

```sh
nix develop --command tex-build main.tex
nix develop --command tex-build research_log.tex
```

PDF появятся в `build/main.pdf` и `build/research_log.pdf`.
Статья собирается XeLaTeX; нужны шрифты FreeSerif, FreeSans и FreeMono.

## Python

```sh
uv sync --locked
uv run ruff check main.py
uv run ty check main.py
uv run python main.py --help
```

Основной эксперимент требует GPU. Для локального CUDA-окружения:

```sh
uv sync --locked --no-group cpu --group cuda
uv run --no-group cpu --group cuda python main.py optimized run \
  --output artifacts/ablation_runs/reproduction
```

Для Colab сначала проверьте, есть ли рабочая сессия. Не создавайте новую,
если текущая ещё работает.

```sh
zsh colab.sh status
# Только если рабочей сессии нет:
zsh colab.sh start
zsh colab.sh setup
zsh colab.sh optimized run --output artifacts/ablation_runs/reproduction
zsh colab.sh download
```

Команда `optimized resume` пропускает завершённые методы и замеры;
незавершённое обучение отдельного метода начинается заново.

## Локальные результаты

Папки `artifacts/`, `.data/` и `.venv/` не входят в Git.
Из папки `build/` в Git включён только PDF статьи `main.pdf`.
Остальные PDF и промежуточные файлы сборки игнорируются.
Новые результаты по умолчанию сохраняются в `artifacts/`:

```text
artifacts/
  ablation_runs/       результаты, вероятности, веса и замеры
  archives/            архивы Colab и прежних исходников
  reports/             аудит данных и проверки объединения кода
  figures/             рисунки
  tables/              CSV-таблицы
  logs/                логи
  history/             старые презентации, PDF и заметки
  reference_materials/ учебные материалы
```

Сводку можно пересчитать без обучения, если локальные результаты уже есть:

```sh
uv run python main.py optimized summary \
  --output artifacts/ablation_runs/cutoff_optimized
```

Архивы Colab содержат папку `ablation_runs/`. Их нужно распаковывать
в `artifacts/`, не перезаписывая уже существующие результаты.
В новом клоне репозитория этих файлов нет: их нужно перенести отдельно
или получить новым запуском.

## Ограничения результата

Опыты выполнены с одним набором предобученных весов и тремя разбиениями данных
для дообучения. Тест использовался при выборе следующих опытов. Поэтому
результат требует проверки на новых данных. Дообучение cutoff не удаляет
коэффициенты из сети и не уменьшает число вычислений при распознавании.
