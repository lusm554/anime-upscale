# Лаборатория · AnimeVideo v3

Цель — меньше мс на кадр. RGB сохранить. [Задача](TASK.md) · [Память](STATE.md) · [Гипотезы](research.md) · [Журнал 01](events/01/retro.jsonl).

## Архитектура

```mermaid
flowchart TD
    C["Coordinator · high"] -->|приоритет, GPU| E["Engineer · medium"]
    C -->|задача| R["Researcher · ultra"]
    R <-->|гипотеза, замер| E
    E <-->|код, замечания| V["Verifier · high"]
    E --> T["trial.py"]
    V --> W["verify.py"]
    T --> J["results/*.json"]
    W --> J
    J --> K["check.py"]
    K -->|скорость, RGB| C
    V -->|вердикт| C
    C --> S["STATE.md"]
    S --> R
    S --> E
    S --> V
    R & E & V & C --> L["events/*.jsonl + Git"]
```

Astra 6.3. Общение прямое. Один GPU. Один замер за раз.
Каждый агент завершает свой этап коммитом. [Правила](AGENTS.md).

## Разбор

Из корня репо. Python 3.11. Журнал читается без GPU.

```sh
python3 lab/journal.py 01 show
git log --reverse --format='%h %aI %s' -- lab
git show 247beed -- lab/candidate.py
```

01 — реконструкция по сообщениям и файлам. Порядок работы примерный. Коммиты сделаны позже.
С 02 — писать события по ходу. Сравнить время этапов, число возвратов, выигрыш в мс.
Журнал хранит краткие сообщения команды. Пропущенные события сам не восстановит.

## Повтор пилота

Из корня репо. Apple Silicon. Веса по [BENCHMARK.md](../BENCHMARK.md) → weights/anime.pth.

```sh
uv sync --locked --extra neural
.venv/bin/python lab/check.py . --results lab/results
.venv/bin/python -m unittest discover -s lab -v
```

Свежие замеры в отдельную папку. Из корня, в новой оболочке.

```sh
set -e
out=$(mktemp -d)
for method in esr metal gpu; do
  .venv/bin/python lab/trial.py . weights "$method" "$out/$method.json"
done
.venv/bin/python lab/verify.py . weights gpu --output "$out/verify-gpu.json"
.venv/bin/python lab/check.py . --results "$out"
```
