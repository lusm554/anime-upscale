# Лаборатория · AnimeVideo v3

Цель — меньше мс на кадр. RGB сохранить. [Задача](TASK.md) · [Память](STATE.md) · [Гипотезы](research.md) · [Журнал 01](events/01/retro.jsonl).

## Архитектура · отбор с 04, режимы с 07

```mermaid
flowchart TD
    C["Coordinator · Astra 6.3 high"] -->|цель и база| R["Researcher · Astra 6.3 high"]
    S["STATE.md + история замеров"] --> R
    R --> F["Сравнить 5 идей"]
    F -->|одна идея| E["Engineer · GPT-6.2 Sol medium"]
    F -->|четыре в архив| H["research-NN.md"]
    E --> T["Проба RGB и первая пара · trial.py"]
    T -->|провал| D["Стоп"]
    D --> C
    T -->|точно и быстрее| V["Verifier · GPT-6.2 Sol medium"]
    V --> W["verify.py"]
    T --> J["results/*.json"]
    W --> J
    J --> K["check.py"]
    K -->|скорость, RGB| C
    V -->|вердикт| C
    C --> S
    S --> E
    S --> V
    R & E & V & C --> L["events/*.jsonl + Git"]
```

Researcher начинает каждый раунд с чистым контекстом. Общение прямое. Один GPU. Один замер за раз.
Каждый агент завершает свой этап коммитом. [Правила](AGENTS.md).

## 11 · Один MPSGraph

[Отбор](research-11.md) · [Журнал](events/11/) · [RGB №4](results/11/probe-rgb.json)

Apple Silicon. Нужны clang++, SDK macOS, PyTorch 2.16.0 и веса из пилота. Мост использует внутренний API PyTorch. Сборка во временной папке до прогрева.

Из корня. Синтетика и проба. Ожидается расхождение H12. Скорость не измеряли.

```sh
ANIME_WEIGHTS=weights/anime.pth .venv/bin/python -m unittest lab.test_h12
.venv/bin/python - <<'PROBE'
from pathlib import Path
import numpy as np
from PIL import Image
from lab import candidate

frame = np.array(Image.open('frames/480-04.png').convert('RGB'))
reference = np.array(Image.open('frames/ai-04.png').convert('RGB'), dtype=np.int16)
for method in ('h8', 'h12'):
    result = candidate.build(Path('weights'), method)(frame)
    diff = np.abs(result - reference)
    print(method, np.count_nonzero(diff), np.count_nonzero(diff.any(axis=2)), diff.max())
PROBE
```

## 09 и 10 · База H8

- [09 · Группы PReLU по 256](research-09.md) · [Журнал](events/09/) · [Замеры](results/09/). Исключена [первая попытка](results/09/invalid/) с разными вызовами Python.
- [10 · Общий буфер RGB8](research-10.md) · [Журнал](events/10/) · [Замеры](results/10/). H11 использует внутренний API PyTorch. Один вызов за раз.

Сверка архива без GPU. Запускать команды отдельно. STOP означает отсев.

```sh
.venv/bin/python lab/check.py . --results lab/results/09 --method h10
.venv/bin/python lab/check.py . --results lab/results/10 --method h11
```

## 08 · Обратный порядок блоков PReLU

[Отбор](research-08.md) · [Журнал](events/08/) · [Замеры](results/08/)

Проверить сохранённую пару. Ожидается STOP.

```sh
.venv/bin/python lab/check.py . --results lab/results/08 --method h9 --through 1
```

## 07 · Обратная нумерация строк PReLU

[Отбор](research-07.md) · [Журнал](events/07/) · [Замеры](results/07/) · [Короткий старт](START.md)

Проверить сохранённые результаты без GPU. Для нового замера — общий цикл ниже с `candidate=h8`.

```sh
.venv/bin/python lab/check.py . --results lab/results/07 --method h8
```

## 11 · Один MPSGraph

[Отбор](research-11.md) · [Журнал](events/11/) · [RGB №4](results/11/probe-rgb.json)

Apple Silicon. Нужны clang++, SDK macOS, PyTorch 2.16.0 и веса из пилота. Мост использует внутренний API PyTorch. Сборка во временной папке до прогрева.

Из корня. Синтетика и проба. Ожидается расхождение H12. Скорость не измеряли.

```sh
ANIME_WEIGHTS=weights/anime.pth .venv/bin/python -m unittest lab.test_h12
.venv/bin/python - <<'PROBE'
from pathlib import Path
import numpy as np
from PIL import Image
from lab import candidate

frame = np.array(Image.open('frames/480-04.png').convert('RGB'))
reference = np.array(Image.open('frames/ai-04.png').convert('RGB'), dtype=np.int16)
for method in ('h8', 'h12'):
    result = candidate.build(Path('weights'), method)(frame)
    diff = np.abs(result - reference)
    print(method, np.count_nonzero(diff), np.count_nonzero(diff.any(axis=2)), diff.max())
PROBE
```

## 09 и 10 · База H8

- [09 · Группы PReLU по 256](research-09.md) · [Журнал](events/09/) · [Замеры](results/09/). Исключена [первая попытка](results/09/invalid/) с разными вызовами Python.
- [10 · Общий буфер RGB8](research-10.md) · [Журнал](events/10/) · [Замеры](results/10/). H11 использует внутренний API PyTorch. Один вызов за раз.

Сверка архива без GPU. Запускать команды отдельно. STOP означает отсев.

```sh
.venv/bin/python lab/check.py . --results lab/results/09 --method h10
.venv/bin/python lab/check.py . --results lab/results/10 --method h11
```

## 08 · Обратный порядок блоков PReLU

[Отбор](research-08.md) · [Журнал](events/08/) · [Замеры](results/08/)

Проверить сохранённую пару. Ожидается STOP.

```sh
.venv/bin/python lab/check.py . --results lab/results/08 --method h9 --through 1
```

## 07 · Обратная нумерация строк PReLU

[Отбор](research-07.md) · [Журнал](events/07/) · [Замеры](results/07/) · [Короткий старт](START.md)

Проверка сохранённых пар без GPU. H8 принят против H2. База следующих раундов — h8.

```sh
.venv/bin/python lab/check.py . --results lab/results/07 --method h8
```

## 06 · Неблокирующий ввод на H3

[Пять идей](research-06.md) · [Журнал](events/06/) · [Замеры](results/06/)

Проверить сохранённую пару. Ожидается STOP на первой паре.

```sh
.venv/bin/python lab/check.py . --results lab/results/06 --method h7 --through 1
```

Повторить отсев с весами из пилота. Из корня репо.

```sh
set -e
out=$(mktemp -d)
ANIME_WEIGHTS=weights/anime.pth .venv/bin/python -m unittest lab.test_h6.FrameFourTest.test_h7
for method in gpu h7; do
  .venv/bin/python lab/trial.py . weights "$method" "$out/$method.json"
done
.venv/bin/python lab/check.py . --results "$out" --method h7 --through 1
```

## 05 · Восемь каналов PReLU

[Пять идей](research-05.md) · [Журнал](events/05/) · [Замеры](results/05/)

## Общий цикл · 05 и 07

H2 = `gpu`. Выбери один вариант — `h6` или `h8`. Проба №4. Затем AB, BA, BA, AB.
После каждой пары сверить 10 PNG и среднее. STOP → конец. CONTINUE → следующая пара. PASS → 4/4.
Из корня репо. Веса и среда как в пилоте.

```sh
set -e
candidate=h8
out=$(mktemp -d)
ANIME_WEIGHTS=weights/anime.pth .venv/bin/python -m unittest "lab.test_h6.FrameFourTest.test_${candidate}"
for pair in 1 2 3 4; do
  dir="$out"
  if [ "$pair" -ge 3 ]; then dir="$out/repeat"; fi
  if [ "$pair" = 1 ] || [ "$pair" = 4 ]; then
    for method in gpu "$candidate"; do
      .venv/bin/python lab/trial.py . weights "$method" "$dir/$method.json"
    done
  else
    .venv/bin/python lab/verify.py . weights "$candidate" --output "$dir/verify-$candidate.json"
  fi
  .venv/bin/python lab/check.py . --results "$out" --method "$candidate" --through "$pair"
done
```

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

## 02 · PReLU в Metal

[Гипотеза](research-02.md) · [Замеры](results/02/) · [Журнал](events/02/)

Сверить обе серии. GPU не нужен. Ожидается отказ по скорости во второй серии.

```sh
.venv/bin/python lab/check.py . --results lab/results/02 --method h3
python3 lab/journal.py 02 show
```

Повторить на GPU. Профиль с барьерами отдельно. Решение по полным вызовам без внутренних барьеров.

```sh
set -e
out=$(mktemp -d)
.venv/bin/python lab/profile_h2.py . weights "$out/profile.json"
for series in "$out" "$out/repeat"; do
  for method in gpu h3; do
    .venv/bin/python lab/trial.py . weights "$method" "$series/$method.json"
  done
  .venv/bin/python lab/verify.py . weights h3 --output "$series/verify-h3.json"
done
.venv/bin/python lab/check.py . --results "$out" --method h3
```

## 03 · Свёртки по полосам

[Идеи](research-03.md) · [Профиль](results/03/profile.json) · [Пробы](results/03/probe.json) · [Журнал](events/03/)

A = H2, B = H4. Порядок до замеров — AB, BA, BA, AB.
4 победы из 4. RGB как у H2 и PNG. Проба затрагивает оба стыка.
Время начала и конца каждого прогона — наносекунды Unix. Задержка кадра — монотонный таймер.

Проверить сохранённые результаты без GPU. Ожидается отказ по скорости, H4 проиграл 4 пары.

```sh
python3 lab/journal.py 03 show
.venv/bin/python lab/check.py . --results lab/results/03 --method h4
```

Повторить на GPU. Профиль с ожиданием после каждого слоя. Время кадра мерить отдельно.

```sh
set -e
out=$(mktemp -d)
.venv/bin/python lab/probe_conv.py weights "$out/probe-rgb.json"
.venv/bin/python lab/profile_layers.py . weights "$out/profile.json"
for method in gpu h4; do
  .venv/bin/python lab/trial.py . weights "$method" "$out/$method.json"
done
for series in "$out" "$out/repeat"; do
  .venv/bin/python lab/verify.py . weights h4 --output "$series/verify-h4.json"
done
for method in gpu h4; do
  .venv/bin/python lab/trial.py . weights "$method" "$out/repeat/$method.json"
done
.venv/bin/python lab/check.py . --results "$out" --method h4
```
