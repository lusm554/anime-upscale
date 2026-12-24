# Лаборатория · AnimeVideo v3

Цель — меньше мс на кадр. Две категории качества. [Задача](TASK.md) · [Память](STATE.md) · [Гипотезы](research.md) · [Журнал 01](events/01/retro.jsonl).

<a id="round19"></a>
## 19 · Conv2–17 против H14

[Отбор 8 → 3](research-19.md) · [Журнал](events/19/) · [Код по SHA](STATE.md)

| Кандидат | Пары | H14, мс | Кандидат, мс | P95 кандидата, мс | Рост времени |
|---|---|---:|---:|---:|---:|
| A · SIMD 32×64 | [AB](results/19/a/pair-1.json) | 15,243 | 17,646 | 18,741 | 15,76% |
| B · чередование направления Y | [AB](results/19/b/pair-1.json) [BA](results/19/b/pair-2.json) | 14,889 | 15,673 | 16,917 | 5,27% |
| C · Winograd по Y | [AB](results/19/c/pair-1.json) | 14,572 | 38,390 | 39,581 | 163,45% |

- Лидер H14. A и C вышли за порог первой пары. B проиграл по среднему двух пар. Неполные серии, только отсев.
- 400 вызовов. Все 10 кадров и изменённый вход в допуске 1/255. RGB A и B совпал с H17. На 10 кадрах против PNG изменились 186 450 пикселей у A и B, 381 186 у C, 219 154 у H14.
- Меньшее число умножений в C не дало ускорения. Причина замедления отдельно не измерялась.

<a id="round18"></a>
## 18 · Три ветки против H14

[Отбор 8 → 3](research-18.md) · [Журнал](events/18/) · [Калибровка](results/18/aa.json) · [Правила](TASK.md)

| Кандидат | Пары | H14, мс | Кандидат, мс | P95 кандидата, мс | Δ времени | Прогноз, мс | Факт, мс |
|---|---|---:|---:|---:|---:|---:|---:|
| A · три графа | [AB](results/18/a/pair-1.json) [BA](results/18/a/pair-2.json) | 14,095 | 14,168 | 14,986 | +0,515% | −0,19 | +0,073 |
| B · разрешить FP16 Winograd | [AB](results/18/b/pair-1.json) [BA](results/18/b/pair-2.json) | 13,739 | 14,184 | 14,957 | +3,24% | −0,70 | +0,445 |
| C · восемь полос | [AB](results/18/c/pair-1.json) | 14,218 | 16,921 | 17,767 | +19,01% | −0,80 | +2,703 |

- Лидер H14. A и B остановлены по среднему двух пар. C вышел за порог первой пары. Серии неполные. Доказательств ускорения нет.
- В A разбиение графа выиграло 0,34% в AB, проиграло 1,37% в BA. Эффект профиля не подтвердился. В B флаг разрешает Winograd, выбор алгоритма неизвестен.
- У всех максимум 1/255 на 10 кадрах и изменённой пробе. A и B совпали с H14, C с H17. 500 измеренных вызовов. Временные интервалы 10 запусков без пересечений.
- Код отказов — по SHA в [STATE.md](STATE.md). Для повтора открыть нужный коммит в отдельном worktree. Новый каталог результатов.

<a id="profile-h14"></a>
## Профиль H14 · M5 Pro

[Сырые мс](results/17/profile-h14.json) · [Запуск](profile_h14.py) · [Метки Metal](profile_h14.h)

**Conv2–17 с bias и PReLU · 11,570 мс, 86,85% кадра** при разбиении графа. Уменьшить время блока на 5% → около 0,58 мс экономии при прочих равных. Весь Lanczos занимает 0,247 мс.

| Режим | Среднее, мс | P95, мс | Изменение к H14 |
|---|---:|---:|---:|
| H14 штатный | 13,514 | 13,978 | — |
| Профиль · граф целиком | 13,455 | 13,953 | −0,43% |
| Профиль · три графа | 13,322 | 13,705 | −1,42% |

### GPU · граф целиком

| Этап | Среднее, мс | P95, мс | Доля времени кадра |
|---|---:|---:|---:|
| Нормализация RGB8 → FP16 | 0,010 | 0,008 | 0,07% |
| Сеть · 18 Conv, 17 PReLU | 12,793 | 13,139 | 95,08% |
| PixelShuffle, skip, округление RGB8 | 0,168 | 0,176 | 1,25% |
| Lanczos по горизонтали | 0,190 | 0,193 | 1,42% |
| Lanczos по вертикали | 0,056 | 0,056 | 0,42% |

GPU от старта до конца 13,217 мс. Копии CPU на входе 0,012 мс, на выходе 0,031 мс. Кодирование и отправка команд 0,364 мс, ожидание 13,022 мс. CPU и GPU работают с перекрытием. Ожидание включает работу GPU. Складывать две шкалы нельзя.

### GPU · три графа

| Этап сети | Среднее, мс | P95, мс | Доля времени кадра |
|---|---:|---:|---:|
| Conv1 + bias + PReLU | 0,390 | 0,457 | 2,93% |
| Conv2–17 + bias + PReLU | 11,570 | 11,771 | 86,85% |
| Conv18 + bias | 0,723 | 0,744 | 5,43% |

- Один кадр за вызов. 10 прогревов на режим. Все 6 порядков × 10 кадров. 60 замеров на режим, 180 всего. RGB совпал с H14 побайтно. Максимум против исходных PNG 1/255.
- Полное время по CPU до готового RGB8. Этапы GPU по GPUStartTime и GPUEndTime отдельных буферов команд в одной очереди. Одно ожидание в конце. Интервалы могут перекрываться. P95 по каждому столбцу отдельно.
- Разбиение меняет компиляцию и отправку команд. Время частей — оценка. Доли рассчитаны от полного времени своего режима. Ограничение по памяти или вычислениям отдельно не проверяли.
- Три графа быстрее штатного H14 по среднему во всех 6 проходах. Гипотеза для отдельной проверки. Менялись и граф, и границы команд. Лидер прежний.

Из корня. Новый путь для повтора.

```sh
.venv/bin/python lab/profile_h14.py . weights lab/results/repeat-profile-h14.json
```

## Архитектура · с 18

```mermaid
flowchart TD
    C[Coordinator] --> R[Researcher · 8 идей]
    P[Профиль и история] --> R
    R --> A[Engineer A · шанс]
    R --> B[Engineer B · потенциал]
    R --> D[Engineer C · радикальная идея]
    A & B & D --> Q[Одна очередь GPU]
    Q --> T[Проба RGB и AB]
    T -->|шум| BA[Обратная пара BA]
    T -->|явный выигрыш| V[Verifier своей ветки]
    BA -->|выигрыш в среднем| V
    V --> F[Оставшиеся пары через очередь]
    F --> C
    T & BA & F -->|отказ| S[STATE.md]
    C --> S
```

Три worktree от одного SHA. Один GPU. [Правила](AGENTS.md) · [Пороги](TASK.md) · [Калибровка](calibrate.py) · [Отбор](screen.py).
Раунды до 18 сохраняют исходный протокол.

<a id="h18"></a>
## 17 · TensorOps по трём фазам X, GEMM K=192 · Near-lossless

[Отбор](research-17.md) · [Журнал](events/17/) · [Замеры](results/17/)

H18 проиграл AB. 13,313 → 14,388 мс (+8,07%). Стоп после первой пары. Максимум 1. RGB совпал с H17 на 10 кадрах и пробе.

| Пара | H14, мс | H18, мс |
|---|---:|---:|
| [AB](results/17/pair-1.json) | 13,313 | 14,388 |

Прогноз −0,2 мс.

После пробы №4. Из корня. Отдельный каталог для повтора. Номер пары 1…4. Первый проигрыш → стоп.

```sh
.venv/bin/python lab/near.py . weights lab/results/repeat-17 1 --methods h14 h18
```

<a id="h17"></a>
## 16 · Metal TensorOps для 16 внутренних Conv с bias и PReLU · Near-lossless

[Отбор](research-16.md) · [Журнал](events/16/) · [Замеры](results/16/)

H17 проиграл AB. 13,741 → 14,508 мс (+5,59%). Стоп после первой пары. Максимум 1. На 10 кадрах отличаются 186 450 пикселей против 219 154 у H14.

| Пара | H14, мс | H17, мс |
|---|---:|---:|
| [AB](results/16/pair-1.json) | 13,741 | 14,508 |

Прогноз −0,3 мс.

После пробы №4. Из корня. Отдельный каталог для повтора. Номер пары 1…4. Первый проигрыш → стоп.

```sh
.venv/bin/python lab/near.py . weights lab/results/repeat-16 1 --methods h14 h17
```

<a id="h16"></a>
## 15 · Окна RGB и первая Conv 1×1 · Near-lossless

[Отбор](research-15.md) · [Журнал](events/15/) · [Замеры](results/15/)

H16 выиграл AB (−0,79%), проиграл BA (+2,84%). Стоп на паре 2. RGB отличается от H14. Максимум 1 на 10 кадрах и пробе.

| Пара | H14, мс | H16, мс |
|---|---:|---:|
| [AB](results/15/pair-1.json) | 13,521 | 13,414 |
| [BA](results/15/pair-2.json) | 13,754 | 14,145 |

Прогноз −0,2 мс.

После пробы №4. Из корня. Отдельный каталог для повтора. Номер пары 1…4. Первый проигрыш → стоп.

```sh
.venv/bin/python lab/near.py . weights lab/results/repeat-15 1 --methods h14 h16
```

<a id="h15"></a>
## 14 · Сборка пикселей и горизонтальный Lanczos · Near-lossless

[Отбор](research-14.md) · [Журнал](events/14/) · [Замеры](results/14/)

H15 проиграл AB. 13,454 → 13,469 мс (+0,11%). Стоп после первой пары. RGB совпал с H14 на 10 кадрах и пробе. Максимум 1.

| Пара | H14, мс | H15, мс |
|---|---:|---:|
| [AB](results/14/pair-1.json) | 13,454 | 13,469 |

H15 · одно ядро Metal вместо двух. Четыре строки RGB8 в памяти группы по одному каналу. Прогноз −0,15 мс на кадр.

После пробы №4. Из корня. Отдельный каталог для повтора. Номер пары 1…4. Первый проигрыш → стоп.

```sh
.venv/bin/python lab/near.py . weights lab/results/repeat-14 1 --methods h14 h15
```

<a id="h14"></a>
## 13 · Один нативный вызов · Near-lossless

[Отбор](research-13.md) · [Журнал](events/13/) · [Замеры](results/13/)

H14 · Metal → MPSGraphExecutable → Metal. 53 константы H13. Прогноз −0,3 мс на кадр. Факт **−0,381 мс (−2,71%)**. H14 — новый лидер Near-lossless.

| Пара | H13, мс | H14, мс |
|---|---:|---:|
| [AB](results/13/pair-1.json) | 13,879 | 13,531 |
| [BA](results/13/pair-2.json) | 14,006 | 13,766 |
| [BA](results/13/pair-3.json) | 14,356 | 13,766 |
| [AB](results/13/pair-4.json) | 14,032 | 13,685 |
| Среднее · 200 вызовов | 14,068 | 13,687 |
| P95 | 14,690 | 14,302 |

RGB H14 и H13 совпал побайтно на [10 кадрах](../README.md#h12) и изменённой пробе. Максимум ошибки канала 1/255.

После пробы №4. Из корня. Отдельный каталог для повтора. Номер пары 1…4. Первый проигрыш → стоп.

```sh
.venv/bin/python lab/near.py . weights lab/results/repeat-13 1 --methods h13 h14
```

<a id="h13"></a>
## 12 · Константы MPSGraph · Near-lossless

[Отбор](research-12.md) · [Журнал](events/12/) · [Замеры](results/12/) · [Скрипт](near.py)

H12 получает 53 тензора на вход. H13 хранит их в графе. Прогноз −0,3 мс/кадр. Факт **−0,231 мс (−1,64%)**. H13 — новый лидер Near-lossless.

| Пара | H12, мс | H13, мс |
|---|---:|---:|
| [AB](results/12/pair-1.json) | 14,072 | 13,736 |
| [BA](results/12/pair-2.json) | 13,944 | 13,749 |
| [BA](results/12/pair-3.json) | 14,308 | 14,060 |
| [AB](results/12/pair-4.json) | 14,068 | 13,922 |
| Среднее · 200 вызовов | 14,098 | 13,867 |
| P95 | 14,621 | 14,312 |

RGB H13 и H12 совпал побайтно на [10 кадрах](../README.md#h12) и изменённой пробе. Максимум ошибки канала 1/255.

После пробы №4. Из корня. Новый каталог для повтора. Последний аргумент — номер пары, 1…4.

```sh
.venv/bin/python lab/near.py . weights lab/results/repeat-12 1
```

H12 → H13, дважды H13 → H12, H12 → H13. Сверка с 10 PNG, изменённый вход с H8.
`CONTINUE` → следующая пара. `STOP` → отказ. `PASS` → 4/4.

<a id="quality"></a>
## 11 · Один MPSGraph

[Отбор](research-11.md) · [Журнал](events/11/) · [Первый отсев Exact](results/11/probe-rgb.json) · [Полный отчёт](results/11/quality.json)

Сравнение с PNG по худшему каналу. Exact — все байты равны. Near-lossless — есть отличия, максимум 1 из 255. Выше 1 — отказ.
Доля изменённых пикселей — хотя бы один канал отличается. Контроль совпадения с H8, без HD-эталона.

| Порядок | H8 Exact, мс | H12 Near-lossless, мс |
|---|---:|---:|
| 1 · H8 → H12 | 18,924 | 14,088 |
| 2 · H12 → H8 | 18,987 | 15,012 |
| 3 · H12 → H8 | 19,282 | 15,185 |
| 4 · H8 → H12 | 18,481 | 14,615 |

AB BA BA AB. Свежий процесс, 10 прогревов, 50 вызовов. Сборка моста вне замера.
Среднее H8 → H12 — 18,919 → 14,725 мс. P95 — 19,736 → 15,641 мс. Снижение задержки 22,17%.

| Кадр | Отличия H12, пиксели | Доля | Макс. ошибка канала |
|---|---:|---:|---:|
| 01 | 17693 | 2,56% | 1 |
| 02 | 19998 | 2,89% | 1 |
| 03 | 17696 | 2,56% | 1 |
| 04 | 38772 | 5,61% | 1 |
| 05 | 24717 | 3,58% | 1 |
| 06 | 22654 | 3,28% | 1 |
| 07 | 20504 | 2,97% | 1 |
| 08 | 19856 | 2,87% | 1 |
| 09 | 17442 | 2,52% | 1 |
| 10 | 19822 | 2,87% | 1 |

Всего 3,17% пикселей. Средняя абсолютная ошибка по каналам 0,01077 из 255. H8 совпал со всеми PNG.
На изменённом входе максимум 1. Проба вне десяти сцен. Повторы стабильны.

Повторить на Apple Silicon с clang++, SDK macOS, PyTorch 2.16.0 и весами пилота. Мост использует внутренний API PyTorch. Запуск из корня.

```sh
out=$(mktemp -d)
.venv/bin/python lab/quality.py . weights h12 "$out/quality.json"
```

`quality.py` — полный замер H12 с разбором по каналам. Старые отчёты `check.py` остаются в Exact.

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
