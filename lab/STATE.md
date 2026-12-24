# Память команды

Пилот 01 · готов. GPU свободен. Решение Coordinator — взять H2 за новую базу.
Контракт — [TASK.md](TASK.md). Идеи — [research.md](research.md). Код — [candidate.py](candidate.py).

| Ход | Метод | Среднее, мс | P95, мс | RGB |
|---|---|---:|---:|---|
| A | [MPS FP16](results/esr.json) | 39,87 | 40,99 | 10/10 |
| H1 | [Metal + Pillow](results/metal.json) | 37,93 | 39,09 | 10/10 |
| H2 | [Metal + Metal Lanczos](results/gpu.json) | 19,90 | 20,23 | 10/10 |
| Повтор H2 | [Verifier](results/verify-gpu.json) | 20,63 | 21,38 | 10/10 |
| Повтор A | [Verifier](results/verify-gpu.json) | 40,28 | 41,71 | 10/10 |

- Researcher → Engineer. Сохранить округление RGB8 после каждой оси Lanczos.
- Engineer → Verifier. H1 экономит 1,94 мс. H2 ещё 18,04 мс. Возврат на CPU после ресайза.
- Verifier → Coordinator. Обратный порядок. Ноль разных байтов. Изменённый вход прошёл.
- Coordinator. H2 принят. 2,00× и 1,95×. H1 оставить для сравнения. Свёртки те же.
- Дальше. Измерить отдельно свёртки и постобработку H2. Потом выбирать H3.
- Ограничение. Только 640×480 → 960×720. В CLI исходного репо не встроено.

[Архитектура и запуск](README.md) · [Журнал 01](events/01/retro.jsonl)
