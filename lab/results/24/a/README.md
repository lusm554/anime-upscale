# D24A · Core ML

[Протокол](../../../research-24.md) · [сырые данные](matrix.json)

coremltools 9.0. Один `mlmodelc` для N/G/A. Параметры округлены тем же переходом на MPS FP16, что у H14. Граф принимает NCHW FP16 и возвращает NCHW FP16. `CompiledMLModel.predict` преобразует вход в FP32 в Python и выдаёт массив FP32. Проверка на 10 прогревах каждого процесса и изменённой пробе подтвердила конечность и точное представление выдачи в FP16. После `predict` замерены переход в упакованный NHWC FP16, копия в Metal, LUT для skip, PixelShuffle с округлением, два прохода Lanczos и возврат RGB8 на CPU.

ComputePlan описывает предпочтительные и доступные устройства. Вес операции безразмерный. `predict` включает вызов и синхронизацию Core ML с возвратом массива в Python.

## Замер

Apple M5 Pro · 4 блока · 800 кадров после прогрева · 138,4 с на стенд. Средние и линейный P95, мс/кадр.

| Режим | Весь кадр | P95 | До predict | predict | После predict | Макс. RGB | Conv / PReLU по плану |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H · H14 | 13,803 | 14,658 | — | — | — | 1 | — |
| N · CPU_AND_NE | 51,514 | 53,346 | 0,874 | 35,295 | 15,345 | 2 | ANE 18 / 17 |
| G · CPU_AND_GPU | 33,021 | 34,057 | 0,865 | 18,435 | 13,721 | 1 | GPU 18 / 17 |
| A · ALL | 33,154 | 34,338 | 0,869 | 18,376 | 13,908 | 1 | GPU 18 / 17 |

Стык H14 на №4 побайтно точен. Хеши RGB стабильны во всех повторах и процессах. N превысил единицу на 81 байте в 8 из 10 кадров, на изменённой пробе H8 — ещё на 2 байтах. H выиграл 4/4 блока у каждого режима. A−G меняет знак по блокам, среднее +0,133 мс. Отбор по D24A не открывается.

Две проверки CLI прошли на коротких клипах. По 3 декодированных кадра 960×720, 2 звуковые дорожки и 1 дорожка субтитров. В лаборатории 53 теста прошли.

## Повтор

`COREML24` — каталог внешнего coremltools 9.0. `WEIGHTS` содержит `anime.pth`. `D24A_MODEL` — каталог пакета и скомпилированной модели вне Git.

```sh
export PYTHONPATH="$COREML24:$PWD"
export ANIME_WEIGHTS="$WEIGHTS/anime.pth"
.venv/bin/python lab/gpu_queue.py .venv/bin/python -m lab.d24a prepare "$WEIGHTS" "$D24A_MODEL"
.venv/bin/python lab/gpu_queue.py .venv/bin/python -m lab.d24a bench "$WEIGHTS" "$D24A_MODEL/model.mlmodelc" "$D24A_REPORT"
.venv/bin/python lab/gpu_queue.py .venv/bin/python -m lab.d24a load N "$WEIGHTS" "$D24A_MODEL/model.mlmodelc" --repeats 600 --frame 4
```

`D24A_REPORT` — новый JSON. `load` повторяет полный путь одного кадра без отчёта. Режимы H/N/G/A.
