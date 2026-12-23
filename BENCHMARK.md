# Скорость и память · 480p → 720p

Apple M5 Pro, 18 ядер CPU, 48 ГиБ общей памяти, macOS 27.2.1.
Python 3.11.18, PyTorch 2.16.0, PyAV 18.1.1, Pillow 13.0.0, ONNX 1.24.0.

## Оценка времени на серию

Для каждого метода берём среднее по всем 50 замерам из `wall_cpu_ms` без округления. Умножаем на 33 276 кадров исходной 44-й серии, делим на 1000 и округляем до целой секунды. Считаем, что скорость постоянна. Это прогноз для последовательного апскейла в памяти. Декодирование, загрузка весов, видеосжатие и запись добавляют время, а параллельная обработка может ускорить работу.

## Протокол

- Отдельный процесс на метод. Один кадр за вызов. Сначала 10 прогревочных кадров, затем 5 проходов по тем же 10 PNG в одном порядке. Это повторные измерения 10 сцен.
- На входе RGB8 640×480 в памяти, на выходе RGB8 960×720 в памяти. Время включает обмен с GPU, нормализацию и уменьшение результата. Чтение, загрузка весов, запись и видеокодеки исключены.
- Lanczos — FFmpeg через PyAV на CPU. Сети — PyTorch MPS FP16, два потока CPU для PyTorch. AnimeVideo v3 даёт 4×, остальные сети дают 2×. Затем Pillow Lanczos уменьшает до 720 строк.
- Время — среднее ± выборочное стандартное отклонение пяти средних по проходам. P95 — 95-й процентиль всех 50 задержек. Кадры/с = 1000 / среднее время в мс. Видеоконвейер с параллельной обработкой может работать с другой скоростью.
- CPU — средние миллисекунды процессорного времени на кадр по всем потокам процесса. RSS — максимум резидентной памяти процесса до конца замера, включая библиотеки, веса и входы.
- MPS — максимальный наблюдаемый объём активных тензоров в отдельном проходе. Опрос примерно каждую миллисекунду может пропустить короткие пики. Кэш драйвера исключён. Память общая, RSS и MPS не складывать.
- Эталонного HD нет. Резкость и достоверность деталей оценивайте по кадрам. Стоп-кадры не показывают мерцание.

В [results](results/) лежат 4 JSON. Каждая строка wall_cpu_ms содержит время кадра и время CPU в мс. driver_bytes — снимок выделений драйвера после замера, включая кэш. В таблицу входит peak_tensor_bytes.

## Повторить на Apple Silicon

Запуск из корня проекта. Веса в Git не входят. Имена методов в JSON совпадают с аргументами команд.

```sh
mkdir -p weights
curl -fL https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth -o weights/anime.pth
curl -fL https://github.com/Kiteretsu77/APISR/releases/download/v0.1.0/2x_APISR_RRDB_GAN_generator.pth -o weights/apisr.pth
curl -fL https://raw.githubusercontent.com/the-database/mpv-AnimeJaNai/e76723d5a3ee84b77596564d4d31e0a4a4a67860/BuildMpvUpscale2xAnimeJaNai/mpv-upscale-2x_animejanai/animejanai/onnx/2x_AnimeJaNai_SD_V1beta34_Compact_1x3xHxW_dyn-HW_strong_fp16_op21_dynamo.onnx -o weights/jan.onnx
for method in lanczos esr jan apisr; do
  uv run --locked --extra neural --with onnx==1.24.0 python benchmark.py "$method" weights local-run
done
```

Карточки моделей и архитектуры — [AnimeVideo v3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0), [APISR RRDB](https://github.com/Kiteretsu77/APISR/blob/main/architecture/rrdb.py), [AnimeJaNai SD V1 beta 34 Compact strong](https://github.com/the-database/mpv-AnimeJaNai/tree/e76723d5a3ee84b77596564d4d31e0a4a4a67860). Для AnimeJaNai параметры из ONNX загружаются в PyTorch. На кадре 06:08 среднее абсолютное расхождение с ONNX Runtime 1.32.0 на CPU после масштабирования составило 0,081 уровня из 255.
