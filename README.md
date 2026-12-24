# Anime upscale · 480p → 720p

[Оригинал · Real-ESRGAN · H12](#h12) · [Лаборатория агентов](lab/README.md) · [Результаты пилота](lab/STATE.md)

**[Смотреть видео 480p и 720p](https://lusm554.github.io/anime-upscale/#video)** · [10 стоп-кадров](https://lusm554.github.io/anime-upscale/#frames)

02:40–03:12 · 32 секунды. Озвучка 2×2. Без субтитров. Жми «Смотреть». Тяни линию.
Выбери две версии из пяти — оригинал 480p, Lanczos, Real-ESRGAN, AnimeJaNai SD или APISR. Все четыре апскейла — 720p.
Кнопка ⇄ меняет стороны. Громкость на старте — 15%.
Пять версий в одном потоке. Одна перемотка. В ролике 768 кадров. H.264, CRF 11, около 24,5 Мбит/с на пять версий. Файл весит около 95 МиБ.

Для сравнения мелких деталей открой стоп-кадры без видеосжатия. [Сравнить скорость](https://lusm554.github.io/anime-upscale/#benchmark).

Взяли «Наруто», серию 44. Один AVI. Четыре способа. Десять сцен.

**Хочешь быстро — Lanczos. Хочешь чёткие линии — Real-ESRGAN AnimeVideo v3.**
Смотри на глаза во второй строке. Потом на деревья в девятой. Видишь цену резкости.

![Десять фрагментов. Оригинал, Lanczos, Real-ESRGAN, AnimeJaNai SD и APISR](frames/details.png)

## Таблица 1. Скорость и память

| Метод | Вся серия ≈ мин:с ↓ | Параметры, млн | мс/кадр ↓ | P95, мс ↓ | Кадр/с ↑ | CPU, мс/кадр ↓ | RSS, МиБ ↓ | MPS, МиБ ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lanczos · CPU | **00:19** | — | 0,57 ± 0,01 | 0,59 | 1757,6 | 5,93 | 72,7 | — |
| AnimeJaNai SD V1 β34 · 2× | **16:14** | 0,601 | 29,29 ± 0,85 | 31,18 | 34,1 | 9,04 | 439,3 | 80,7 |
| Real-ESRGAN AnimeVideo v3 · 4× | **22:34** | 0,621 | 40,70 ± 0,64 | 43,35 | 24,6 | 19,89 | 460,2 | 80,8 |
| APISR RRDB · 2× | **44:18** | 4,473 | 79,89 ± 0,59 | 81,74 | 12,5 | 12,31 | 467,6 | 406,4 |

Apple M5 Pro · 48 ГиБ · 640×480 → 960×720. Пять проходов по 10 кадрам после прогрева. Время — среднее ± стандартное отклонение по проходам. P95 — 95-й процентиль задержки. Чтение и кодирование видео исключены.

Оценка для всей 44-й серии (23:08) = 33 276 кадров × среднее время кадра до округления. Формат — мин:с. Загрузка модели, декодирование и запись видео в расчёт не входят.

CPU — время всех потоков. RSS — пик памяти процесса. MPS — наблюдаемый пик памяти тензоров GPU. Память общая, столбцы не складываются.

[Методика и команды](BENCHMARK.md) · [Сырые замеры](results/)

<a id="h12"></a>
## Оригинал, Real-ESRGAN и H12

Серия 44 · 10 сцен. Нажми на кадр, чтобы открыть PNG в полном размере.

В центре — исходная Real-ESRGAN AnimeVideo v3. Справа — те же веса в одном графе Apple MPSGraph.
H12 изменил **3,17% пикселей**. Разница по каждому каналу — максимум 1 из 255. Больше всего отличий в кадре с сеткой на 08:16.
Последняя колонка — доля пикселей, где у двух апскейлов отличается хотя бы один канал. [Замеры H12](lab/README.md#quality).

| Время | Оригинал · 640×480 | Real-ESRGAN · 960×720 | H12 · 960×720 | Отличия |
|:---:|:---:|:---:|:---:|---:|
| 02:56 | [![Оригинал 02:56](frames/480-01.png)](frames/480-01.png) | [![Real-ESRGAN 02:56](frames/ai-01.png)](frames/ai-01.png) | [![H12 02:56](frames/h12-01.png)](frames/h12-01.png) | 2,56% |
| 06:08 | [![Оригинал 06:08](frames/480-02.png)](frames/480-02.png) | [![Real-ESRGAN 06:08](frames/ai-02.png)](frames/ai-02.png) | [![H12 06:08](frames/h12-02.png)](frames/h12-02.png) | 2,89% |
| 07:12 | [![Оригинал 07:12](frames/480-03.png)](frames/480-03.png) | [![Real-ESRGAN 07:12](frames/ai-03.png)](frames/ai-03.png) | [![H12 07:12](frames/h12-03.png)](frames/h12-03.png) | 2,56% |
| 08:16 | [![Оригинал 08:16](frames/480-04.png)](frames/480-04.png) | [![Real-ESRGAN 08:16](frames/ai-04.png)](frames/ai-04.png) | [![H12 08:16](frames/h12-04.png)](frames/h12-04.png) | 5,61% |
| 09:53 | [![Оригинал 09:53](frames/480-05.png)](frames/480-05.png) | [![Real-ESRGAN 09:53](frames/ai-05.png)](frames/ai-05.png) | [![H12 09:53](frames/h12-05.png)](frames/h12-05.png) | 3,58% |
| 12:33 | [![Оригинал 12:33](frames/480-06.png)](frames/480-06.png) | [![Real-ESRGAN 12:33](frames/ai-06.png)](frames/ai-06.png) | [![H12 12:33](frames/h12-06.png)](frames/h12-06.png) | 3,28% |
| 14:09 | [![Оригинал 14:09](frames/480-07.png)](frames/480-07.png) | [![Real-ESRGAN 14:09](frames/ai-07.png)](frames/ai-07.png) | [![H12 14:09](frames/h12-07.png)](frames/h12-07.png) | 2,97% |
| 16:49 | [![Оригинал 16:49](frames/480-08.png)](frames/480-08.png) | [![Real-ESRGAN 16:49](frames/ai-08.png)](frames/ai-08.png) | [![H12 16:49](frames/h12-08.png)](frames/h12-08.png) | 2,87% |
| 18:57 | [![Оригинал 18:57](frames/480-09.png)](frames/480-09.png) | [![Real-ESRGAN 18:57](frames/ai-09.png)](frames/ai-09.png) | [![H12 18:57](frames/h12-09.png)](frames/h12-09.png) | 2,52% |
| 20:01 | [![Оригинал 20:01](frames/480-10.png)](frames/480-10.png) | [![Real-ESRGAN 20:01](frames/ai-10.png)](frames/ai-10.png) | [![H12 20:01](frames/h12-10.png)](frames/h12-10.png) | 2,87% |

## Смотри офлайн

Скачай [ZIP](https://github.com/lusm554/anime-upscale/archive/refs/heads/main.zip).
Распакуй. Открой [index.html](index.html) рядом с папкой frames.
Интернет больше не нужен.

| Время | Оригинал 480p | Lanczos 720p | Real-ESRGAN AnimeVideo v3 720p | AnimeJaNai SD 720p | APISR 720p |
|---|---|---|---|---|---|
| 02:56 | ![480 02:56](frames/480-01.png) | ![720 02:56](frames/720-01.png) | ![ai 02:56](frames/ai-01.png) | ![AnimeJaNai](frames/jan-01.png) | ![APISR](frames/apisr-01.png) |
| 06:08 | ![480 06:08](frames/480-02.png) | ![720 06:08](frames/720-02.png) | ![ai 06:08](frames/ai-02.png) | ![AnimeJaNai](frames/jan-02.png) | ![APISR](frames/apisr-02.png) |
| 07:12 | ![480 07:12](frames/480-03.png) | ![720 07:12](frames/720-03.png) | ![ai 07:12](frames/ai-03.png) | ![AnimeJaNai](frames/jan-03.png) | ![APISR](frames/apisr-03.png) |
| 08:16 | ![480 08:16](frames/480-04.png) | ![720 08:16](frames/720-04.png) | ![ai 08:16](frames/ai-04.png) | ![AnimeJaNai](frames/jan-04.png) | ![APISR](frames/apisr-04.png) |
| 09:53 | ![480 09:53](frames/480-05.png) | ![720 09:53](frames/720-05.png) | ![ai 09:53](frames/ai-05.png) | ![AnimeJaNai](frames/jan-05.png) | ![APISR](frames/apisr-05.png) |
| 12:33 | ![480 12:33](frames/480-06.png) | ![720 12:33](frames/720-06.png) | ![ai 12:33](frames/ai-06.png) | ![AnimeJaNai](frames/jan-06.png) | ![APISR](frames/apisr-06.png) |
| 14:09 | ![480 14:09](frames/480-07.png) | ![720 14:09](frames/720-07.png) | ![ai 14:09](frames/ai-07.png) | ![AnimeJaNai](frames/jan-07.png) | ![APISR](frames/apisr-07.png) |
| 16:49 | ![480 16:49](frames/480-08.png) | ![720 16:49](frames/720-08.png) | ![ai 16:49](frames/ai-08.png) | ![AnimeJaNai](frames/jan-08.png) | ![APISR](frames/apisr-08.png) |
| 18:57 | ![480 18:57](frames/480-09.png) | ![720 18:57](frames/720-09.png) | ![ai 18:57](frames/ai-09.png) | ![AnimeJaNai](frames/jan-09.png) | ![APISR](frames/apisr-09.png) |
| 20:01 | ![480 20:01](frames/480-10.png) | ![720 20:01](frames/720-10.png) | ![ai 20:01](frames/ai-10.png) | ![AnimeJaNai](frames/jan-10.png) | ![APISR](frames/apisr-10.png) |

## Что сделали

- Вход — XviD, 640×480, 4:3, 23,976 кадра/с. Выход — 960×720. Геометрия та же.
- Один вход для всех. Стоп-кадры берём из оригинала. Сохраняем PNG до видеосжатия.
- Lanczos сразу даёт 720 строк. AnimeVideo v3 увеличивает в 4 раза. APISR RRDB и AnimeJaNai SD V1 beta 34 — в 2 раза. Затем уменьшаем до 720 строк через Lanczos.
- Смотри 08:16. APISR стирает точки. AnimeJaNai меняет узор. Real-ESRGAN оставляет больше точек. Резче не всегда точнее.

## Запусти

Установи [uv](https://docs.astral.sh/uv/getting-started/installation/). На Mac — `brew install uv`.
uv сам скачает Python 3.11 и зависимости из `uv.lock`. FFmpeg идёт с imageio-ffmpeg.

```sh
git clone https://github.com/lusm554/anime-upscale.git
cd anime-upscale
uv run --locked lanczos.py input.avi lanczos.mkv --subs input.ass
```

Нужна нейросеть? Скачай веса. Флаг `--extra neural` добавит PyTorch и остальные зависимости.

```sh
curl -fL -O https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth
uv run --locked --extra neural realesrgan.py input.avi neural.mkv --subs input.ass
```

Нет внешних субтитров? Убери `--subs input.ass`.
Оба скрипта пишут H.264 в новый MKV. Копируют звук и встроенные субтитры.
Старый файл не перезапишут. Битый звук тоже скопируют.

Нейросеть работает на CPU. Бери видео с постоянной частотой кадров, квадратными пикселями и стартом звука и видео с нуля. Сначала проверь короткий отрывок.

## Проверь

```sh
ANIME_WEIGHTS=realesr-animevideov3.pth uv run --locked --extra neural python -m unittest -v
```

Тест создаёт три светлых кадра, две звуковые дорожки и субтитры.
Проверяет размер, число кадров, яркость и дорожки.

Кадры из «Наруто» приведены для сравнения методов. Права у правообладателей сериала.
Веса — из [официального релиза](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0).
