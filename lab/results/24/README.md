# D24A · повтор

[План](../../research-24.md) · [Стенд](../../d24a.py) · [Матрица](a/matrix.json) · [События Instruments](instruments.json) · [Контроль ANE0](energy.json)

M5 Pro, macOS 27.2.1, SDK 27.3. Из корня репозитория, zsh. Подготовленная .venv с extra neural. WEIGHTS — каталог anime.pth. Один новый каталог на повтор. Компиляция, исходные веса, модели и сырые трассы остаются локально.

```sh
mkdir -p local-run
run=$(mktemp -d "$PWD/local-run/d24.XXXXXX")
uv pip install --target "$run/deps" --python .venv/bin/python coremltools==9.0 numpy==2.4.6
export PYTHONPATH="$run/deps:$PWD"
py="$PWD/.venv/bin/python"
model="$run/model.mlmodelc"
"$py" lab/gpu_queue.py "$py" -m lab.d24a prepare "$WEIGHTS" "$run"
"$py" lab/gpu_queue.py "$py" -m lab.d24a bench "$WEIGHTS" "$model" "$run/matrix.json"
```

coremltools 9.0 предупреждает о Torch 2.16.0 выше проверенной 2.7.0. Граф собран из FP16-параметров через MIL без конвертера Torch. Проверки весов и RGB — в матрице.

## Instruments

Отдельный процесс на режим. Только сеть, готовые NCHW FP16 на входе. 10 прогревов и 50 вызовов вошли в трассу. Сырые XML могут содержать чужие процессы и локальные пути. В Git только отфильтрованная сводка. Нужны Xcode, шаблон Core ML и доступ к IOReport на этом Mac.

```sh
for mode in N G A; do
  name="anime-$mode"
  if [[ "$mode" == N ]]; then name=anime-ne; fi
  target="$run/$name"
  "$py" lab/gpu_queue.py xcrun xctrace record --template 'Core ML' \
    --output "$target.trace" --no-prompt --time-limit 90s \
    --env "PYTHONPATH=$PYTHONPATH" --target-stdout - \
    --launch -- "$py" "$PWD/lab/d24_energy.py" "$model" --modes "$mode" --cycles 5
  for table in ane-hw-intervals metal-gpu-intervals; do
    output="$target-$table.xml"
    if [[ "$table" == metal-gpu-intervals ]]; then output="$target-metal.xml"; fi
    xcrun xctrace export --input "$target.trace" \
      --xpath "/trace-toc/run[@number='1']/data/table[@schema='$table']" --output "$output"
  done
done
"$py" lab/d24_trace.py "$run" "$run/instruments.json"
"$py" lab/gpu_queue.py "$py" lab/d24_energy.py "$model" --output "$run/energy.json"
```

[Фильтр](../../d24_trace.py) рассчитан на метки этого экспорта. ANE · model_main__Op0_AneInference Prediction. GPU · Compute Active процесса python с префиксом model_main__Op0_MpsGraphInference. Интервалы с пересечениями учитываем один раз. Это разные виды событий. Сравнивать задержку по [полным вызовам](a/matrix.json).

| Режим | ANE Prediction | GPU Compute Active для модели | Сумма времени объединённых интервалов / 60, мс |
|---|---:|---:|---:|
| N · CPU_AND_NE | 60 | 0 | 30,420 ANE |
| G · CPU_AND_GPU | 0 | 639 | 13,282 GPU |
| A · ALL | 0 | 652 | 13,468 GPU |

Интервалы GPU не соответствуют кадрам один к одному. Размещение по операциям в MLComputePlan — прогноз. Трассы подтверждают активность движка на уровне модели. Участие CPU не исключено.

[IOReport](../../d24_energy.mm) · системная оценка Energy Model / ANE0. По 4 серии × 10 кадров и сопоставимый простой в порядке NGAAGN. Везде 0 мДж, включая режим с подтверждённым исполнением на ANE. Канал для сравнения энергии непригоден.
