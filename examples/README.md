# Ejemplo mínimo: GPT-4.1-mini, polaridad, zero-shot

Este ejemplo utiliza `scripts/01_gpt_zero_shot.py` y los 309 diálogos de `data/test_polarity.jsonl`. Ejecutar los comandos desde la raíz de `modelos_github`.

## Requisitos

- Un equipo con CPU y Python 3.10 o posterior. No necesita GPU, CUDA ni pesos locales.
- Los archivos del paquete, incluida la carpeta `data/`.
- Para la ejecución real: el paquete `openai`, conexión a Internet y `OPENAI_API_KEY` configurada en el entorno con acceso al modelo `gpt-4.1-mini-2025-04-14`.

## Primera ejecución sin llamadas a la API

El modo `--dry_run` utiliza únicamente la biblioteca estándar de Python. No hace falta instalar las dependencias de entrenamiento.

```bash
python3 scripts/01_gpt_zero_shot.py \
  --model gpt-4.1-mini \
  --task polarity \
  --shots 0 \
  --data_dir data \
  --output_dir results/minimal_example_dry_run \
  --dry_run
```

La consola termina indicando `Processed 309/309` y que se ha guardado una salida de prueba sin calcular accuracy. Se generan estos dos archivos:

```text
results/minimal_example_dry_run/
├── gpt_gpt-4.1-mini_zero_shot_polarity.csv
└── gpt_gpt-4.1-mini_zero_shot_polarity.csv.metadata.json
```

El CSV contiene 309 filas de datos con `PRED_RAW=DRY_RUN`, `PREDICTION_STATUS=dry_run` e `IS_DRY_RUN=1`. No contiene inferencias reales ni debe utilizarse para calcular métricas. El JSON registra el modelo, la configuración, el hash del test y los tiempos; su campo `usage.requests` cuenta las filas procesadas incluso en este modo, no llamadas efectivas a la API.

## Ejecutar la clasificación real

En un entorno virtual activado, instalar solo el SDK necesario, usando las versiones documentadas en el paquete:

```bash
python3 -m pip install -c environments/cluster-constraints.txt openai
```

Con `OPENAI_API_KEY` ya configurada externamente, ejecutar el mismo experimento sin `--dry_run` y con un directorio diferente:

```bash
python3 scripts/01_gpt_zero_shot.py \
  --model gpt-4.1-mini \
  --task polarity \
  --shots 0 \
  --data_dir data \
  --output_dir results/minimal_example_real
```

Esta ejecución envía los 309 textos de test a la API, con temperatura 0 y un máximo de 20 tokens de respuesta por texto. Consume uso de API y puede reintentar peticiones fallidas. El tiempo depende del servicio y sus límites.

Genera los mismos dos nombres de archivo bajo `results/minimal_example_real/`, ahora con respuestas reales e `IS_DRY_RUN=0`; la consola muestra la accuracy. Los errores de petición quedan marcados en el CSV, por lo que terminar el proceso no implica que todas las peticiones hayan tenido éxito.

Usar un directorio de salida nuevo en cada repetición: este script puede sobrescribir archivos existentes. Las salidas bajo `results/` están excluidas por `.gitignore` y no se incluyen en el paquete publicado. Para evaluar emoción, cambiar `--task polarity` por `--task emotion` y elegir otro directorio de salida.
