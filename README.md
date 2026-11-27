# Modelos TLoU: código, configuración y datos

Copia preparada el 24 de noviembre de 2026 a partir del directorio local de experimentos. Contiene código de preparación de datos, inferencia, entrenamiento y evaluación, configuraciones incorporadas en los scripts y lanzadores Slurm. El código se ha organizado en carpetas y se han ajustado sus rutas de entrada, salida y lanzamiento. Los datos y los parámetros de los experimentos se conservan.

Se incluyen las particiones originales de entrenamiento, validación y test con sus etiquetas de referencia. No se incluyen pesos, adaptadores entrenados, predicciones de emociones o polaridad, métricas calculadas, tablas de resultados, logs, registros de trabajos ni credenciales. El código de evaluación sí se incluye para permitir reproducir los experimentos. `.gitignore` excluye los directorios y formatos habituales de salida.

## Contenido

```text
modelos_github/
├── scripts/        # Código Python, módulos auxiliares y pruebas existentes
├── cluster/        # Lanzadores Bash y trabajos Slurm
├── configs/        # Modelos, protocolos, comandos y hashes de los datos
├── data/           # Particiones y etiquetas de referencia
├── environments/   # Dependencias y capturas del entorno original
├── examples/       # Ejemplo mínimo de ejecución
├── docs/           # Configuración experimental y documentación del corpus
├── README.md
├── requirements.txt
├── LICENSE
├── NOTICE.md
└── SHA256SUMS
```

Los comandos se ejecutan desde la raíz de esta carpeta. Los módulos Python se mantienen juntos en `scripts/` para conservar sus importaciones y las cargas de archivos auxiliares.

- `scripts/00_prepare_unified_datasets.py`: preparación de particiones comunes.
- `scripts/01_gpt_*.py` y `scripts/02_gpt_fine_tuning.py`: GPT-4.1, GPT-4.1-mini y GPT-4o-mini; zero-shot, one-shot y fine-tuning.
- `scripts/03_open_models_*.py` y `scripts/04_open_models_fine_tuning.py`: familias Gemma, Llama 3.1, Qwen y Mistral, con identificadores adicionales disponibles en el código.
- `scripts/07_llama4_scout_smoke.py`, `scripts/08_llama4_scout_evaluation.py`, `scripts/11_llama4_scout_finetuning_smoke.py` y `scripts/llama4_quantized_experts.py`: carga, comprobación, evaluación y entrenamiento de Llama 4 Scout.
- `scripts/08_gpt_oss_smoke.py`, `scripts/09_gpt_oss_evaluation.py`, `scripts/10_gpt_oss_finetuning.py` y `scripts/gpt_oss_*.py`: GPT-OSS-20B.
- `scripts/prediction_scoring.py`, `scripts/05_consolidated_evaluation.py`, `scripts/09_rescore_predictions.py` y `scripts/10_render_harmonized_tables.py`: interpretación de etiquetas y generación de métricas/tablas en futuras ejecuciones.
- `scripts/training_batch_audit.py`, `scripts/06_peft_compatibility_smoke.py` y `scripts/test_*.py`: comprobaciones de implementación y entrenamiento.
- `cluster/*.sbatch` y `cluster/*.sh`: lanzadores y configuración de rutas; conservan los recursos del experimento, con selección de nodo opcional al enviar el trabajo.
- `configs/model_inventory.json`: identificadores presentes en el código. No implica que todas las variantes tengan experimentos completados.
- `configs/gemma4_controlled_data.sha256`: hashes de las seis particiones originales.
- `docs/SCORING_POLICY.txt`: reglas de evaluación, sin cifras de resultados.
- `SHA256SUMS`: integridad de los archivos de esta copia.

## Preparar el entorno y los datos

`requirements.txt` utiliza las restricciones históricas de `environments/cluster-constraints.txt`, extraídas de dos capturas originales de `pip freeze`. Consultar `environments/README.md` para instalación CUDA, procedencia y límites: no se registraron todos los componentes del sistema y `packaging` no tiene versión portable. Esta exportación no instala dependencias ni ejecuta entrenamiento o llamadas a API.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Las particiones ya están incluidas; no es necesario regenerarlas. Si se desea prepararlas de nuevo desde el Excel original, usar `python scripts/00_prepare_unified_datasets.py --input_excel /ruta/CorpusDialoguesTLoU.xlsx --output_dir /ruta/nueva --seed 42`. El Excel debe aportar las columnas `Text`, `Polarity`, `Emotions`, `CHAPTER`, `CHARACTER` y `GENDER`. Para reproducir exactamente las ejecuciones originales, usar las mismas seis particiones, con 1455 ejemplos de entrenamiento, 313 de validación y 309 de test por tarea. Están incluidas en `data/`, junto con los CSV de referencia de test y el resumen del corpus. Verificar desde la raíz del proyecto:

```bash
# Linux
sha256sum -c configs/gemma4_controlled_data.sha256
# macOS
shasum -a 256 -c configs/gemma4_controlled_data.sha256
```

Un corpus distinto o una preparación distinta puede producir otros hashes. No sustituir el manifiesto para eludir las comprobaciones de los experimentos controlados.

## Ejemplos de ejecución

Para empezar con una sola tarea y sin GPU, seguir el [ejemplo mínimo de GPT-4.1-mini y polaridad](examples/README.md). Incluye una ejecución de prueba sin API, la variante de clasificación real y los archivos que genera. La prueba no requiere instalar el entorno CUDA anterior.

Ejecutar desde la raíz de esta carpeta, después de preparar los datos y el entorno:

```bash
# GPT: requiere OPENAI_API_KEY en el entorno
python scripts/01_gpt_zero_shot.py --model gpt-4.1-mini --task both
python scripts/01_gpt_one_shot.py --model gpt-4.1-mini --task both

# Modelos abiertos: ejemplo con Llama 3.1
python scripts/03_open_models_zero_shot.py --model_family llama3 --task both
python scripts/03_open_models_one_shot.py --model_family llama3 --task both
python scripts/04_open_models_fine_tuning.py --mode train_and_eval --model_family llama3 --task both --n_epochs 3 --batch_size 4 --quantization 4bit --seed 42
```

Los modelos base se obtienen mediante los identificadores del código y pueden requerir acceso autenticado. Las claves se configuran externamente. Los scripts de fine-tuning GPT crean trabajos mediante API; revisar sus opciones con `--help` antes de ejecutarlos.

GPT-OSS y Scout tienen cargadores y protocolos específicos. Consultar las opciones `--help`, sus constantes de protocolo y sus lanzadores. GPT-OSS fija la revisión `6cee5e81ee83917806bbde320786a8fb61efebee`; Scout fija `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3`. Sus configuraciones se diseñaron para GPU V100, con entrenamiento distribuido entre cuatro GPU en un único proceso. Los demás identificadores no quedan necesariamente fijados a un commit del modelo base.

Antes de utilizar Slurm, configurar Conda, las cachés y el espacio temporal siguiendo [cluster/README.md](cluster/README.md). Las rutas se controlan mediante variables y el archivo local ignorado por Git `cluster/local.env.sh`. Adaptar también partición, cuenta y recursos; un nodo específico puede indicarse con `sbatch --nodelist=...`. Los lanzadores que fuerzan modo offline requieren haber descargado previamente los modelos. Crear `logs/` antes de enviar trabajos. El lanzador completo de Scout referencia `validated_23803`: esta auditoría histórica no se incluye; ejecutar un nuevo smoke y su verificación, y ajustar la referencia para usar esa validación. Enviar los trabajos desde la raíz: `sbatch cluster/nombre_del_lanzador.sbatch`. Las copias temporales de código que preparan algunos trabajos conservan su estructura plana interna.

Las salidas que produzcan nuevas ejecuciones quedan fuera del alcance de esta exportación. No se ha publicado nada en GitHub ni se ha inicializado un repositorio.

## Reproducción y licencia

- [Configuración por experimento](docs/EXPERIMENTS.md) y [comandos estructurados](configs/experiments.json).
- [Entornos históricos y límites de la captura](environments/README.md).
- [Datos originales](data/README.md) y [condiciones de uso](docs/DATA_USAGE.md).
- [Autoría y alcance de licencia](NOTICE.md): se conserva CC BY-NC-SA 4.0, declarada por el proyecto de origen. [Texto completo](LICENSE).

Las predicciones y métricas siguen excluidas. Se ha ajustado `.gitignore` para permitir únicamente los archivos de referencia seleccionados de `data/`.
