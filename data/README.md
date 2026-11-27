# Particiones originales

| Partición | Emoción | Polaridad |
|---|---:|---:|
| Entrenamiento | 1455 | 1455 |
| Validación | 313 | 313 |
| Test | 309 | 309 |

Cada tarea representa los mismos 2.077 diálogos divididos en las mismas particiones, con etiquetas diferentes. Los JSONL contienen `messages` (instrucción, texto, etiqueta de referencia) y `metadata` (capítulo, personaje y género). Los dos CSV de test son una vista auxiliar con `MESSAGE`, `TRUE_LABEL`, `CHAPTER`, `CHARACTER` y `GENDER`. `dataset_summary.json` describe los datos de entrada; no contiene resultados de modelos.

No entrenar sobre los JSONL de test: sus etiquetas se incluyen exclusivamente como referencia de evaluación. Verificar desde la raíz con `shasum -a 256 -c configs/gemma4_controlled_data.sha256` (macOS) o `sha256sum -c configs/gemma4_controlled_data.sha256` (Linux).

Véanse `docs/DATA_USAGE.md`, `NOTICE.md` y `LICENSE` para procedencia, atribución y condiciones de uso.
