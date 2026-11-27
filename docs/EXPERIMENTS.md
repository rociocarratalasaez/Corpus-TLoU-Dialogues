# Configuración de los experimentos

`configs/experiments.json` contiene 72 condiciones (12 modelos × 3 modalidades × 2 tareas), con comandos concretos para cada una. Es un catálogo de reproducción derivado del código y de los lanzadores, no una afirmación de que las 72 condiciones se completaron. No contiene predicciones ni resultados.

Las dos tareas usan 1455/313/309 ejemplos de entrenamiento/validación/test. One-shot selecciona el índice 1309 de entrenamiento (índice desde cero) con semilla 42. La semilla del ejemplo no equivale a una semilla de muestreo de API; el código GPT no envía `seed` para la generación.

## Perfiles

| Perfil | Configuración |
|---|---|
| GPT-ICL | Zero/one-shot, temperatura 0, máximo 20 tokens; sin semilla de muestreo API explícita. |
| OPEN-ICL | Zero/one-shot, greedy, máximo 20 tokens, sin cuantización en los comandos de reproducción. |
| SCOUT-ICL | Zero/one-shot, greedy, 20 tokens, NF4, 3 GPU; smoke de inferencia previo. |
| OSS-ICL | Zero/one-shot, greedy, 2048 tokens totales, reasoning low, solo canal final completo; MXFP4 descomprimido a FP16, 2 GPU. |
| GPT-SFT | 3 épocas, batch 8, multiplicador LR 2, semilla 42; evaluación zero-shot tras completar el trabajo API. |
| OPEN-SFT | 3 épocas, LR 2e-4, LoRA r=16/alpha=32/dropout=.05, longitud 512, sin packing, semilla 42, QLoRA 4-bit; batch efectivo 8 en un único proceso/GPU. |
| SCOUT-SFT | 3 épocas, 546 pasos, microbatch 1/acumulación 8, LR 2e-4, r=16/alpha=32/dropout=.05, longitud 512, NF4/FP16 y adaptadores FP32, 4 GPU, gradient checkpointing; coeficiente auxiliar 0. |
| OSS-SFT | 3 épocas, 546 pasos, microbatch 1/acumulación 8, LR 2e-4, r=16/alpha=32/dropout=.05, longitud 512, base FP16 y adaptadores FP32, 4 GPU, sin gradient checkpointing; coeficiente auxiliar .001. |

En OPEN-SFT, Gemma denso, Llama 3.1, Qwen3 y Mistral usan microbatch 4/acumulación 2. Las variantes Gemma MoE, Qwen3.5 y Ministral3 usan microbatch 1/acumulación 8. El argumento `--batch_size 4` no significa batch efectivo 4. Para varios dispositivos, comprobar el batch real con la auditoría; no asumir que el batch efectivo se conserva.

El protocolo Scout de emoción incorpora `--fp16_initial_scale 128`, documentado en el lanzamiento de recuperación del 9 de noviembre. La configuración no certifica que esa ejecución terminase. Los protocolos completos de Scout y GPT-OSS están en `configs/*_training_protocol.json`.

## Identificadores y revisiones

| Alias | Identificador | Revisión registrada |
|---|---|---|
| `gpt-4.1` | `gpt-4.1-2025-04-14` | Snapshot fechado en el identificador API |
| `gpt-4.1-mini` | `gpt-4.1-mini-2025-04-14` | Snapshot fechado en el identificador API |
| `gpt-4o-mini` | `gpt-4o-mini-2024-07-18` | Snapshot fechado en el identificador API |
| `gemma4` | `google/gemma-4-12B-it` | `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7` |
| `llama3` | `meta-llama/Llama-3.1-8B-Instruct` | No consta en la evidencia exportada |
| `qwen` | `Qwen/Qwen3-8B` | No consta en la evidencia exportada |
| `mistral` | `mistralai/Mistral-7B-Instruct-v0.3` | No consta en la evidencia exportada |
| `qwen35` | `Qwen/Qwen3.5-9B` | No consta en la evidencia exportada |
| `ministral3` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | No consta en la evidencia exportada |
| `gemma4moe` | `google/gemma-4-26B-A4B-it` | No consta en la evidencia exportada |
| `gptoss20b` | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| `llama4scout` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3` |

La revisión de Gemma procede de las dos auditorías del entrenamiento controlado. El cargador genérico no la fija mediante un argumento `revision`: usar una copia local de ese snapshot con `--model_id /ruta/al/snapshot` para reproducirla. Scout y GPT-OSS validan sus revisiones en los cargadores específicos. No se han inventado revisiones para las demás familias.

## Condiciones

Los comandos por condición se encuentran en `configs/experiments.json`, campo `commands`. Ejecutar desde la raíz del paquete con el entorno activado, datos verificados y pesos descargados. Los ejecutores especializados Scout/GPT-OSS necesitan las GPU indicadas y cargan desde cachés locales. La evaluación de prompting de cada uno recorre las cuatro condiciones: no repetirla una vez por fila. Los smoke y su verificación preceden al entrenamiento; no saltar sus comprobaciones. Los directorios de ejecución deben ser nuevos.

| Condición | Perfil | Semilla de entrenamiento / ejemplo |
|---|---|---|
| `gpt-4.1_zero_shot_emotion` | GPT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gpt-4.1_zero_shot_polarity` | GPT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gpt-4.1_one_shot_emotion` | GPT-ICL | 42 |
| `gpt-4.1_one_shot_polarity` | GPT-ICL | 42 |
| `gpt-4.1_fine_tuning_emotion` | GPT-SFT | 42 |
| `gpt-4.1_fine_tuning_polarity` | GPT-SFT | 42 |
| `gpt-4.1-mini_zero_shot_emotion` | GPT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gpt-4.1-mini_zero_shot_polarity` | GPT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gpt-4.1-mini_one_shot_emotion` | GPT-ICL | 42 |
| `gpt-4.1-mini_one_shot_polarity` | GPT-ICL | 42 |
| `gpt-4.1-mini_fine_tuning_emotion` | GPT-SFT | 42 |
| `gpt-4.1-mini_fine_tuning_polarity` | GPT-SFT | 42 |
| `gpt-4o-mini_zero_shot_emotion` | GPT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gpt-4o-mini_zero_shot_polarity` | GPT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gpt-4o-mini_one_shot_emotion` | GPT-ICL | 42 |
| `gpt-4o-mini_one_shot_polarity` | GPT-ICL | 42 |
| `gpt-4o-mini_fine_tuning_emotion` | GPT-SFT | 42 |
| `gpt-4o-mini_fine_tuning_polarity` | GPT-SFT | 42 |
| `gemma4_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gemma4_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gemma4_one_shot_emotion` | OPEN-ICL | 42 |
| `gemma4_one_shot_polarity` | OPEN-ICL | 42 |
| `gemma4_fine_tuning_emotion` | OPEN-SFT | 42 |
| `gemma4_fine_tuning_polarity` | OPEN-SFT | 42 |
| `llama3_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `llama3_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `llama3_one_shot_emotion` | OPEN-ICL | 42 |
| `llama3_one_shot_polarity` | OPEN-ICL | 42 |
| `llama3_fine_tuning_emotion` | OPEN-SFT | 42 |
| `llama3_fine_tuning_polarity` | OPEN-SFT | 42 |
| `qwen_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `qwen_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `qwen_one_shot_emotion` | OPEN-ICL | 42 |
| `qwen_one_shot_polarity` | OPEN-ICL | 42 |
| `qwen_fine_tuning_emotion` | OPEN-SFT | 42 |
| `qwen_fine_tuning_polarity` | OPEN-SFT | 42 |
| `mistral_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `mistral_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `mistral_one_shot_emotion` | OPEN-ICL | 42 |
| `mistral_one_shot_polarity` | OPEN-ICL | 42 |
| `mistral_fine_tuning_emotion` | OPEN-SFT | 42 |
| `mistral_fine_tuning_polarity` | OPEN-SFT | 42 |
| `qwen35_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `qwen35_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `qwen35_one_shot_emotion` | OPEN-ICL | 42 |
| `qwen35_one_shot_polarity` | OPEN-ICL | 42 |
| `qwen35_fine_tuning_emotion` | OPEN-SFT | 42 |
| `qwen35_fine_tuning_polarity` | OPEN-SFT | 42 |
| `ministral3_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `ministral3_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `ministral3_one_shot_emotion` | OPEN-ICL | 42 |
| `ministral3_one_shot_polarity` | OPEN-ICL | 42 |
| `ministral3_fine_tuning_emotion` | OPEN-SFT | 42 |
| `ministral3_fine_tuning_polarity` | OPEN-SFT | 42 |
| `gemma4moe_zero_shot_emotion` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gemma4moe_zero_shot_polarity` | OPEN-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gemma4moe_one_shot_emotion` | OPEN-ICL | 42 |
| `gemma4moe_one_shot_polarity` | OPEN-ICL | 42 |
| `gemma4moe_fine_tuning_emotion` | OPEN-SFT | 42 |
| `gemma4moe_fine_tuning_polarity` | OPEN-SFT | 42 |
| `gptoss20b_zero_shot_emotion` | OSS-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gptoss20b_zero_shot_polarity` | OSS-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `gptoss20b_one_shot_emotion` | OSS-ICL | 42 |
| `gptoss20b_one_shot_polarity` | OSS-ICL | 42 |
| `gptoss20b_fine_tuning_emotion` | OSS-SFT | 42 |
| `gptoss20b_fine_tuning_polarity` | OSS-SFT | 42 |
| `llama4scout_zero_shot_emotion` | SCOUT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `llama4scout_zero_shot_polarity` | SCOUT-ICL | No aplica al ejemplo; generación greedy o temperatura 0 |
| `llama4scout_one_shot_emotion` | SCOUT-ICL | 42 |
| `llama4scout_one_shot_polarity` | SCOUT-ICL | 42 |
| `llama4scout_fine_tuning_emotion` | SCOUT-SFT | 42 |
| `llama4scout_fine_tuning_polarity` | SCOUT-SFT | 42 |
