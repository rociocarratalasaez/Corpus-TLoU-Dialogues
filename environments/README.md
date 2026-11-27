# Entorno registrado

Los dos archivos `gemma4-*.freeze.txt` proceden de `environment.txt`, generado con `python -m pip freeze` por los entrenamientos controlados del 2 de noviembre de 2026. Se recuperaron del clúster el 24 de noviembre de 2026. Ambas capturas públicas son idénticas. Se ha sustituido únicamente la ruta de compilación local de `packaging` por un comentario; los hashes anteriores a esta limpieza están en `redaction_notes.json`.

Rutas de procedencia en el servidor de experimentos:

- `runs/gemma4_batch8_20261102/emotion_22855/environment.txt`
- `runs/gemma4_batch8_20261102/polarity_22854/environment.txt`

Las rutas anteriores son relativas al proyecto de origen; se omite su directorio personal absoluto. No se ha sustituido el registro histórico por un freeze del entorno actual.

`cluster-constraints.txt` conserva todas las líneas con versiones exactas. El registro original de `packaging` contenía una ruta local de compilación, no una versión. Esa ruta se ha omitido en las copias públicas y el paquete sigue excluido de las restricciones, sin inventar una versión. El archivo `version_evidence.json` contiene solo versiones y procedencia extraídas de auditorías; no contiene métricas, predicciones ni pérdidas.

## Instalación

La captura corresponde a Linux con GPU NVIDIA V100 y PyTorch `2.6.0+cu124`. Instalar primero el paquete CUDA correspondiente y después las dependencias del proyecto, desde la raíz:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Para intentar reconstruir también los paquetes secundarios de la captura:

```bash
python -m pip install -r environments/cluster-constraints.txt
```

La disponibilidad actual de todas las versiones no se ha comprobado instalándolas. El freeze no registra Python, el controlador NVIDIA ni todas las bibliotecas del sistema; por ello no es una imagen completa del entorno. No es una especificación para macOS.

Las auditorías de Scout y GPT-OSS coinciden en las versiones que registraron (véase `version_evidence.json`), pero no constituyen un freeze completo de esos trabajos. La versión del SDK de las llamadas GPT realizadas desde el equipo local tampoco se acredita con el freeze del clúster. Estas diferencias quedan explícitas para no atribuir un entorno exacto a ejecuciones sin esa evidencia.
