# Configurar las rutas del clúster

Los lanzadores cargan `cluster/config.sh`. No contienen rutas de un usuario concreto. Desde la raíz del proyecto:

```bash
cp cluster/local.env.example.sh cluster/local.env.sh
```

Editar `cluster/local.env.sh` con las rutas de la instalación. Este archivo está excluido por `.gitignore`; no se distribuye con el proyecto. Las variables también pueden exportarse en la terminal antes de ejecutar un lanzador. Si el archivo local asigna una variable, esa asignación prevalece sobre su valor previo en el entorno.

| Variable | Valor predeterminado / función |
|---|---|
| `TLOU_CONDA_ROOT` | `${HOME}/miniforge3`; debe contener `etc/profile.d/conda.sh`. |
| `TLOU_CONDA_ENV` | `llm`; nombre o ruta del entorno que se activa. |
| `TLOU_ACTIVATE_CONDA` | `1`; usar `0` si el entorno ya está activado y su Python se transmite al trabajo. |
| `TLOU_CACHE_ROOT` | `.cache/` dentro del proyecto; directorio base de las cachés. |
| `HF_HUB_CACHE` | Si ya está definida, se conserva; si no, `${TLOU_CACHE_ROOT}/huggingface/hub`. |
| `TRANSFORMERS_CACHE` | Si ya está definida, se conserva; si no, `${TLOU_CACHE_ROOT}/huggingface/transformers`. |
| `TORCH_HOME` | Si ya está definida, se conserva; si no, `${TLOU_CACHE_ROOT}/torch`. |
| `TLOU_SCRATCH_BASE` | `${TMPDIR}` si está definida, o `/tmp`; base para los temporales de Scout. |
| `TLOU_LOCAL_CONFIG` | Ruta absoluta opcional a otro archivo de configuración local. |

Usar rutas absolutas, incluso cuando contienen espacios: algunos trabajos cambian al directorio de una copia temporal del código. La configuración solo define rutas y activa el entorno cuando lo solicita el lanzador; no instala Conda ni descarga modelos.

Los trabajos de Scout crean directorios separados por usuario, tarea e identificador de trabajo bajo `TLOU_SCRATCH_BASE`. Las comprobaciones de espacio libre consultan esa misma ubicación. Elegir almacenamiento local con capacidad suficiente; sus límites de 25/40 GiB se conservan.

## Enviar un trabajo

Ejecutar desde la raíz del proyecto, después de configurar las rutas y preparar el entorno:

```bash
mkdir -p logs
sbatch cluster/submit_gemma4_controlled_ft.sbatch polarity
```

Las directivas de partición, cuenta, GPU, memoria y tiempo siguen siendo ejemplos del entorno experimental. Adaptarlas al clúster o sobrescribirlas con opciones de `sbatch`. Si hace falta un nodo concreto, añadir `--nodelist=NOMBRE_DEL_NODO` al comando; ya no se fija un nombre de nodo en los lanzadores de Scout. Slurm no expande variables de shell dentro de las directivas `#SBATCH`.

Los lanzadores offline necesitan los modelos descargados previamente en la caché configurada. Las auditorías de smoke que exigen algunos trabajos deben generarse de nuevo, como se explica en el README principal. Las claves de API se configuran externamente; no se incluyen en esta plantilla.
