# Configuring Cluster Paths

Launchers load `cluster/config.sh`. They do not contain paths tied to a specific user. From the project root:

```bash
cp cluster/local.env.example.sh cluster/local.env.sh
```

Edit `cluster/local.env.sh` to match your installation. This file is excluded by `.gitignore` and is not distributed with the project. Variables can also be exported in the terminal before running a launcher. If the local file assigns a variable, that assignment overrides its previous environment value.

| Variable | Default value / purpose |
|---|---|
| `TLOU_CONDA_ROOT` | `${HOME}/miniforge3`; must contain `etc/profile.d/conda.sh`. |
| `TLOU_CONDA_ENV` | `llm`; name or path of the environment to activate. |
| `TLOU_ACTIVATE_CONDA` | `1`; use `0` if the environment is already activated and its Python is available to the job. |
| `TLOU_CACHE_ROOT` | `.cache/` within the project; base directory for caches. |
| `HF_HUB_CACHE` | Preserved if already set; otherwise `${TLOU_CACHE_ROOT}/huggingface/hub`. |
| `TRANSFORMERS_CACHE` | Preserved if already set; otherwise `${TLOU_CACHE_ROOT}/huggingface/transformers`. |
| `TORCH_HOME` | Preserved if already set; otherwise `${TLOU_CACHE_ROOT}/torch`. |
| `TLOU_SCRATCH_BASE` | `${TMPDIR}` if set, or `/tmp`; base directory for Scout temporary files. |
| `TLOU_LOCAL_CONFIG` | Optional absolute path to a different local configuration file. |

Use absolute paths, including when they contain spaces: some jobs switch to the directory containing a temporary code snapshot. The configuration only defines paths and activates the environment when requested by the launcher; it does not install Conda or download models.

Scout jobs create separate directories by user, task, and job ID under `TLOU_SCRATCH_BASE`. Free-space checks use that same location. Choose local storage with sufficient capacity; the 25/40 GiB thresholds are retained.

## Submitting a Job

Run from the project root after configuring paths and preparing the environment:

```bash
mkdir -p logs
sbatch cluster/submit_gemma4_controlled_ft.sbatch polarity
```

The partition, account, GPU, memory, and time directives remain examples from the experimental environment. Adapt them to your cluster or override them with `sbatch` options. To select a specific node, add `--nodelist=NODE_NAME` to the command; Scout launchers no longer hard-code a node name. Slurm does not expand shell variables inside `#SBATCH` directives.

Offline launchers require models to be downloaded into the configured cache beforehand. Smoke-test audits required by some jobs must be generated again, as explained in the main README. API keys are configured externally and are not included in this template.
