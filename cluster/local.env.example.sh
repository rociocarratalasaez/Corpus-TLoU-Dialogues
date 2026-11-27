# Copy to cluster/local.env.sh and adapt locally. The local copy is ignored by Git.
# Use absolute paths. Do not add API keys or tokens to this example.
export TLOU_CONDA_ROOT="${HOME}/miniforge3"
export TLOU_CONDA_ENV="llm"
export TLOU_ACTIVATE_CONDA=1
export TLOU_CACHE_ROOT="${PROJECT_ROOT}/.cache"
export TLOU_SCRATCH_BASE="${TMPDIR:-/tmp}"

# To use an already activated Conda environment or virtualenv:
# export TLOU_ACTIVATE_CONDA=0

# To reuse existing model caches, set their absolute locations individually:
# export HF_HUB_CACHE="${TLOU_CACHE_ROOT}/huggingface/hub"
# export TRANSFORMERS_CACHE="${TLOU_CACHE_ROOT}/huggingface/transformers"
# export TORCH_HOME="${TLOU_CACHE_ROOT}/torch"
