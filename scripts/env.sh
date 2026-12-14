if command -v conda >/dev/null 2>&1; then
    _CONDA_BASE="$(conda info --base)"
elif [ -d "/data/ytt/miniconda3" ]; then
    _CONDA_BASE="/data/ytt/miniconda3"
elif [ -d "$HOME/miniconda3" ]; then
    _CONDA_BASE="$HOME/miniconda3"
else
    echo "conda not found" >&2
    return 1 2>/dev/null || exit 1
fi
source "${_CONDA_BASE}/etc/profile.d/conda.sh"
conda activate ifseg
export IFSEG_ROOT=/data/ytt/idea5
export IFSEG_DATA=/data/datasets/3dgs_dataset
export IFSEG_CACHE=/data/ytt/idea5_cache
export IFSEG_EXP=/data/ytt/idea5/experiments
cd "$IFSEG_ROOT"
