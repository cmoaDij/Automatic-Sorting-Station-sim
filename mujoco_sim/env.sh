# Source from bash to select only the environment for this port.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export HOME="$here/.home" TMPDIR="$here/.tmp" XDG_CACHE_HOME="$here/.cache"
export PIP_CACHE_DIR="$here/.cache/pip" PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL="${MUJOCO_GL:-egl}"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export __GL_SHADER_DISK_CACHE_PATH="$here/.cache"
export PATH="$here/.venv/bin:$PATH"
export PYTHONPATH="$here:$here/../tasks/automatic_sorting_station${PYTHONPATH:+:$PYTHONPATH}"
unset here
# Read-only FFmpeg installation on this host. Prefer the caller's own binary.
if ! command -v ffmpeg >/dev/null && [[ -x /root/workspace/automatic-sorting-station-env/bin/ffmpeg ]]; then
    export PATH="$PATH:/root/workspace/automatic-sorting-station-env/bin"
fi
