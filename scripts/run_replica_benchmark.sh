#!/usr/bin/env bash
# Run outside Singularity on an assigned GPU node. Resume completed stages.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
scratch="/scratch/$USER"
dataset="$scratch/datasets/replica_v1"
root="${REPLICA_OUTPUT:-outputs/replica_all}"
mkdir -p "$root" || exit 1
replica_python="$scratch/replica-env/bin/python"
surround_python="$scratch/surround-env/bin/python"
static="$scratch/ffmpeg-static"
export PYTHONNOUSERSITE=1

inside() {
    env -u LD_PRELOAD singularity exec --nv -B /scratch:/scratch "$scratch/ubuntu22.sif" bash -c '
        scratch="/scratch/$USER"
        export PATH="$scratch/ffmpeg-static:$scratch/surround-env/bin:$PATH"
        export PYTHONNOUSERSITE=1
        export HF_HOME="$scratch/hf_cache"
        export HF_TOKEN_PATH="$HF_HOME/token"
        export HF_HUB_CACHE="$HF_HOME/hub"
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        export LD_PRELOAD="$scratch/replica-env/lib/libcrypto.so.3:$scratch/replica-env/lib/libssl.so.3"
        exec "$@"
    ' bash "$@"
}

echo "Runtime preflight"
env -u LD_PRELOAD "$replica_python" -c 'import habitat_sim; print(habitat_sim.__version__)' || exit 1
"$static/ffprobe" -version > /dev/null || exit 1
inside "$surround_python" -c 'import ssl,boto3,torch,cv2; from flash_attn import flash_attn_func; assert torch.cuda.is_available(); print(ssl.OPENSSL_VERSION,torch.cuda.get_device_name())' || exit 1

run_scene() {
    local scene="$1" idx="$2" case_root="$root/$1"
    local mode
    local -a order flags
    mkdir -p "$case_root" || return 1
    if [[ -s "$case_root/metrics.json" ]]; then
        echo "$scene already complete"; return 0
    fi
    echo "=== $scene ==="
    if [[ ! -s "$case_root/ground_truth_poses.json" ]]; then
        env -u LD_PRELOAD "$replica_python" scripts/replica_benchmark.py render           --dataset "$dataset" --scene "$scene" --seed 42 --output "$case_root"           > "$case_root/inputs.log" 2>&1 || return 1
    fi
    if [[ ! -s "$case_root/alignment.json" || ! -s "$case_root/path.json" || ! -s "$case_root/cloud.npz" ]]; then
        inside "$surround_python" -m surround.tools.point_cloud_from_images           --images "$case_root/images" --output "$case_root/cloud.npz"           > "$case_root/reconstruct.log" 2>&1 || return 1
        inside "$surround_python" scripts/replica_benchmark.py align --output "$case_root"           > "$case_root/align.log" 2>&1 || return 1
    fi
    if [[ ! -f "$case_root/render.done" || ! -s "$case_root/render.mp4" ]]; then
        env PATH="$static:$scratch/surround-env/bin:$PATH"           LD_PRELOAD="$scratch/replica-env/lib/libffi.so.8:$scratch/replica-env/lib/libbz2.so.1.0"           "$surround_python" -c 'import os,runpy; os.environ.pop("LD_PRELOAD",None); runpy.run_module("surround.tools.render_point_cloud",run_name="__main__")'           --points "$case_root/cloud.npz" --path "$case_root/path.json"           --output "$case_root/render.mp4" > "$case_root/render.log" 2>&1 || return 1
        touch "$case_root/render.done" || return 1
    fi
    # Balance the position of each configuration in the run order across scenes.
    case $((idx % 3)) in
        0) order=(baseline preparation combined);;
        1) order=(preparation combined baseline);;
        2) order=(combined baseline preparation);;
    esac
    for mode in "${order[@]}"; do
        if [[ -f "$case_root/$mode.done" && -s "$case_root/$mode/seed1/vision.mp4" ]]; then
            continue
        fi
        if [[ -d "$case_root/$mode" ]]; then
            mv "$case_root/$mode" "$case_root/$mode.incomplete.$(date +%s)" || return 1
        fi
        flags=()
        [[ "$mode" == preparation ]] && flags=(--lean-preparation)
        [[ "$mode" == combined ]] && flags=(--lean-preparation --width-only)
        echo "$scene: $mode"
        inside "$surround_python" -u -m surround.generate           --images "$case_root/images" --render "$case_root/render.mp4"           --prompt "$case_root/prompt.txt" --checkpoint checkpoints/surround-ar-960           --output "$case_root/$mode" --profile --seed 1 "${flags[@]}"           > "$case_root/$mode.log" 2>&1 || return 1
        [[ -s "$case_root/$mode/seed1/vision.mp4" ]] || return 1
        touch "$case_root/$mode.done" || return 1
    done
    inside "$surround_python" scripts/replica_metrics.py scene "$case_root"       > "$case_root/metrics.log" 2>&1 || return 1
    cat "$case_root/metrics.log"
}

idx=0
for dir in "$dataset"/*; do
    [[ -f "$dir/mesh.ply" ]] || continue
    scene="${dir##*/}"
    if ! run_scene "$scene" "$idx"; then
        echo "FAILED: $scene; see $root/$scene/*.log"
        echo "$scene" >> "$root/failures.log"
    fi
    idx=$((idx+1))
done
env -u LD_PRELOAD "$replica_python" scripts/replica_metrics.py aggregate "$root" "$dataset"
