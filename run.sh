#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ${1:-} == generate ]]; then
    shift
    exec "${PYTHON_BIN:-python}" -B -m generation.generate_vm_cot \
        --input "${VMCOT_INPUT:-${GRPO_DATA:-data/grpo.json}}" --output "${VMCOT_OUTPUT:-data/vm_cot.json}" \
        --image-root "${IMAGE_ROOT:-data/images}" --save-every 5 "$@"
fi

if (( $# < 2 )); then
    printf '%s\n' 'Usage: bash run.sh generate [OPTIONS]' \
        '       bash run.sh {both|CS-SFT|ST-RFT|resume-ST-RFT|eval} OUTPUT [ADAPTER]' >&2
    exit 2
fi

stage=${1,,}
output=$2
base=${BASE:-models/Qwen2.5-VL-7B-Instruct}
sft_data=${SFT_DATA:-data/sft_4190.json}
grpo_data=${GRPO_DATA:-data/grpo.json}
image_root=${IMAGE_ROOT:-data/images}
workers=${NPROC_PER_NODE:-8}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' 'NPROC_PER_NODE must be a positive integer.' >&2
    exit 2
fi

launcher=("${PYTHON_BIN:-python}" -B)
if (( workers > 1 )); then
    launcher+=(-m torch.distributed.run --standalone --nproc_per_node="$workers")
fi

run_stage() {
    local phase=$1 target=$2
    shift 2
    local command=("${launcher[@]}")
    if [[ "$phase" == resume-st-rft ]]; then
        phase=grpo
        set -- --resume "$@"
        test -s "$target/recovery.pt"
    else
        if [[ -e "$target" || -L "$target" ]]; then
            printf 'Output already exists: %s\n' "$target" >&2
            return 1
        fi
        mkdir -p "$(dirname "$target")"
        (set -o noclobber; : > "$target.log")
    fi
    if [[ "$phase" == grpo ]] && (( workers > 1 )); then
        command+=(--max_restarts=1)
    fi
    "${command[@]}" -m train.main "$phase" --output "$target" "$@" 2>&1 | tee -a "$target.log"
}

run_cs_sft() {
    run_stage sft "$1" --base "$base" --image-root "$image_root" --data "$sft_data"
}

run_st_rft() {
    local adapter=${2:-}
    if [[ -z "$adapter" ]]; then
        local run_dir sft_dir
        run_dir=$(dirname "$1")
        sft_dir="$run_dir/cs-sft"
        if [[ ! -d "$sft_dir" && -d "$run_dir/sft" ]]; then
            sft_dir="$run_dir/sft"
        fi
        adapter=$("${PYTHON_BIN:-python}" -c '
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
steps = json.loads((root / "run.json").read_bytes())["optimizer_steps"]
print(root / f"step-{steps}")
' "$sft_dir")
        if [[ ! -s "$adapter/adapter_model.safetensors" ]]; then
            printf 'Missing final CS-SFT adapter: %s\n' "$adapter" >&2
            return 1
        fi
    fi
    run_stage grpo "$1" --base "$base" --image-root "$image_root" \
        --data "$grpo_data" --sft-data "$sft_data" --adapter "$adapter" \
        --bert-model "${BERT_MODEL:-models/bert-base-uncased}"
}

case "$stage" in
    cs-sft|sft) run_cs_sft "$output" ;;
    st-rft|grpo) run_st_rft "$output" "${3:-}" ;;
    resume-st-rft|resume-grpo) run_stage resume-st-rft "$output" ;;
    both)
        mkdir -p "$(dirname "$output")"
        mkdir "$output"
        run_cs_sft "$output/cs-sft"
        run_st_rft "$output/st-rft"
        ;;
    eval)
        args=(
            --base "$base" --image-root "$image_root" --eval-data "${EVAL_DATA:-data/eval}"
            --mode "${EVAL_MODE:-m_k_wo_cot}" --output "$output"
        )
        adapter=${3:-runs/st-rft/step-1500}
        if [[ -z "${3:-}" && ! -d "$adapter" && -d runs/grpo/step-1500 ]]; then
            adapter=runs/grpo/step-1500
        fi
        args+=(--adapter "$adapter")
        if [[ -n ${LASHER_ROOT:-} ]]; then args+=(--lasher-root "$LASHER_ROOT"); fi
        "${launcher[@]}" -m eval.evaluate "${args[@]}"
        ;;
    *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
