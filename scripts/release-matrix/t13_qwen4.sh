#!/bin/bash
# T13 -- Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration): bf16 KV, the sm80/sm86 QSA NVFP4 KV cache
# (fork change: software E4M3 scales in the cache writer + the sm80 gate), and MTP K=2 on top of the
# NVFP4 cache (multi-token verify through FlashInfer's default NVFP4 kernel), and the full low-memory
# stack: W4A8 through Humming (int8 activations) + the NVFP4 n-gram table + the NVFP4 KV cache.
set -u
cd "$(dirname "$0")"; LOG=${LOGDIR:-$(pwd)}/t13.log; : > "$LOG"; . ./lib.sh

Q4=${Q4_CKPT:-Qwen4-35B-A3B-W4A16-AWQ}
Q4NV=${Q4NV_CKPT:-Qwen4-35B-A3B-W4A16-AWQ-NVFP4PLE}   # same W4 experts, NVFP4 n-gram table
STEPS=" ${T13_STEPS:-1 2 3 4} "                       # e.g. T13_STEPS="3 4" re-runs only those
step(){ [[ "$STEPS" == *" $1 "* ]]; }
Q4_ARGS=(--trust-remote-code --reasoning-parser qwen4 --limit-mm-per-prompt '{"image":0,"video":0}')

kv_line(){ docker logs "$1" 2>&1 | grep -aE "GPU KV cache size|QSA_TRITON|utils.py:[0-9]+\]   (moe|linear) " | sed 's/^.*INFO //' | sort -u >> "$LOG"; }

if step 1; then
  say "T13.1 $Q4 bf16 KV"
  if serve t13-bf16 8190 "$Q4" --ARGS-- "${Q4_ARGS[@]}"; then
    kv_line t13-bf16
    # Qwen4's tokenizer: "春天来了，" is exactly 3 tokens = K+1 for K=2.
    echo "  K+1 trigger (expect prompt_tokens=3, coherent continuation):" >> "$LOG"
    complete 8190 "春天来了，" 40
    canary 8190
    gsm8k 8190 t13-bf16 "${GSM8K_N:-40}"
  fi
  matrix_rm t13-bf16
fi

if step 2; then
  say "T13.2 $Q4 --kv-cache-dtype nvfp4 (expect QWEN4_EXP_QSA_TRITON [kv_cache=nvfp4] and more KV tokens than T13.1)"
  if serve t13-nvkv 8190 "$Q4" --ARGS-- "${Q4_ARGS[@]}" --kv-cache-dtype nvfp4; then
    kv_line t13-nvkv
    complete 8190 "春天来了，" 40
    canary 8190
    gsm8k 8190 t13-nvkv "${GSM8K_N:-40}"
  fi
  matrix_rm t13-nvkv
fi

if step 3; then
  say "T13.3 $Q4 NVFP4 KV + MTP K=2"
  if serve t13-mtp 8190 "$Q4" --ARGS-- "${Q4_ARGS[@]}" --kv-cache-dtype nvfp4 \
       --speculative-config '{"method":"mtp","num_speculative_tokens":2}'; then
    kv_line t13-mtp
    complete 8190 "春天来了，" 40
    complete 8190 "Once upon a time" 40
    canary 8190
    gsm8k 8190 t13-mtp "${GSM8K_N:-40}"
    accept t13-mtp
  fi
  matrix_rm t13-mtp
fi

if step 4; then
  say "T13.4 $Q4NV W4A8 (Humming int8 activations) + NVFP4 n-gram table + NVFP4 KV (expect int8 activations on the experts)"
  if serve t13-w4a8 8190 "$Q4NV" "${HUM_ENV[@]}" --ARGS-- "${Q4_ARGS[@]}" "${HUM_ARGS[@]}" --kv-cache-dtype nvfp4; then
    kv_line t13-w4a8
    complete 8190 "春天来了，" 40
    canary 8190
    gsm8k 8190 t13-w4a8 "${GSM8K_N:-40}"
  fi
  matrix_rm t13-w4a8
fi
echo -e "\nT13_DONE" >> "$LOG"
