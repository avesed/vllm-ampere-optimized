#!/bin/bash
# T5 -- quant matrix: dense W4A16 / W4A8 (Humming int8 activations) on the 27B hybrid, MoE W4A8 on
# Qwen4-35B-A3B. MoE W4A16 is T13.1. GSM8K numbers are only comparable to this block on another image.
set -u
cd "$(dirname "$0")"; LOG=${LOGDIR:-$(pwd)}/t5.log; : > "$LOG"; . ./lib.sh
N=${GSM8K_N:-40}

kern(){ # name -- which linear / MoE kernels were selected
  docker logs "$1" 2>&1 | grep -aE "Using [A-Za-z0-9]*(Kernel|Method|Experts) for|[Hh]umming" | sed "s/^.*\] //" | sort -u | head -4 >> "$LOG"
}

say "T5.1 27B W4A16 (+ hybrid GDN on Ampere: Triton/FLA prefill, no torch fallback for fla / causal-conv1d)"
if serve t5-w4a16 8185 "$M27"; then
  kern t5-w4a16
  docker logs t5-w4a16 2>&1 | grep -aE "GDN prefill kernel|falling back|fallback|causal_conv1d|fla " | sort -u | head -6 >> "$LOG"
  backends t5-w4a16
  gsm8k 8185 27b-w4a16 "$N"; canary 8185; fi
matrix_rm t5-w4a16

say "T5.2 27B W4A8 (Humming, int8 per-token activations)"
if serve t5-w4a8 8185 "$M27" "${HUM_ENV[@]}" --ARGS-- "${HUM_ARGS[@]}"; then
  kern t5-w4a8; gsm8k 8185 27b-w4a8 "$N"; canary 8185; fi
matrix_rm t5-w4a8

say "T5.3 Qwen4-35B-A3B W4A8 MoE (Humming, bf16 KV; crashes at load without the #68194 fix)"
if serve t5-moe8 8185 "$Q4" "${HUM_ENV[@]}" --ARGS-- "${Q4_ARGS[@]}" "${Q4_NOMM[@]}" "${HUM_ARGS[@]}"; then
  kern t5-moe8; gsm8k 8185 35b-w4a8 "$N"; canary 8185; fi
matrix_rm t5-moe8

echo -e "\nT5_DONE" >> "$LOG"
