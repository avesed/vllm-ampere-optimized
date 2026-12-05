> **Superseded by [0.5.1-beta.2](release_notes_v0.5.1-beta.2.md).** This beta fails to start with
> `--kv-cache-dtype nvfp4` on sm_89 and newer GPUs, and its NVFP4 prefill numbers below were single prompts;
> measured over five prompts each, NVFP4 prefill is not slower than bf16.

**Beta. vLLM main @ d4d5313 (2026-12-05, between v0.35.0rc1 and v0.35.0), FlashInfer 0.7.6.post1.**

This beta exists for **Qwen4** (Qwen4-35B-A3B and other `Qwen4MoeForConditionalGeneration` checkpoints),
whose support landed upstream after v0.35.0rc1 (vllm#71659). Once v0.35.0 is tagged, the fork moves to the tag
and this becomes a regular release. Everything else in the fork is carried over unchanged from 0.5.0.

- **New: Qwen4's NVFP4 KV cache on Ampere (`--kv-cache-dtype nvfp4`, opt-in).** Qwen4 is trained with an NVFP4
  KV cache. Upstream allows it from sm_89 only, but the one sm_89-only piece is the cache writer's fp32→e4m3 scale
  cast; the fork rounds the scales with integer bit math below sm_89 (bit-exact with the hardware cast) and serves
  attention through FlashInfer's default NVFP4 kernel, which already supports SM80–SM90.
  On 2× RTX 3090, W4A16-AWQ Qwen4-35B-A3B, TP2, 64k context:

  | KV cache | KV tokens | decode, 1 stream | prefill 2.7k / 9k | logprob drift vs bf16 KV |
  |---|---:|---:|---:|---:|
  | bf16 (default) | 546k | 129.2 tok/s | 7315 / 7788 tok/s | run-to-run floor |
  | nvfp4 | 1,255k (2.3×) | 120.5 tok/s | 5031 / 6082 tok/s | +0.012 nats over the floor |

  It trades single-stream speed for KV capacity: use it for many concurrent or long reasoning requests, not for one
  user. On GPQA-Diamond with a 64k budget (198 questions × 4 samples, 32 concurrent) it scored 86.9% vs 86.1%
  with the bf16 cache (paired difference +0.8 pp, 95% CI −1.3 to +2.9) and finished in 4300 s instead of 5367 s,
  because all 32 requests stayed resident where the bf16 cache preempted. Only the 10 QSA layers carry KV, so
  capacity grows 2.3×, not 3.5×.
- **flash-attention pin rebased** onto upstream 8bfb566
  ([avesed/flash-attention@capture-safe-kvcache-8bfb566](https://github.com/avesed/flash-attention/tree/vllm-ampere-optimized/capture-safe-kvcache-8bfb566)).
  Upstream now skips the host-side paged-KV bounds check during CUDA-graph capture by itself, so the fork keeps
  only the device-side check.
- **Merge notes:** the 3-way merge onto upstream main conflicted in three files (the flash-attention pin,
  `envs.py`, and the FA2 verify route in `flash_attn.py`, where upstream moved the FA4 hd256 handling into
  `FA4DenseAttentionKernel`). All other fork edits applied unchanged.
- **Validated (minimal set for a beta)** on 2× RTX 3090 with `scripts/release-matrix/` — all green:
  - T0 smoke: every vendored file present in the image, FA2 paged `fwd_kvcache` captures into a CUDA graph
    without a host sync and keeps its bounds guard, oversized sampling parameters get HTTP 400, Humming W4A8
    loads Qwen3.6-35B-A3B; garble canary 0/8 on both models.
  - T6m, Qwen3.6-27B W4A16: MTP K=2 decodes 120.1 / 94.2 tok/s at ~200 / ~16k context (60.6 at 16k with
    `VLLM_FA2_KVCACHE_VERIFY=0`), mean acceptance length 2.55, GSM8K 92.5% (40 sampled); DSpark K=7 passes
    the exact-8-token trigger, acceptance 2.34. Canary 0/8 throughout. The perf block (t10) was not run.
  - T13, Qwen4-35B-A3B W4A16 (8k context, `--gpu-memory-utilization 0.85`), each with the K+1-token trigger
    clean and canary 0/8:

    | configuration | KV tokens | GSM8K (40) |
    |---|---:|---:|
    | bf16 KV | 148,626 | 97.5% |
    | NVFP4 KV | 209,786 | 95.0% |
    | NVFP4 KV + MTP K=2 (acceptance 2.35) | 57,812 | 95.0% |
    | W4A8 via Humming (`HummingIndexedExperts [w=uint4, a=int8]`) + NVFP4 n-gram table + NVFP4 KV | 207,649 | 97.5% |

    GSM8K at n=40 cannot separate these rows. The NVFP4 n-gram table is the published
    [Qwen4-35B-A3B-INT4-W4A16-Engram-NVFP4](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16-Engram-NVFP4).

Image: `ghcr.io/avesed/vllm-ampere-optimized:0.5.1-beta.1` (from-source, full multi-arch). `:latest` stays on 0.5.0.
