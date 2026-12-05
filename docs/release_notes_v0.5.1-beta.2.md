**Beta. Same base as 0.5.1-beta.1 — vLLM main @ d4d5313, FlashInfer 0.7.6.post1 — plus one Qwen4 fix.**

- **Fixed: `--kv-cache-dtype nvfp4` on sm_89 and newer.** 0.5.1-beta.1 failed to start with an NVFP4 KV cache on
  RTX 4090 / L40 / H100 / B200-class GPUs: Qwen4's fused QSA prepare kernel, which also writes the K/V cache, still
  called the NVFP4 row writer with its old argument list (`TypeError: missing a required argument: 'SW_E4M3'`).
  The 2× RTX 3090 matrix could not see it, because below sm_89 that kernel was not used with an NVFP4 cache.
- **NVFP4 KV on sm_80/sm_86 now uses the fused prepare too.** Below sm_89 it used to run QK-norm/RoPE/gate, the
  indexer prepare and two cache stores as separate kernels, which cost about 5% of single-stream decode.
  2× RTX 3090, W4A16-AWQ Qwen4-35B-A3B, TP2, 64k context, prefix caching on, both caches measured back to back
  on an otherwise idle host; prefill is the median of five unique prompts:

  | KV cache | KV tokens | decode, 1 stream | prefill 2.7k / 9k |
  |---|---:|---:|---:|
  | bf16 | 546k | 133.1 tok/s | 8138 / 8054 tok/s |
  | nvfp4 | 1,262k (2.3×) | 132.8 tok/s | 8133 / 8566 tok/s |

  Measured the same way, beta.1's NVFP4 cache decoded at 126.0 tok/s against 133.1 for bf16. Accuracy is
  unchanged: prompt logprobs against the separate-kernel path differ by approxKL 0.0433, against 0.0423 between
  two runs of the same server (Qwen4's MoE routing is not bit-deterministic).
- **Correction to the beta.1 notes:** they put NVFP4 prefill 22–31% behind bf16. Those were single prompts on a host
  with other CPU load, where one 9k-token prompt took anywhere from 1.1 to 1.6 s. On an idle host the five prompts
  of each size agree within 1%, and NVFP4 prefill is level with bf16 at 2.7k tokens and 6% faster at 9k.
- **Other models.** Upstream's FlashInfer backend also takes `--kv-cache-dtype nvfp4` on sm_80/sm_86 (head size
  other than 64, no attention sinks). Qwen3.6-27B W4A16 on 2× RTX 3090 (TP2, 32k, no MTP):

  | KV cache | KV tokens | decode | prefill 2.7k / 9k | logprob approxKL vs bf16 | top-1 agreement |
  |---|---:|---:|---:|---:|---:|
  | bf16 | 248k | 68.5 tok/s | 2204 / 2191 tok/s | 0 (deterministic) | 100% |
  | fp8_e4m3 | 396k | 68.9 tok/s | 2217 / 2180 tok/s | 0.0029 | 99.0% |
  | nvfp4 | 573k | 68.7 tok/s | 2201 / 2151 tok/s | 0.0078 | 98.0% |

  Qwen3.6 was not trained with a quantized KV cache the way Qwen4 was, and these logprobs cover prompts up to 3k
  tokens; check long contexts on your own workload. An NVFP4 cache moves attention to FlashInfer, so MTP verify does
  not take the fork's FA2 split-KV route; long-context MTP decode with it was not measured.
- **Validated** on 2× RTX 3090 with `scripts/release-matrix/` on this image — all green:
  - T0 smoke: every vendored file present, FA2 paged `fwd_kvcache` captures into a CUDA graph without a host sync
    and keeps its bounds guard, oversized sampling parameters get HTTP 400, Humming W4A8 loads Qwen3.6-35B-A3B;
    garble canary 0/8 on both models.
  - T13, Qwen4-35B-A3B W4A16 (8k context, `--gpu-memory-utilization 0.85`), each with the K+1-token trigger clean
    and canary 0/8:

    | configuration | KV tokens | GSM8K (40) |
    |---|---:|---:|
    | bf16 KV | 148,236 | 97.5% |
    | NVFP4 KV | 215,485 | 95.0% |
    | NVFP4 KV + MTP K=2 (acceptance 2.24) | 63,429 | 95.0% |
    | W4A8 via Humming (`HummingIndexedExperts [w=uint4, a=int8]`) + NVFP4 n-gram table + NVFP4 KV | 214,416 | 97.5% |

  The fix was also checked against the failure itself: enabling the fused prepare for an NVFP4 cache on the beta.1
  image fails to compile with the `SW_E4M3` error on a 3090 as well.

Image: `ghcr.io/avesed/vllm-ampere-optimized:0.5.1-beta.2` (from-source, full multi-arch). `:latest` stays on 0.5.0.
