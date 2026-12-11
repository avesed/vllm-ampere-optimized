**vLLM main @ 124981b (vendored, `v0.36.0.dev769`), FlashInfer 0.7.6.post1. The first regular release with Qwen4;
moves `:latest` off 0.5.0.**

- **Why main and not v0.35.0.** vLLM v0.35.0 was cut from its release branch at rc0, before Qwen4 support landed
  (`Qwen4MoeForConditionalGeneration`, vllm#71659), so a v0.35.0 base would drop Qwen4. 124981b contains every
  runtime fix of v0.35.0 as well.
- **Upstream Qwen4 work since the betas' base (d4d5313):**
  - a CuTe-DSL skinny GEMM on SM80 (#73057);
  - fused `hc_up_gate_mix_small_m` on SM80 (#72822);
  - a split-K Triton HC down + SiLU (#72080);
  - exact-size PLE pinning (#59848) and smaller MTP vocab allocations (#72846);
  - an NVFP4 QSA KV cache on SM11x-12x (#72087).
- **Qwen4's NVFP4 KV cache on sm_80/sm_86** works as in 0.5.1-beta.2. The same change is now merged upstream as
  vllm#73459, after this base. The upstream version keeps the hardware e4m3 cast on sm_89+, and below sm_89 it
  writes byte-identical caches to the fork's software rounding (checked on an RTX 3090 for every bf16 block
  maximum). The next revendor takes the upstream copy.
- **Fork changes** are carried over unchanged from 0.5.1-beta.2: the FA2 split-KV spec-decode verify, the Humming
  fallback fix (vllm#68194), sampling-parameter size limits (vllm#55164) and the release-matrix checks. Two merge
  conflicts were resolved:
  - Humming: kept the fork's `UnquantizedLinearMethod.__init__` call.
  - Qwen4 QSA: the NVFP4 gate became `cap < (8, 0) or major > 12`, combining the fork's sm_80/sm_86 support with
    #72087.
- **Validated** with the full `scripts/release-matrix/` on 2× RTX 3090: T0, T6m, T6, T6g, T5, T7, T4, T12, T13,
  T10 and T9 are all green.
  - T0: every vendored module is in the image. The FA2 paged `fwd_kvcache` captures into a CUDA graph, replays
    equal to eager, and keeps its bounds guard. Oversized sampling parameters get HTTP 400. Humming W4A8 loads
    Qwen3.6-35B-A3B.
  - The garble canary is 0/8 on every serve.
  - T12: all seven multimodal batteries pass, with no wrong answers or errors, and the prefix-cache isolation
    check passes on all of them.
  - T9: 30-minute soaks: DFlash K=7 served 3072 requests and MTP K=2 served 4544, with 0 errors, 0 degenerate
    and 0 abnormal outputs.
  - T13, Qwen4-35B-A3B W4A16 (8k context, `--gpu-memory-utilization 0.85`), each with the K+1-token trigger clean
    and canary 0/8:

    | configuration | KV tokens | GSM8K (40) |
    |---|---:|---:|
    | bf16 KV | 149,796 | 97.5% |
    | NVFP4 KV | 217,622 | 95.0% |
    | NVFP4 KV + MTP K=2 | 65,770 | 97.5% |
    | W4A8 via Humming + NVFP4 n-gram table + NVFP4 KV | 217,622 | 95.0% |

  - Paired against 0.5.1-beta.2 the same night on the same box. Qwen4 KV tokens are 0.8-3.7% higher; everything
    else is level:

    | | 0.5.1 | 0.5.1-beta.2 |
    |---|---:|---:|
    | 27B W4A16 decode / 8k prefill (T10.1) | 71.5 / 2355 tok/s | 71.6 / 2364 tok/s |
    | 27B + MTP K=2 decode, short / 16k (T10.2) | 131.9 / 105.2 tok/s | 131.6 / 102.6 tok/s |
    | MTP acceptance, short / 16k (T10.2) | 2.60 / 2.49 | 2.62 / 2.42 |
    | 27B MTP GSM8K (T6m, 40) | 92.5% | 92.5% |
    | Qwen4 KV tokens: bf16 / NVFP4 / NVFP4 + MTP / W4A8 (T13) | 149,796 / 217,622 / 65,770 / 217,622 | 148,626 / 215,485 / 63,429 / 214,416 |

Image: `ghcr.io/avesed/vllm-ampere-optimized:0.5.1` · `:latest` · `:v0.36.0.dev769-ampere-cu130` (from-source,
full multi-arch).
