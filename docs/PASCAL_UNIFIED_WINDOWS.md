# Strata for Windows Pascal

This bundle combines the Windows CUDA 12 engine programs, the portable Strata
Control server and the CUDA 12 vision reader. The included `builds.json` records
the GitHub Actions runs and source revisions. Compare the ZIP with
`SHA256SUMS.txt` before extracting it. Model weights, PLE shards, quantization
packs and Loop adapters are separate downloads.

`runtime/strata.exe` serves supported GGUF profiles. The same executable
provides the GGUF loop and cache options. `runtime/strata-q4-lite.exe` serves
the native Qwen4 `.strata` format. This bundle targets NVIDIA compute capability
6.1 and needs a driver with CUDA 12.9 runtime support.

## Use an existing Strata Control profile

Set `exe` in the profile to the absolute path of the matching file in `runtime`.
Keep the paths to the model, tokenizer, PLE and expert pack in that profile.
For a GGUF profile with a sidecar, set `vision.exe` to the bundled
`runtime/strata-vision.exe`. Then run the included Control from the directory
that contains its `python` and `serve` directories:

```powershell
.\python\python.exe .\serve\server.py --engine strata --config 'C:\path\to\run_config.json' --host 127.0.0.1 --port 8095
```

| Feature | How to enable it |
|---|---|
| Turbo3 | Set `--kv turbo3` in the engine arguments for Qwen4 GGUF. Use a single `sm_61` CUDA device with resident KV and drafting and batching disabled. |
| Fixed Qwen4 loop | Start with `--loop-adapter PATH --loop-passes 2` or `--loop-passes 3`. Use the Qwen4 dual-coda adapter. |
| Dynamic Qwen4 loop | Set `qwen4_loop` to the adapter path and `qwen4_loop_dynamic_depth` to `true`. `qwen4_loop_max_passes` can cap GGUF at 2 or 3. Requests accept `loop_passes` or the extra `-looped` reasoning levels advertised by `/v1/models`. |
| Elastic vision | In a GGUF `vision` block, enable `elastic` and `start_on_cache_miss`. The reader uses its cache before starting on a tool image. Supply a CPU reader in `vision.cpu_exe` to enable that fallback when available. |
| Learned expert ranking | Set `expert_profile_save` to a writable `.strp` file and `expert_profile_save_every` to the number of minutes between saves. A later launch can seed expert placement from that file. |

See [loop and Turbo3](PASCAL_LOOP_TURBO3.md) and [vision on demand](PASCAL_VISION.md)
for the model and flag constraints. The normal decode path uses CUDA Graphs.
Gemma E4B and dense ternary Bonsai continue to use PrismML on Blueworker.

## Blueworker, GTX 1070 Ti

Qwen4 Unsloth UD-IQ2_XXS, 98,304 configured context cells, 88,752 prompt
tokens, 256 generated tokens, no prefix reused and no drafter. Timings
exclude model startup. These are individual runs with automatic expert residency.

| KV | Prefill | Decode | Request | GPU expert slots |
|---|---:|---:|---:|---:|
| Q4_0 | 439.7 tok/s | 37.8 tok/s | 208.75 s | 3,638 |
| Turbo3 | 418.6 tok/s | 39.4 tok/s | 218.65 s | 3,777 |

The recommended 96K profile uses `--kv q4_0`. Turbo3 is an opt-in for
requests where reducing the KV allocation is more important than minimizing
prefill latency.

On the same Windows binary, the GGUF loop check compared fixed depth 2 with
depth 2 selected from a worker loaded at depth 3. With deterministic expert
execution and adaptive swaps disabled, the 16 greedy output tokens matched
on both an Italian prompt and a synthetic sequence. Prefix reuse stayed at
zero on depth changes. A same-depth extension reused 101 of 103 prompt tokens
on the Italian case. These short checks do not measure reasoning quality.
