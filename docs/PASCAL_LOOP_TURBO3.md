# Pascal experiments

## Qwen4 loop depth

The Windows CUDA Q4-lite host of a native Qwen4 model can load the dual-coda
adapter at depth 3 and select depths 1, 2 or 3 for each request:

```text
strata-q4-lite --serve --model MODEL.strata --ple-gguf PLE.gguf --loop-adapter LOOP.safetensors --loop-passes 3 --loop-dynamic-depth
```

To start it through Terminal, use the built CUDA binary in the native model
profile. Set `"qwen4_loop"` to the adapter's local path and add
`"qwen4_loop_dynamic_depth": true`. The Terminal starts the adapter at depth 3.
Pass `"loop_passes": 2` in the top-level HTTP request body.
Omitting the field keeps the loaded depth. The depth switch keeps the model
and adapter loaded and resets the KV and GDN prefix state. Requests at the
same depth can reuse a matching prefix. Memory is reserved for the highest
loaded depth. Images use depth 1, with the existing Q4-lite image constraints.

For Qwen4 GGUF, use the CUDA `strata` engine and the normal Qwen4 pack,
trunk and PLE arguments. Set the same two config keys. Optional
`"qwen4_loop_max_passes": 2` reserves only up to depth 2. A raw launch also
accepts `--loop-adapter LOOP.safetensors --loop-passes 3 --loop-dynamic-depth`.
The GGUF experiment uses the Qwen4 dual-coda adapter on one GPU with no
batch mode or draft model. Changing between depths 2 and 3 recaptures the
decode and commit graphs. Cache identity includes the depth. Where enabled,
the HTTP model entry advertises `reasoning_efforts`. A regular effort
selects depth 1 and its `-looped` counterpart selects depth 2. The raw
`loop_passes` override can still select depth 3. Other backends keep their
existing loop-depth behavior.

## Turbo3 cache

`engine/tests/test_turbo3_pascal_wire.py` records the Prism Pascal wire
layout and provides a host encoder and decoder for cross-checking CUDA code.
The layout uses four 14-byte blocks per 128 coefficients. Each block contains
32 three-bit codes and an FP16 norm. Compared with Q4_0, that is 22.2% fewer
bytes for the quantized K/V rows alone.

Runtime integration needs the KV append and read paths, the rotated query and
inverse-rotated value output, sparse and dense attention, and the same format
through prefix reuse, checkpoints and paging. The fixture does not enable a
new runtime KV option. Compare Qwen4 at the same context and expert residency
before assigning a speed or quality benefit.
