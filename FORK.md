# This fork (branch local-9950x3d)

Qwen4-35B-A3B UD-IQ3_XXS on a Ryzen 9 9950X3D + RX 9070 XT 16 GB, Windows 11. Kept on the Qwen4 support
branch (#7790 line, engine 0.1.73) because upstream main's q4_lite path measured slower on this card
(2026-12-11, same machine, interleaved runs):

| | short decode | 8K / 31K decode | 8K / 31K prompt read |
|---|---:|---:|---:|
| this fork | ~180 tok/s | ~165 / ~155 | ~3,670 / ~4,110 |
| upstream main, Control's start line | ~122 | ~117 / ~114 | ~1,050 / ~990 |

Main's gaps: `STRATA_ATTN_LANECELL` decode attention ~2.5 ms/window vs 0.39 here; WMMA off on Windows;
`--prefill 4096` chunks; router window off on HIP; short-answer decode gap not isolated.

## What the fork commit changes
- CPU expert pool stays on the V-Cache CCD (upstream PR #9433).
- Verify-window router on by default for HIP.
- gfx12 prompt attention on matrix cores (WMMA) on by default on Windows.
- Windows gfx1200/1201 take the gfx12 prompt-chunk ceiling (32768) for `--prefill auto` (upstream PR #9436).
- `geo/q4_35b_geo.hpp`: the model geometry (written by tools/q4geo_synth.py from the UD-IQ3_XXS shard).

## Faster prompt reads (UD-Q4_K_XL, RX 9070 XT, Windows)
Under WDDM an event record or a cross-stream wait is a submission of its own: a 2 MiB expert copy takes 41 us, and 174 us
with one of each per copy (12 GB/s instead of 53).  And this model's Q5_K / Q6_K downs were not on the fused kernels' list,
so every layer ran on `native_expert_i8`, half as fast.
- `STRATA_PF_FUSED=1 STRATA_PF_FUSED_KQ=1`: Q4_K / Q5_K gate/up with Q5_K / Q6_K downs run on the fused int8 kernels (gfx12, n_ff 512).
- The fused walk releases a launch's slots with one event; `STRATA_PREFILL_COPY_EVENT_EVERY=8 STRATA_PREFILL_COPY_WAIT_DEDUPE=1` do the same for the copies.
- Short reads share events too (`STRATA_PREFILL_STAGED_EVENTS`, on by default on Windows; ring `STRATA_PREFILL_STAGE_AHEAD`, 96).
- The card's launches are submitted before the host waits for the CPU's experts, so both sides run at once.
- Set as well: `STRATA_GDN_CHUNKED=1 STRATA_PREFILL_CPU_SHARE_NT=32 STRATA_PREFILL_STREAM_MIN=1280 STRATA_PREFILL_CPU_SHARE_MAX=1280`.

Request times, old and new build interleaved (2 runs each), abliterated UD-Q4_K_XL, as follow-ups in a ~20K chat:

| tokens asked | ~300 | ~800 | ~1,800 | ~4,000 | ~20K (new chat) | ~34K (new chat) |
|---|---:|---:|---:|---:|---:|---:|
| before | 0.39 s | 0.91 s | 1.29 s | 2.07 s | 4.78 s | 8.43 s |
| after | 0.30 s | 0.43 s | 0.57 s | 0.82 s | 2.86 s | 5.06 s |

Decode is unchanged.  No gain here: a GEMM tuning table for this model, `STRATA_HC_UPMIX`, `STRATA_SELECT_SIMT=2`,
`STRATA_PF_KQ_OCC=1`, a cost model for the CPU's share; `STRATA_HIP_PROMPT_F16=1` is slower.

## Build and run
`pwsh build-local.ps1` -> `dist\strata-windows-x64-hip\`. Run config (env `STRATA_ARENA_PIN_GIB=auto`,
`STRATA_VERIFY_DEVICE_HITS=1`): `--pack <pack> --native <shard1> --ple-gguf <shard2> --expert-profile <profile>
--expert-cache auto --prefill auto --spec 3 --mtp <rt with draft_vocab.bin> --max-context 262144 --kv int8
--kv-resident 32768`. Keep the default 2,560 MiB VRAM reserve.
