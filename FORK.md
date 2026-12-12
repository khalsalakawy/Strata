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

## Build and run
`pwsh build-local.ps1` -> `dist\strata-windows-x64-hip\`. Run config (env `STRATA_ARENA_PIN_GIB=auto`,
`STRATA_VERIFY_DEVICE_HITS=1`): `--pack <pack> --native <shard1> --ple-gguf <shard2> --expert-profile <profile>
--expert-cache auto --prefill auto --spec 3 --mtp <rt with draft_vocab.bin> --max-context 262144 --kv int8
--kv-resident 32768`. Keep the default 2,560 MiB VRAM reserve.
