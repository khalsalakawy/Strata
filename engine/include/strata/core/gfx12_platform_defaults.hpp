// include/strata/core/gfx12_platform_defaults.hpp - which platforms take the two approved gfx12 prompt defaults.
//
// 148-amd measured and the owner approved STRATA_HIP_WMMA (matrix-core prompt attention) and the native Q2_0 pack's fused
// int8 prompt experts (STRATA_PF_FUSED) as defaults on gfx12.  Both were measured on Linux only: on a Windows HIP build
// they stay off by default until they are tested there, and STRATA_HIP_WMMA=1 / STRATA_PF_FUSED=1 still switch them on.
#pragma once

namespace strata::core {

constexpr bool gfx12_prompt_defaults_on(bool windows) noexcept { return !windows; }

#if defined(_WIN32)
inline constexpr bool kGfx12PromptDefaultsOn = gfx12_prompt_defaults_on(true);
#else
inline constexpr bool kGfx12PromptDefaultsOn = gfx12_prompt_defaults_on(false);
#endif

// The matrix-core prompt attention (STRATA_HIP_WMMA) on its own, now tested on Windows: RX 9070 XT (gfx1201), Windows 11,
// Qwen4-35B-A3B UD-IQ3_XXS, int8 KV - a 31K-token prompt 2,353 -> 2,741 / 2,711 tok/s (+16%, two runs), an 8K one +15%,
// the needle at 31K still recalled.  On by default on every gfx12 platform; STRATA_HIP_WMMA=0 turns it off.  The fused
// int8 prompt experts keep kGfx12PromptDefaultsOn (no gain measured on that Windows box).
inline constexpr bool kGfx12HipWmmaDefaultOn = true;

}  // namespace strata::core
