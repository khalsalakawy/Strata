// q4_35b: written by tools/q4geo_synth.py from C:\llm\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf.
// Take it with -DSTRATA_GEOMETRY_FILE=<this file>.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "q4_35b";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_mtp_layers = 1;
    g.n_ff_shexp = g.n_ff;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    return g;
}();

}  // namespace strata::core
