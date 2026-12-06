// Model hyper-parameters (from the checkpoint's config.json text_config).
#pragma once

#include <string>
#include <vector>

namespace glm {

enum class AttnType { kKDA, kMLA };

struct ModelConfig {
  int hidden = 4096;
  int vocab = 154880;
  int num_layers = 45;
  int num_mtp_layers = 1;
  std::vector<AttnType> attn_types;
  std::vector<bool> moe_layer;  // true: sparse MoE, false: dense MLP
  float rms_eps = 1e-5f;
  // mHC
  int hc_mult = 4;
  float hc_eps = 1e-6f;
  int hc_iters = 20;
  float hc_post_mult = 2.0f;
  // KDA
  int kda_heads = 64;
  int kda_head_dim = 128;
  int kda_conv = 4;
  float kda_lower_bound = -5.0f;
  // sparse MLA
  int num_heads = 64;
  int q_lora = 1536;
  int kv_lora = 512;
  int qk_nope = 256;
  int v_head = 256;
  int idx_heads = 32;
  int idx_head_dim = 128;
  int idx_topk = 2048;
  int idx_kpool = 4;
  // MLP / MoE
  int inter = 12288;
  int moe_inter = 2048;
  int n_experts = 288;
  int n_shared = 1;
  int top_k = 8;
  float routed_scale = 2.5f;
  float swiglu_limit = 10.0f;
  int max_position = 1048576;
  std::vector<int> eos_ids;

  static ModelConfig load(const std::string& dir);
  int num_kda_layers() const;
  int num_mla_layers() const;  // decoder MLA layers (excludes MTP)
};

}  // namespace glm
