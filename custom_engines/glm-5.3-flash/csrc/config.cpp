#include "config.h"

#include <fstream>

#include "common.h"
#include "nlohmann/json.hpp"

namespace glm {

ModelConfig ModelConfig::load(const std::string& dir) {
  std::ifstream f(dir + "/config.json");
  CHECK(f.good(), "cannot read config.json in " + dir);
  auto root = nlohmann::json::parse(f);
  auto c = root.contains("text_config") ? root["text_config"] : root;
  ModelConfig m;
  m.hidden = c["hidden_size"];
  m.vocab = c["vocab_size"];
  m.num_layers = c["num_hidden_layers"];
  m.num_mtp_layers = c.value("num_nextn_predict_layers", 0);
  for (auto& t : c["layer_types"]) {
    std::string s = t;
    CHECK(s == "linear_attention" || s == "deepseek_sparse_attention", "unknown layer type " + s);
    m.attn_types.push_back(s == "linear_attention" ? AttnType::kKDA : AttnType::kMLA);
  }
  for (auto& t : c["mlp_layer_types"]) m.moe_layer.push_back(t.get<std::string>() == "sparse");
  CHECK((int)m.attn_types.size() == m.num_layers, "layer_types size mismatch");
  CHECK((int)m.moe_layer.size() == m.num_layers, "mlp_layer_types size mismatch");
  m.rms_eps = c["rms_norm_eps"];
  m.hc_mult = c["hc_mult"];
  m.hc_eps = c["hc_eps"];
  m.hc_iters = c["hc_sinkhorn_iters"];
  auto la = c["linear_attn_config"];
  m.kda_heads = la["num_heads"];
  m.kda_head_dim = la["head_dim"];
  m.kda_conv = la["short_conv_kernel_size"];
  m.kda_lower_bound = la["gate_lower_bound"];
  m.num_heads = c["num_attention_heads"];
  m.q_lora = c["q_lora_rank"];
  m.kv_lora = c["kv_lora_rank"];
  m.qk_nope = c["qk_nope_head_dim"];
  CHECK(c["qk_rope_head_dim"].get<int>() == 0, "only NoPE MLA is supported");
  m.v_head = c["v_head_dim"];
  m.idx_heads = c["index_n_heads"];
  m.idx_head_dim = c["index_head_dim"];
  m.idx_topk = c["index_topk"];
  m.idx_kpool = c["index_kpool"];
  CHECK(c.value("index_kpool_always_select_tail", true), "kpool tail selection required");
  m.inter = c["intermediate_size"];
  m.moe_inter = c["moe_intermediate_size"];
  m.n_experts = c["n_routed_experts"];
  m.n_shared = c["n_shared_experts"];
  m.top_k = c["num_experts_per_tok"];
  m.routed_scale = c["routed_scaling_factor"];
  m.swiglu_limit = c["swiglu_limit"];
  CHECK(c["n_group"].get<int>() == 1 && c["topk_group"].get<int>() == 1, "grouped routing");
  CHECK(c["scoring_func"].get<std::string>() == "sigmoid", "sigmoid routing expected");
  m.max_position = c["max_position_embeddings"];
  for (auto& e : c["eos_token_id"]) m.eos_ids.push_back(e);
  return m;
}

int ModelConfig::num_kda_layers() const {
  int n = 0;
  for (auto t : attn_types) n += t == AttnType::kKDA;
  return n;
}

int ModelConfig::num_mla_layers() const {
  int n = 0;
  for (auto t : attn_types) n += t == AttnType::kMLA;
  return n;
}

}  // namespace glm
