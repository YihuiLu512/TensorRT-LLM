// Layout probe for crates/q36k/src/moe.rs and src/moe/{router,mxfp4,forward/autotune}.rs (see abi_probe.h), and the
// constants of the moe kernels mirrored there.
#include "../moe/moe.cu"
#include "../moe/mxfp4_prep.cu"
#include "../moe/router.cu"
#include "abi_probe.h"
#include "q36k/moe.h"

int main() {
#define S(T, R) Q36K_ABI_STRUCT("crate::moe::" #R, T)
#define F(T, R, f) Q36K_ABI_FIELD("crate::moe::" #R, T, f)
#define C(R, N) Q36K_ABI_CONST("crate::moe::" #R, N)
#define FA(T, R, f, rf) Q36K_ABI_FIELD_AS("crate::moe::" #R, T, f, #rf)
  using RP = q36k::moe::Params;
  S(RP, router::RouterTopkParams);
  F(RP, router::RouterTopkParams, x);
  F(RP, router::RouterTopkParams, w);
  F(RP, router::RouterTopkParams, packed);
  F(RP, router::RouterTopkParams, logits);
  F(RP, router::RouterTopkParams, xq);
  F(RP, router::RouterTopkParams, xsf);
  F(RP, router::RouterTopkParams, t);
  F(RP, router::RouterTopkParams, h);
  F(RP, router::RouterTopkParams, k);
  F(RP, router::RouterTopkParams, hist);
  F(RP, router::RouterTopkParams, expw);
  F(RP, router::RouterTopkParams, exp2perm);
  F(RP, router::RouterTopkParams, ns);
  using RT = q36k::moe::RouteParams;
  S(RT, router::RouterRouteParams);
  F(RT, router::RouterRouteParams, x);
  F(RT, router::RouterRouteParams, w);
  F(RT, router::RouterRouteParams, packed);
  F(RT, router::RouterRouteParams, logits);
  F(RT, router::RouterRouteParams, xq);
  F(RT, router::RouterRouteParams, xsf);
  F(RT, router::RouterRouteParams, expw);
  F(RT, router::RouterRouteParams, exp2perm);
  F(RT, router::RouterRouteParams, perm2tok);
  F(RT, router::RouterRouteParams, cta_batch);
  F(RT, router::RouterRouteParams, cta_limit);
  F(RT, router::RouterRouteParams, total_padded);
  F(RT, router::RouterRouteParams, non_exiting);
  F(RT, router::RouterRouteParams, t);
  F(RT, router::RouterRouteParams, k);
  F(RT, router::RouterRouteParams, ns);
  F(RT, router::RouterRouteParams, tile_log2);
  F(RT, router::RouterRouteParams, hist);
  using LP = q36k::moe::LogitsParams;
  S(LP, router::LogitsParams);
  F(LP, router::LogitsParams, logits);
  F(LP, router::LogitsParams, x);
  F(LP, router::LogitsParams, packed);
  F(LP, router::LogitsParams, expw);
  F(LP, router::LogitsParams, xq);
  F(LP, router::LogitsParams, xsf);
  F(LP, router::LogitsParams, hist);
  F(LP, router::LogitsParams, exp2perm);
  F(LP, router::LogitsParams, perm2tok);
  F(LP, router::LogitsParams, cta_batch);
  F(LP, router::LogitsParams, cta_limit);
  F(LP, router::LogitsParams, total_padded);
  F(LP, router::LogitsParams, non_exiting);
  F(LP, router::LogitsParams, t);
  F(LP, router::LogitsParams, k);
  F(LP, router::LogitsParams, ns);
  F(LP, router::LogitsParams, h);
  F(LP, router::LogitsParams, tpb);
  F(LP, router::LogitsParams, nb);
  F(LP, router::LogitsParams, tile_log2);
  using MP = q36k::mxfp4::Params;
  S(MP, mxfp4::Params);
  F(MP, mxfp4::Params, x);
  F(MP, mxfp4::Params, q);
  F(MP, mxfp4::Params, sf);
  F(MP, mxfp4::Params, sf_batch);
  F(MP, mxfp4::Params, rows);
  F(MP, mxfp4::Params, k);
  F(MP, mxfp4::Params, batches);
  S(q36k_moe_tune_shape, ForwardTuneShape);
  F(q36k_moe_tune_shape, ForwardTuneShape, num_experts);
  F(q36k_moe_tune_shape, ForwardTuneShape, top_k);
  F(q36k_moe_tune_shape, ForwardTuneShape, hidden);
  F(q36k_moe_tune_shape, ForwardTuneShape, inter);
  FA(q36k_moe_tune_shape, ForwardTuneShape, max_t, max_tokens);
  F(q36k_moe_tune_shape, ForwardTuneShape, quant);
  C(ROUTER_NUM_EXPERTS, q36k::moe::kE);
  C(crate::HIDDEN, q36k::moe::kRound);
  C(HIST_MAX_TOKENS, Q36K_MOE_HIST_MAX_T);
  C(HIST_INTS, Q36K_MOE_HIST_INTS);
  C(PREFETCH_HIST_THREADS, kHistThreads);
  C(router::ROUTER_ROUTE_CLUSTER, q36k::moe::kRouteCl);
  C(router::ROUTER_ROUTE_THREADS, q36k::moe::kRouteThreads);
  C(router::ROUTER_ROUTE_EXPERTS_PER_CTA, q36k::moe::kRouteEb);
  C(router::ROUTE_LOGITS_MAX_TILES, q36k::moe::kRouteLogitsMaxTiles);
  C(router::ROUTE_TOPK_THREADS, q36k::moe::kRlThreads);
  C(router::ROUTE_PERMUTE_THREADS, q36k::moe::kRpThreads);
  C(router::ROUTE_PERMUTE_GROUP, q36k::moe::kRpGroup);
  C(forward::autotune::LOGIT_SETS, kLogitSets);
  return 0;
}
