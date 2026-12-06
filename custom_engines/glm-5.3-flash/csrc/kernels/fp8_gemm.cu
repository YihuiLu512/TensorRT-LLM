// FP8 block-scaled GEMM (1x128 activation scales, 128x128 weight scales) on SM100 via CUTLASS.
// D[M, N] (bf16, row-major, ldd) = (SFA * A[M, K]) * (SFB * B[N, K])^T
#include "fp8_gemm.h"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace glm {
namespace k {

using namespace cute;

namespace {

template <int TileM, int TileN>
struct DenseCfg {
  using ElementA = cutlass::float_e4m3_t;
  using ElementB = cutlass::float_e4m3_t;
  using ElementD = cutlass::bfloat16_t;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;  // B^T is [K, N] col-major == B [N, K] row-major
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignA = 16, AlignB = 16, AlignD = 8;
  using Acc = float;
  using MmaTile = Shape<Int<TileM>, Int<TileN>, _128>;
  using Cluster = Shape<_1, _1, _1>;
  using ScaleConfig = cutlass::detail::Sm100BlockwiseScaleConfig<1, 128, 128, UMMA::Major::K,
                                                                 UMMA::Major::K>;
  using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, Acc, Acc, void, LayoutD, AlignD, ElementD,
      LayoutD, AlignD, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA,
      cute::tuple<LayoutA, LayoutSFA>, AlignA, ElementB, cute::tuple<LayoutB, LayoutSFB>, AlignB,
      Acc, MmaTile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::KernelScheduleSm100Blockwise>::CollectiveOp;
  using Kernel =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

template <typename Cfg>
void run_dense(const fp8* A, const float* sa, const fp8* B, const float* sb, bf16* D, int ldd,
               int M, int N, int K, void* workspace, size_t ws_bytes, cudaStream_t st) {
  using Gemm = typename Cfg::Gemm;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  auto sA = cutlass::make_cute_packed_stride(StrideA{}, make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(StrideB{}, make_shape(N, K, 1));
  StrideD sD = cutlass::make_cute_packed_stride(StrideD{}, make_shape(M, N, 1));
  cute::get<0>(sD) = ldd;
  auto lSFA = Cfg::ScaleConfig::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto lSFB = Cfg::ScaleConfig::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {reinterpret_cast<const typename Cfg::ElementA*>(A), sA,
       reinterpret_cast<const typename Cfg::ElementB*>(B), sB, sa, lSFA, sb, lSFB},
      {{}, nullptr, sD, reinterpret_cast<typename Cfg::ElementD*>(D), sD}};
  args.epilogue.thread.alpha = 1.f;
  args.epilogue.thread.beta = 0.f;
  Gemm gemm;
  auto status = gemm.can_implement(args);
  CHECK(status == cutlass::Status::kSuccess, "fp8 gemm cannot implement M=" + std::to_string(M) +
                                                 " N=" + std::to_string(N) +
                                                 " K=" + std::to_string(K));
  CHECK(Gemm::get_workspace_size(args) <= ws_bytes, "fp8 gemm workspace too small");
  status = gemm.initialize(args, workspace, st);
  CHECK(status == cutlass::Status::kSuccess, "fp8 gemm init failed");
  status = gemm.run(st);
  CHECK(status == cutlass::Status::kSuccess, "fp8 gemm run failed");
}

}  // namespace

void fp8_gemm(const fp8* A, const float* sa, const fp8* B, const float* sb, bf16* D, int ldd,
              int M, int N, int K, void* workspace, size_t ws_bytes, cudaStream_t st) {
  if (M == 0) return;
  if (M <= 64)
    run_dense<DenseCfg<64, 128>>(A, sa, B, sb, D, ldd, M, N, K, workspace, ws_bytes, st);
  else
    run_dense<DenseCfg<128, 128>>(A, sa, B, sb, D, ldd, M, N, K, workspace, ws_bytes, st);
}

}  // namespace k
}  // namespace glm
