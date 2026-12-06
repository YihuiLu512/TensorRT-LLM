// Grouped FP8 block-scaled GEMM over experts (CUTLASS SM100 ptr-array blockwise kernel).
// Per-expert arguments are filled on device from the expert offsets, so a launch is
// independent of the host and CUDA-graph capturable.
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "moe.h"

namespace glm {
namespace k {

using namespace cute;

namespace {

template <int TileM>
struct GroupedCfg {
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using ElementA = cutlass::float_e4m3_t;
  using ElementB = cutlass::float_e4m3_t;
  using ElementD = cutlass::bfloat16_t;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignA = 16, AlignB = 16, AlignD = 8;
  using Acc = float;
  using MmaTile = Shape<Int<TileM>, _128, _128>;
  using Cluster = Shape<_1, _1, _1>;
  using ScaleConfig = cutlass::detail::Sm100BlockwiseScaleConfig<1, 128, 128, UMMA::Major::K,
                                                                 UMMA::Major::K>;
  using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, Acc, Acc, void, LayoutD*, AlignD,
      ElementD, LayoutD*, AlignD, cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA,
      cute::tuple<LayoutA*, LayoutSFA*>, AlignA, ElementB, cute::tuple<LayoutB*, LayoutSFB*>,
      AlignB, Acc, MmaTile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideD = typename Gemm::GemmKernel::InternalStrideD;
  using UShape = typename ProblemShape::UnderlyingProblemShape;
};

template <typename Cfg>
__global__ void setup_kernel(typename Cfg::UShape* shapes, const typename Cfg::ElementA** pA,
                             const typename Cfg::ElementB** pB, const float** pSFA,
                             const float** pSFB, typename Cfg::ElementD** pD,
                             typename Cfg::LayoutSFA* lSFA, const int* offsets, const fp8* A,
                             const float* sa, const fp8* W, const float* sw, bf16* D, int E,
                             int N, int K) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const int off = offsets[e];
  const int m = offsets[e + 1] - off;
  shapes[e] = typename Cfg::UShape{m, N, K};
  pA[e] = reinterpret_cast<const typename Cfg::ElementA*>(A + (size_t)off * K);
  pSFA[e] = sa + (size_t)off * (K / 128);
  pB[e] = reinterpret_cast<const typename Cfg::ElementB*>(W + (size_t)e * N * K);
  pSFB[e] = sw + (size_t)e * (N / 128) * (K / 128);
  pD[e] = reinterpret_cast<typename Cfg::ElementD*>(D + (size_t)off * N);
  lSFA[e] = Cfg::ScaleConfig::tile_atom_to_shape_SFA(make_shape(m, N, K, 1));
}

template <typename Cfg>
struct Runner {
  using Gemm = typename Cfg::Gemm;
  int E, N, K;
  typename Cfg::UShape* shapes = nullptr;
  const typename Cfg::ElementA** pA = nullptr;
  const typename Cfg::ElementB** pB = nullptr;
  const float** pSFA = nullptr;
  const float** pSFB = nullptr;
  typename Cfg::ElementD** pD = nullptr;
  typename Cfg::StrideA* sA = nullptr;
  typename Cfg::StrideB* sB = nullptr;
  typename Cfg::StrideD* sD = nullptr;
  typename Cfg::LayoutSFA* lSFA = nullptr;
  typename Cfg::LayoutSFB* lSFB = nullptr;
  void* workspace = nullptr;
  Gemm gemm;

  template <typename T>
  static void dalloc(T*& p, size_t n) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
  }

  Runner(int E_, int N_, int K_, int device) : E(E_), N(N_), K(K_) {
    dalloc(shapes, E);
    dalloc(pA, E);
    dalloc(pB, E);
    dalloc(pSFA, E);
    dalloc(pSFB, E);
    dalloc(pD, E);
    dalloc(sA, E);
    dalloc(sB, E);
    dalloc(sD, E);
    dalloc(lSFA, E);
    dalloc(lSFB, E);
    std::vector<typename Cfg::StrideA> hA(E, cutlass::make_cute_packed_stride(
                                                 typename Cfg::StrideA{}, make_shape(1, K, 1)));
    std::vector<typename Cfg::StrideB> hB(E, cutlass::make_cute_packed_stride(
                                                 typename Cfg::StrideB{}, make_shape(N, K, 1)));
    std::vector<typename Cfg::StrideD> hD(E, cutlass::make_cute_packed_stride(
                                                 typename Cfg::StrideD{}, make_shape(1, N, 1)));
    std::vector<typename Cfg::LayoutSFB> hSFB(
        E, Cfg::ScaleConfig::tile_atom_to_shape_SFB(make_shape(1, N, K, 1)));
    CUDA_CHECK(cudaMemcpy(sA, hA.data(), E * sizeof(hA[0]), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sB, hB.data(), E * sizeof(hB[0]), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sD, hD.data(), E * sizeof(hD[0]), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lSFB, hSFB.data(), E * sizeof(hSFB[0]), cudaMemcpyHostToDevice));
    cutlass::KernelHardwareInfo hw;
    hw.device_id = device;
    hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGrouped,
        {E, shapes, nullptr},
        {pA, sA, pB, sB, pSFA, lSFA, pSFB, lSFB},
        {{}, nullptr, sD, pD, sD},
        hw};
    args.epilogue.thread.alpha = 1.f;
    args.epilogue.thread.beta = 0.f;
    size_t ws = Gemm::get_workspace_size(args);
    CUDA_CHECK(cudaMalloc(&workspace, std::max<size_t>(ws, 256)));
    auto status = gemm.initialize(args, workspace);
    CHECK(status == cutlass::Status::kSuccess, "grouped gemm init failed");
  }

  ~Runner() {
    for (void* p : {(void*)shapes, (void*)pA, (void*)pB, (void*)pSFA, (void*)pSFB, (void*)pD,
                    (void*)sA, (void*)sB, (void*)sD, (void*)lSFA, (void*)lSFB, workspace})
      cudaFree(p);
  }

  void run(const fp8* A, const float* sa, const fp8* W, const float* sw, bf16* D,
           const int* offsets, cudaStream_t st) {
    setup_kernel<Cfg><<<cdiv(E, 128), 128, 0, st>>>(shapes, pA, pB, pSFA, pSFB, pD, lSFA,
                                                    offsets, A, sa, W, sw, D, E, N, K);
    auto status = gemm.run(st);
    CHECK(status == cutlass::Status::kSuccess, "grouped gemm run failed");
  }
};

}  // namespace

struct MoeGroupedGemm::Impl {
  std::unique_ptr<Runner<GroupedCfg<128>>> r128;
  std::unique_ptr<Runner<GroupedCfg<64>>> r64;  // groups of few rows (decode-sized batches)
};

MoeGroupedGemm::MoeGroupedGemm(int num_experts, int N, int K, int max_rows, int device)
    : impl_(new Impl) {
  CHECK(N % 128 == 0 && K % 128 == 0, "grouped gemm needs 128-aligned N, K");
  (void)max_rows;
  impl_->r128 = std::make_unique<Runner<GroupedCfg<128>>>(num_experts, N, K, device);
  impl_->r64 = std::make_unique<Runner<GroupedCfg<64>>>(num_experts, N, K, device);
}

MoeGroupedGemm::~MoeGroupedGemm() = default;

void MoeGroupedGemm::run(const fp8* A, const float* sa, const fp8* W, const float* sw, bf16* D,
                         const int* offsets, cudaStream_t st, int tile_m) {
  if (tile_m == 64)
    impl_->r64->run(A, sa, W, sw, D, offsets, st);
  else
    impl_->r128->run(A, sa, W, sw, D, offsets, st);
}

}  // namespace k
}  // namespace glm
