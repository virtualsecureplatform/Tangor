#include "tangor_ckks_ram_internal.hpp"

#if defined(USE_CUFHEPP) && defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && \
    !defined(CUFHE_USE_HIP)

#include <include/bootstrap_gpu.cuh>
#include <include/ckks_rns32_gpu.cuh>
#include <include/ckks_tutti_gpu.cuh>
#include <include/ckks_tutti_rns_gpu.cuh>
#include <include/error_gpu.cuh>
#include <include/keyswitch_gpu.cuh>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cufhe {
extern std::vector<TFHEpp::lvl0param::T*> ksk_devs;
}  // namespace cufhe

namespace Tangor {
namespace detail {

namespace {

using namespace cufhe::ckks_tutti;
using cufhe::CuSafeCall__;
using L = TFHEpp::lvl1param;
using L0 = TFHEpp::lvl0param;

static constexpr int kRamNBit = 10;
static constexpr int kRamN = 1 << kRamNBit;  // 1024
static_assert(L::n == kRamN && L::k == 1 && L::l == L::lₐ &&
              L::Bgbit == L::Bgₐbit);
static constexpr int kRamL = static_cast<int>(L::l);
static constexpr int kRamBgBit = static_cast<int>(L::Bgbit);
static constexpr int kRamRows = 2 * kRamL;
static constexpr std::size_t kTrlweElems = 2 * kRamN;
static constexpr std::size_t kLvl1Stride = kRamN + 1;
static constexpr std::size_t kLvl0Stride = L0::n + 1;
static constexpr std::size_t kTrgswStride = kRamRows * kTrlweElems;

// ---------------------------------------------------------------------------
// Shared per-GPU CKKSTuttiBooleanGpuLL13 instances
// ---------------------------------------------------------------------------
struct SharedTuttiGpuPool {
    std::mutex initMutex;
    unsigned deviceCount = 0;
    std::vector<std::unique_ptr<cufhe::CKKSTuttiBooleanGpuLL13>> engines;
    std::vector<std::unique_ptr<std::mutex>> deviceMutexes;
};

SharedTuttiGpuPool& tuttiGpuPool()
{
    static SharedTuttiGpuPool pool;
    return pool;
}

// ---------------------------------------------------------------------------
// Shared per-GPU CKKSRns32BooleanGpu instances (native 32-bit RNS CKKS)
// ---------------------------------------------------------------------------
struct Rns32EngineSet {
    unsigned deviceCount = 0;
    std::size_t maxSlots = 0;
    bool useCudaGraph = true;
    std::vector<std::unique_ptr<cufhe::CKKSRns32BooleanGpu>> engines;
    std::vector<std::unique_ptr<std::mutex>> deviceMutexes;
    std::vector<const void*> lastOutPtr;
    std::vector<const void*> lastInPtr;
    std::vector<std::size_t> lastCount;
};

struct SharedRns32GpuPool {
    std::mutex initMutex;
    std::shared_ptr<Rns32EngineSet> current;
};

SharedRns32GpuPool& rns32GpuPool()
{
    static SharedRns32GpuPool pool;
    return pool;
}

// CKKSRns32BooleanGpu uses cudaStreamCaptureModeGlobal when capturing a new
// CUDA Graph; serialize any uncached capture across the process.
std::mutex& rns32GraphCaptureMutex()
{
    static std::mutex m;
    return m;
}

void runRns32RefreshLocked(Rns32EngineSet& set, unsigned gpuIdx,
                           uint32_t* dOutTrlwe, const uint32_t* dInTlwe,
                           std::size_t count, cudaStream_t stream)
{
    const bool needsCapture =
        set.useCudaGraph && (set.lastOutPtr[gpuIdx] != dOutTrlwe ||
                             set.lastInPtr[gpuIdx] != dInTlwe ||
                             set.lastCount[gpuIdx] != count);
    if (needsCapture) {
        std::lock_guard<std::mutex> capLock(rns32GraphCaptureMutex());
        set.engines[gpuIdx]->refreshDeviceToTRLWE(
            dOutTrlwe, dInTlwe, kLvl1Stride, count, nullptr, stream);
        set.lastOutPtr[gpuIdx] = dOutTrlwe;
        set.lastInPtr[gpuIdx] = dInTlwe;
        set.lastCount[gpuIdx] = count;
    } else {
        set.engines[gpuIdx]->refreshDeviceToTRLWE(
            dOutTrlwe, dInTlwe, kLvl1Stride, count, nullptr, stream);
    }
}

// ---------------------------------------------------------------------------
// Length-1024 2-prime exact 30-bit NTT tables (p0 = 1073479681, p1 = 1071513601)
// ---------------------------------------------------------------------------
struct RamNtt1024Tables {
    PrimeConst p[2];
    uint32_t inv_p0_mod_p1 = 0;
    uint32_t inv_p0_mod_p1_q = 0;
    uint64_t M_mod_2_32 = 0;
    uint2* d_fwd_w2 = nullptr;
    uint2* d_inv_w2 = nullptr;
    bool initialized = false;
};

std::mutex g_ntt1024Mutex;
RamNtt1024Tables g_ntt1024[16];

const RamNtt1024Tables& getRamNtt1024(int gpuNum)
{
    if (gpuNum < 0 || gpuNum >= 16)
        throw std::invalid_argument("invalid GPU index for Tangor CKKS RAM");
    std::lock_guard<std::mutex> lock(g_ntt1024Mutex);
    auto& t = g_ntt1024[gpuNum];
    if (t.initialized) return t;

    CuSafeCall(cudaSetDevice(gpuNum));
    std::vector<uint2> h_fwd(2 * kRamN), h_inv(2 * kRamN);

    for (int pi = 0; pi < 2; ++pi) {
        const uint32_t p = kPrimeSpecs[pi].p;
        const uint32_t g = kPrimeSpecs[pi].g;
        PrimeConst pc{};
        pc.p = p;
        pc.p2 = 2u * p;
        pc.p_inv_neg = 0u - mod_inv_2_32(p);
        pc.r_mod_p = static_cast<uint32_t>((1ull << 32) % p);
        pc.r2_mod_p = static_cast<uint32_t>(
            (static_cast<uint64_t>(pc.r_mod_p) * pc.r_mod_p) % p);
        pc.inv_n = mod_inv_u32(kRamN, p);
        pc.inv_n_q =
            static_cast<uint32_t>((static_cast<uint64_t>(pc.inv_n) << 32) / p);
        pc.recip =
            static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) / p);
        t.p[pi] = pc;

        const uint32_t psi =
            static_cast<uint32_t>(mod_pow_u64(g, (p - 1) / (2 * kRamN), p));
        const uint32_t psi_inv = mod_inv_u32(psi, p);
        std::vector<uint32_t> pp(kRamN), ip(kRamN);
        pp[0] = 1u;
        ip[0] = 1u;
        for (int i = 1; i < kRamN; ++i) {
            pp[i] = static_cast<uint32_t>((uint64_t(pp[i - 1]) * psi) % p);
            ip[i] = static_cast<uint32_t>((uint64_t(ip[i - 1]) * psi_inv) % p);
        }
        for (int i = 0; i < kRamN; ++i) {
            const uint32_t br =
                bit_reverse_u32(static_cast<uint32_t>(i), kRamNBit);
            const uint32_t fw = pp[br];
            const uint32_t iw = ip[br];
            h_fwd[pi * kRamN + i] = make_uint2(
                fw, static_cast<uint32_t>((uint64_t(fw) << 32) / p));
            h_inv[pi * kRamN + i] = make_uint2(
                iw, static_cast<uint32_t>((uint64_t(iw) << 32) / p));
        }
    }

    const uint32_t p0 = kPrimeSpecs[0].p;
    const uint32_t p1 = kPrimeSpecs[1].p;
    t.inv_p0_mod_p1 = mod_inv_u32(p0 % p1, p1);
    t.inv_p0_mod_p1_q =
        static_cast<uint32_t>((uint64_t(t.inv_p0_mod_p1) << 32) / p1);
    t.M_mod_2_32 = (static_cast<uint64_t>(p0) * p1) & 0xffffffffull;

    CuSafeCall(cudaMalloc(&t.d_fwd_w2, h_fwd.size() * sizeof(uint2)));
    CuSafeCall(cudaMalloc(&t.d_inv_w2, h_inv.size() * sizeof(uint2)));
    CuSafeCall(cudaMemcpy(t.d_fwd_w2, h_fwd.data(),
                          h_fwd.size() * sizeof(uint2),
                          cudaMemcpyHostToDevice));
    CuSafeCall(cudaMemcpy(t.d_inv_w2, h_inv.data(),
                          h_inv.size() * sizeof(uint2),
                          cudaMemcpyHostToDevice));
    t.initialized = true;
    return t;
}

// ---------------------------------------------------------------------------
// Device length-1024 forward & inverse NTT + exact 2-prime CRT ExternalProduct
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ntt1024_fwd_reg(
    uint32_t r[8], uint32_t* __restrict__ smem, const uint2* __restrict__ w2,
    uint32_t p, uint32_t p2, int tid)
{
    {
        uint2 tw = __ldg(w2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) fwd_bfly(r[k], r[k + 4], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2 + 2), tw1 = __ldg(w2 + 3);
        fwd_bfly(r[0], r[2], tw0, p, p2);
        fwd_bfly(r[1], r[3], tw0, p, p2);
        fwd_bfly(r[4], r[6], tw1, p, p2);
        fwd_bfly(r[5], r[7], tw1, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 4 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) smem[tid + k * 128] = r[k];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base256 = warp * 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = smem[base256 + k * 32 + lane];

    {
        uint2 tw0 = __ldg(w2 + 8 + warp * 2 + 0);
        uint2 tw1 = __ldg(w2 + 8 + warp * 2 + 1);
        fwd_bfly(r[0], r[2], tw0, p, p2);
        fwd_bfly(r[1], r[3], tw0, p, p2);
        fwd_bfly(r[4], r[6], tw1, p, p2);
        fwd_bfly(r[5], r[7], tw1, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 16 + warp * 4 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh6 = lane >> 4;
    const int sh7 = lane >> 3;
    const int sh8 = lane >> 2;
    const int sh9 = lane >> 1;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t val = r[k];
        const int sub32 = warp * 8 + k;
        {
            uint2 tw = __ldg(w2 + 32 + sub32);
            uint32_t x = hi16 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 16);
            uint32_t res = hi16 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 64 + (sub32 << 1) + sh6);
            uint32_t x = hi8 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 8);
            uint32_t res = hi8 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 128 + (sub32 << 2) + sh7);
            uint32_t x = hi4 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 4);
            uint32_t res = hi4 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 256 + (sub32 << 3) + sh8);
            uint32_t x = hi2 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 2);
            uint32_t res = hi2 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 512 + (sub32 << 4) + sh9);
            uint32_t x = hi1 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 1);
            uint32_t res = hi1 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        if (val >= p) val -= p;
        r[k] = val;
    }
}

__device__ __forceinline__ void ntt1024_inv_reg(
    uint32_t r[8], uint32_t* __restrict__ smem, const uint2* __restrict__ w2,
    const PrimeConst& pc, int tid)
{
    const uint32_t p = pc.p, p2 = pc.p2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base256 = warp * 256;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh6 = lane >> 4;
    const int sh7 = lane >> 3;
    const int sh8 = lane >> 2;
    const int sh9 = lane >> 1;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t val = r[k];
        const int sub32 = warp * 8 + k;
        {
            uint2 tw = __ldg(w2 + 512 + (sub32 << 4) + sh9);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 1);
            uint32_t res = hi1 ? (peer + p2 - val) : (val + peer);
            if (!hi1) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 256 + (sub32 << 3) + sh8);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 2);
            uint32_t res = hi2 ? (peer + p2 - val) : (val + peer);
            if (!hi2) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 128 + (sub32 << 2) + sh7);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 4);
            uint32_t res = hi4 ? (peer + p2 - val) : (val + peer);
            if (!hi4) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 64 + (sub32 << 1) + sh6);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 8);
            uint32_t res = hi8 ? (peer + p2 - val) : (val + peer);
            if (!hi8) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 32 + sub32);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 16);
            uint32_t res = hi16 ? (peer + p2 - val) : (val + peer);
            if (!hi16) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        r[k] = val;
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 16 + warp * 4 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2 + 8 + warp * 2 + 0);
        uint2 tw1 = __ldg(w2 + 8 + warp * 2 + 1);
        inv_bfly(r[0], r[2], tw0, p, p2);
        inv_bfly(r[1], r[3], tw0, p, p2);
        inv_bfly(r[4], r[6], tw1, p, p2);
        inv_bfly(r[5], r[7], tw1, p, p2);
    }

    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) smem[base256 + k * 32 + lane] = r[k];
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = smem[tid + k * 128];

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 4 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2 + 2), tw1 = __ldg(w2 + 3);
        inv_bfly(r[0], r[2], tw0, p, p2);
        inv_bfly(r[1], r[3], tw0, p, p2);
        inv_bfly(r[4], r[6], tw1, p, p2);
        inv_bfly(r[5], r[7], tw1, p, p2);
    }
    {
        uint2 tw = __ldg(w2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            inv_bfly(r[k], r[k + 4], tw, p, p2);
            r[k] = mul_shoup_canon(r[k], pc.inv_n, pc.inv_n_q, p);
            r[k + 4] = mul_shoup_canon(r[k + 4], pc.inv_n, pc.inv_n_q, p);
        }
    }
}

__device__ __forceinline__ uint32_t crt2_u32(uint32_t r0, uint32_t r1,
                                             uint32_t p0, uint32_t p1,
                                             uint32_t inv_p0_p1,
                                             uint32_t inv_p0_p1_q,
                                             uint32_t M_mod_2_32)
{
    uint32_t r0_mod_p1 = (r0 >= p1) ? (r0 - p1) : r0;
    uint32_t diff = r1 + p1 - r0_mod_p1;
    uint32_t d1 = mul_shoup_canon(diff, inv_p0_p1, inv_p0_p1_q, p1);
    uint32_t val = r0 + p0 * d1;
    if (d1 > (p1 >> 1)) val -= M_mod_2_32;
    return val;
}

__device__ __forceinline__ void fused_extprod_1024(
    uint32_t out_a[8], uint32_t out_b[8], const uint32_t in_a[8],
    const uint32_t in_b[8], const uint32_t* __restrict__ trgsw_ntt_bit,
    uint32_t* __restrict__ smem, const uint2* __restrict__ fwd_w2,
    const uint2* __restrict__ inv_w2, const PrimeConst& pc0,
    const PrimeConst& pc1, uint32_t inv_p0_p1, uint32_t inv_p0_p1_q,
    uint32_t M_mod_2_32, int tid)
{
    constexpr uint32_t kBgMask = (1u << kRamBgBit) - 1u;
    constexpr int32_t kBgHalf = 1 << (kRamBgBit - 1);
    constexpr uint32_t kOffset = []() constexpr {
        uint32_t off = 1u << (32 - kRamL * kRamBgBit - 1);
        for (int r = 0; r < kRamL; ++r) {
            off += 1u << (32 - (r + 1) * kRamBgBit + kRamBgBit - 1);
        }
        return off;
    }();

    uint32_t a_off[8], b_off[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        a_off[k] = in_a[k] + kOffset;
        b_off[k] = in_b[k] + kOffset;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base256 = warp * 256;

    uint32_t res_p0_a[8], res_p0_b[8];

    for (int pi = 0; pi < 2; ++pi) {
        const PrimeConst pc = (pi == 0) ? pc0 : pc1;
        const uint32_t p = pc.p, p2 = pc.p2, pinv = pc.p_inv_neg;
        const uint2* __restrict__ fw2 = fwd_w2 + pi * kRamN;
        const uint2* __restrict__ iw2 = inv_w2 + pi * kRamN;
        const uint32_t* __restrict__ t_base =
            trgsw_ntt_bit + static_cast<size_t>(pi) * kRamRows * kTrlweElems;

        uint64_t acc_a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t acc_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int row = 0; row < kRamRows; ++row) {
            const bool is_b = (row >= kRamL);
            const int l_idx = is_b ? (row - kRamL) : row;
            const int shift = 32 - (l_idx + 1) * kRamBgBit;

            uint32_t r[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t src_w = is_b ? b_off[k] : a_off[k];
                int32_t dig =
                    static_cast<int32_t>((src_w >> shift) & kBgMask) - kBgHalf;
                r[k] = (dig >= 0) ? static_cast<uint32_t>(dig)
                                  : (p - static_cast<uint32_t>(-dig));
            }
            if (row > 0) __syncthreads();
            ntt1024_fwd_reg(r, smem, fw2, p, p2, tid);

            const uint32_t* __restrict__ k_a =
                t_base + (static_cast<size_t>(row) * 2 + 0) * kRamN + base256;
            const uint32_t* __restrict__ k_b =
                t_base + (static_cast<size_t>(row) * 2 + 1) * kRamN + base256;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int pos = k * 32 + lane;
                acc_a[k] += static_cast<uint64_t>(r[k]) * __ldg(k_a + pos);
                acc_b[k] += static_cast<uint64_t>(r[k]) * __ldg(k_b + pos);
            }
        }

        uint32_t ra[8], rb[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ra[k] = mont_reduce_sum8(acc_a[k], p, p2, pinv);
            rb[k] = mont_reduce_sum8(acc_b[k], p, p2, pinv);
        }
        ntt1024_inv_reg(ra, smem, iw2, pc, tid);
        ntt1024_inv_reg(rb, smem, iw2, pc, tid);

        if (pi == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                res_p0_a[k] = ra[k];
                res_p0_b[k] = rb[k];
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                out_a[k] = crt2_u32(res_p0_a[k], ra[k], pc0.p, pc1.p, inv_p0_p1,
                                    inv_p0_p1_q, M_mod_2_32);
                out_b[k] = crt2_u32(res_p0_b[k], rb[k], pc0.p, pc1.p, inv_p0_p1,
                                    inv_p0_p1_q, M_mod_2_32);
            }
        }
    }
}

__global__ void tangor_trgsw_to_ntt1024_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ in_trgsw,
    size_t trgsw_stride, int num_bits, const uint2* __restrict__ fwd_w2,
    PrimeConst pc0, PrimeConst pc1)
{
    __shared__ uint32_t smem[kRamN];
    const int p_idx = blockIdx.y;
    const PrimeConst pc = (p_idx == 0) ? pc0 : pc1;
    const uint2* __restrict__ w2 = fwd_w2 + p_idx * kRamN;

    const int poly_id = blockIdx.x;
    const int bit = poly_id / (kRamRows * 2);
    if (bit >= num_bits) return;
    const int rem = poly_id - bit * (kRamRows * 2);
    const int row = rem >> 1;
    const int comp = rem & 1;

    const uint32_t* __restrict__ src =
        in_trgsw + static_cast<size_t>(bit) * trgsw_stride +
        (static_cast<size_t>(row) * 2 + comp) * kRamN;

    const int tid = threadIdx.x;
    uint32_t r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int32_t s = static_cast<int32_t>(src[tid + k * 128]);
        if (s >= 0) {
            uint32_t u = static_cast<uint32_t>(s);
            r[k] = (u >= pc.p2) ? (u - pc.p2)
                                : ((u >= pc.p) ? (u - pc.p) : u);
        } else {
            uint32_t mag = static_cast<uint32_t>(-static_cast<int64_t>(s));
            uint32_t mod = (mag >= pc.p2) ? (mag - pc.p2)
                                          : ((mag >= pc.p) ? (mag - pc.p) : mag);
            r[k] = (mod == 0u) ? 0u : (pc.p - mod);
        }
    }

    ntt1024_fwd_reg(r, smem, w2, pc.p, pc.p2, tid);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* __restrict__ dst =
        out_ntt +
        (((static_cast<size_t>(bit) * 2 + p_idx) * kRamRows + row) * 2 + comp) *
            kRamN;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dst[warp * 256 + k * 32 + lane] =
            mul_mont(r[k], pc.r2_mod_p, pc.p, pc.p_inv_neg);
    }
}

// Multi-bit batched CMUX read tree level:
// Grid: dim3(nodes, dataWidth), Block: 128 threads
__global__ __launch_bounds__(128, 4) void tangor_ram_cmux_read_level_kernel(
    uint32_t* __restrict__ out_trlwe, size_t out_plane_nodes,
    const uint32_t* __restrict__ in_trlwe, size_t in_plane_nodes,
    const uint32_t* __restrict__ trgsw_ntt_bit, int nodes,
    const uint2* __restrict__ fwd_w2, const uint2* __restrict__ inv_w2,
    PrimeConst pc0, PrimeConst pc1, uint32_t inv_p0_p1, uint32_t inv_p0_p1_q,
    uint32_t M_mod_2_32)
{
    __shared__ uint32_t smem[kRamN];
    const int node = blockIdx.x;
    const int plane = blockIdx.y;
    if (node >= nodes) return;
    const int tid = threadIdx.x;

    const uint32_t* __restrict__ plane_in =
        in_trlwe + static_cast<size_t>(plane) * in_plane_nodes * kTrlweElems;
    const uint32_t* __restrict__ c0 =
        plane_in + static_cast<size_t>(2 * node) * kTrlweElems;
    const uint32_t* __restrict__ c1 =
        plane_in + static_cast<size_t>(2 * node + 1) * kTrlweElems;

    uint32_t c0_a[8], c0_b[8], diff_a[8], diff_b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        c0_a[k] = c0[idx];
        c0_b[k] = c0[kRamN + idx];
        diff_a[k] = c1[idx] - c0_a[k];
        diff_b[k] = c1[kRamN + idx] - c0_b[k];
    }

    uint32_t ep_a[8], ep_b[8];
    fused_extprod_1024(ep_a, ep_b, diff_a, diff_b, trgsw_ntt_bit, smem, fwd_w2,
                       inv_w2, pc0, pc1, inv_p0_p1, inv_p0_p1_q, M_mod_2_32,
                       tid);

    uint32_t* __restrict__ dst =
        out_trlwe +
        (static_cast<size_t>(plane) * out_plane_nodes + node) * kTrlweElems;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        dst[idx] = c0_a[k] + ep_a[k];
        dst[kRamN + idx] = c0_b[k] + ep_b[k];
    }
}

// Multi-bit batched Demux write tree level:
// Grid: dim3(nodes, dataWidth), Block: 128 threads
__global__ __launch_bounds__(128, 4) void tangor_ram_demux_write_level_kernel(
    uint32_t* __restrict__ tree, size_t cells_per_plane,
    const uint32_t* __restrict__ trgsw_ntt_bit, int nodes, int stride,
    const uint2* __restrict__ fwd_w2, const uint2* __restrict__ inv_w2,
    PrimeConst pc0, PrimeConst pc1, uint32_t inv_p0_p1, uint32_t inv_p0_p1_q,
    uint32_t M_mod_2_32)
{
    __shared__ uint32_t smem[kRamN];
    const int node = blockIdx.x;
    const int plane = blockIdx.y;
    if (node >= nodes) return;
    const int tid = threadIdx.x;

    uint32_t* __restrict__ plane_tree =
        tree + static_cast<size_t>(plane) * cells_per_plane * kTrlweElems;
    uint32_t* __restrict__ p_zero =
        plane_tree + static_cast<size_t>(2 * node * stride) * kTrlweElems;
    uint32_t* __restrict__ p_one =
        plane_tree + static_cast<size_t>((2 * node + 1) * stride) * kTrlweElems;

    uint32_t z_a[8], z_b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        z_a[k] = p_zero[idx];
        z_b[k] = p_zero[kRamN + idx];
    }

    uint32_t one_a[8], one_b[8];
    fused_extprod_1024(one_a, one_b, z_a, z_b, trgsw_ntt_bit, smem, fwd_w2,
                       inv_w2, pc0, pc1, inv_p0_p1, inv_p0_p1_q, M_mod_2_32,
                       tid);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = tid + k * 128;
        p_one[idx] = one_a[k];
        p_one[kRamN + idx] = one_b[k];
        p_zero[idx] = z_a[k] - one_a[k];
        p_zero[kRamN + idx] = z_b[k] - one_b[k];
    }
}

// Batched SampleExtractIndex(0): `count` contiguous TRLWE<lvl1param> -> TLWE<lvl1param>
__global__ void tangor_ram_sample_extract0_batch_kernel(
    uint32_t* __restrict__ out_tlwe, const uint32_t* __restrict__ in_trlwe,
    int count)
{
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const uint32_t* __restrict__ src =
        in_trlwe + static_cast<size_t>(idx) * kTrlweElems;
    uint32_t* __restrict__ dst =
        out_tlwe + static_cast<size_t>(idx) * kLvl1Stride;
    for (int m = threadIdx.x; m < kRamN; m += blockDim.x) {
        dst[m] = (m == 0) ? src[0] : (0u - src[kRamN - m]);
    }
    if (threadIdx.x == 0) dst[kRamN] = src[kRamN];
}

// Initialize demux root for each bit-plane: tree[w * cells + 0] = value[w] - selected[w]
__global__ void tangor_ram_sub_trlwe_batch_kernel(
    uint32_t* __restrict__ tree, size_t cells_per_plane,
    const uint32_t* __restrict__ value, const uint32_t* __restrict__ selected,
    int data_width)
{
    const int w = blockIdx.x;
    if (w >= data_width) return;
    uint32_t* __restrict__ dst =
        tree + static_cast<size_t>(w) * cells_per_plane * kTrlweElems;
    const uint32_t* __restrict__ a = value + static_cast<size_t>(w) * kTrlweElems;
    const uint32_t* __restrict__ b =
        selected + static_cast<size_t>(w) * kTrlweElems;
    for (int i = threadIdx.x; i < static_cast<int>(kTrlweElems); i += blockDim.x) {
        dst[i] = a[i] - b[i];
    }
}

// Finalize demux write across all W * cells: add tree[idx] + memory[idx] and SampleExtract(0)
__global__ void tangor_ram_demux_add_extract_batch_kernel(
    uint32_t* __restrict__ updated_tlwe, const uint32_t* __restrict__ tree,
    const uint32_t* __restrict__ memory, int total_cells)
{
    const int cell = blockIdx.x;
    if (cell >= total_cells) return;
    const uint32_t* __restrict__ t_a =
        tree + static_cast<size_t>(cell) * kTrlweElems;
    const uint32_t* __restrict__ m_a =
        memory + static_cast<size_t>(cell) * kTrlweElems;
    uint32_t* __restrict__ dst =
        updated_tlwe + static_cast<size_t>(cell) * kLvl1Stride;

    for (int m = threadIdx.x; m < kRamN; m += blockDim.x) {
        if (m == 0) {
            dst[0] = t_a[0] + m_a[0];
        } else {
            const int idx = kRamN - m;
            dst[m] = 0u - (t_a[idx] + m_a[idx]);
        }
    }
    if (threadIdx.x == 0) {
        dst[kRamN] = t_a[kRamN] + m_a[kRamN];
    }
}

// Batched GPU KeySwitch: TLWE<lvl1param> -> TLWE<lvl0param>
__global__ void tangor_ram_ks_lvl10_batch_kernel(
    L0::T* __restrict__ out_lvl0, size_t out_stride,
    const L::T* __restrict__ in_lvl1, size_t in_stride, int count,
    const L0::T* __restrict__ ksk)
{
    using P = TFHEpp::lvl10param;
    constexpr int first =
        cufhe::use_subset_key_switch<P> ? P::targetP::k * P::targetP::n : 0;
    constexpr int kcount = P::domainP::k * P::domainP::n - first;
    __shared__ uint32_t sh_rows[kcount * P::t + 1];

    const int idx = blockIdx.x;
    if (idx >= count) return;
    cufhe::KeySwitchPrepared32<P, 256, false>(
        out_lvl0 + static_cast<size_t>(idx) * out_stride,
        in_lvl1 + static_cast<size_t>(idx) * in_stride, ksk, sh_rows);
}

void enablePeerAccessBetweenGpus(unsigned count)
{
    for (unsigned i = 0; i < count; ++i) {
        CuSafeCall(cudaSetDevice(static_cast<int>(i)));
        for (unsigned j = 0; j < count; ++j) {
            if (i == j) continue;
            int canAccess = 0;
            if (cudaDeviceCanAccessPeer(&canAccess, static_cast<int>(i),
                                        static_cast<int>(j)) == cudaSuccess &&
                canAccess) {
                cudaError_t err =
                    cudaDeviceEnablePeerAccess(static_cast<int>(j), 0);
                if (err != cudaSuccess) {
                    // Always clear the sticky CUDA error (including
                    // cudaErrorPeerAccessAlreadyEnabled) so subsequent
                    // CuCheckError() checks do not observe a stale status.
                    (void)cudaGetLastError();
                }
            }
        }
    }
}

}  // namespace

void uploadTuttiKeyToGpus(const TuttiRefreshKey& key, unsigned cudaDevices)
{
    int available = 0;
    CuSafeCall(cudaGetDeviceCount(&available));
    if (available <= 0 || cudaDevices == 0)
        throw std::runtime_error("No CUDA device available for TUTTI key");
    const unsigned count =
        std::min<unsigned>(cudaDevices, static_cast<unsigned>(available));

    auto& pool = tuttiGpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    pool.engines.clear();
    pool.deviceMutexes.clear();
    pool.engines.reserve(count);
    pool.deviceMutexes.reserve(count);
    enablePeerAccessBetweenGpus(count);
    for (unsigned d = 0; d < count; ++d) {
        pool.engines.push_back(std::make_unique<cufhe::CKKSTuttiBooleanGpuLL13>(
            key, static_cast<int>(d)));
        pool.deviceMutexes.push_back(std::make_unique<std::mutex>());
    }
    pool.deviceCount = count;
}

void clearTuttiGpuState()
{
    auto& pool = tuttiGpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    pool.engines.clear();
    pool.deviceMutexes.clear();
    pool.deviceCount = 0;
}

bool hasTuttiGpuState()
{
    auto& pool = tuttiGpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    return !pool.engines.empty();
}

unsigned tuttiGpuStateDeviceCount()
{
    auto& pool = tuttiGpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    return pool.deviceCount;
}

void initializeRns32Gpus(const TFHEpp::Key<TFHEpp::lvl1param>& lvl1Key,
                         unsigned cudaDevices, std::size_t maxSlots,
                         bool useCudaGraph)
{
    int available = 0;
    CuSafeCall(cudaGetDeviceCount(&available));
    if (available <= 0 || cudaDevices == 0)
        throw std::runtime_error("No CUDA device available for RNS32 CKKS");
    const unsigned count =
        std::min<unsigned>(cudaDevices, static_cast<unsigned>(available));

    auto set = std::make_shared<Rns32EngineSet>();
    set->deviceCount = count;
    set->maxSlots = maxSlots;
    set->useCudaGraph = useCudaGraph;
    set->engines.reserve(count);
    set->deviceMutexes.reserve(count);
    set->lastOutPtr.assign(count, nullptr);
    set->lastInPtr.assign(count, nullptr);
    set->lastCount.assign(count, 0);

    if (count > 1) enablePeerAccessBetweenGpus(count);
    for (unsigned d = 0; d < count; ++d) {
        set->engines.push_back(std::make_unique<cufhe::CKKSRns32BooleanGpu>(
            lvl1Key, maxSlots, useCudaGraph, static_cast<int>(d)));
        set->deviceMutexes.push_back(std::make_unique<std::mutex>());
    }

    auto& pool = rns32GpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    pool.current = std::move(set);
}

void ensureRns32GpuEngines(const TFHEpp::Key<TFHEpp::lvl1param>& lvl1Key,
                           unsigned cudaDevices, std::size_t maxSlots,
                           bool useCudaGraph)
{
    int available = 0;
    CuSafeCall(cudaGetDeviceCount(&available));
    if (available <= 0 || cudaDevices == 0)
        throw std::runtime_error("No CUDA device available for RNS32 CKKS");
    const unsigned count =
        std::min<unsigned>(cudaDevices, static_cast<unsigned>(available));

    {
        auto& pool = rns32GpuPool();
        std::lock_guard<std::mutex> lock(pool.initMutex);
        if (pool.current && pool.current->deviceCount >= count &&
            pool.current->maxSlots == maxSlots &&
            pool.current->useCudaGraph == useCudaGraph) {
            return;
        }
    }
    initializeRns32Gpus(lvl1Key, count, maxSlots, useCudaGraph);
}

void clearRns32GpuState()
{
    auto& pool = rns32GpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    pool.current.reset();
}

bool hasRns32GpuState()
{
    auto& pool = rns32GpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    return pool.current != nullptr && !pool.current->engines.empty();
}

unsigned rns32GpuStateDeviceCount()
{
    auto& pool = rns32GpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    return pool.current ? pool.current->deviceCount : 0u;
}

std::size_t rns32GpuStateMaxSlots()
{
    auto& pool = rns32GpuPool();
    std::lock_guard<std::mutex> lock(pool.initMutex);
    return pool.current ? pool.current->maxSlots : 0u;
}

struct GpuMultiBitRam::Impl {
    std::size_t addressWidth = 0;
    std::size_t cells = 1;
    std::size_t dataWidth = 0;
    std::size_t wrenWidth = 1;
    std::size_t totalCells = 0;
    GpuRamRefreshMode refreshMode = GpuRamRefreshMode::Tfhe;
    std::shared_ptr<Rns32EngineSet> rns32Set;
    unsigned gpuCount = 1;
    int primaryGpu = 0;
    const RamNtt1024Tables* ntt = nullptr;
    cudaStream_t stream = nullptr;

    // Primary GPU memory
    uint32_t* d_memory = nullptr;        // [W * cells * 2048]
    uint32_t* d_tree = nullptr;          // [W * cells * 2048]
    uint32_t* d_read_a = nullptr;        // [W * (cells/2) * 2048]
    uint32_t* d_read_b = nullptr;        // [W * (cells/4) * 2048]
    uint32_t* d_selected = nullptr;      // [W * 2048]
    uint32_t* d_value = nullptr;         // [W * 2048]
    uint32_t* d_read_tlwe = nullptr;     // [W * 1025]
    uint32_t* d_updated_tlwe = nullptr;  // [W * cells * 1025]
    uint32_t* d_rns32_tlwe = nullptr;    // [maxSlots * 1025] (multi-chunk RNS32 on GPU 0)
    uint32_t* d_rns32_trlwe = nullptr;   // [maxSlots * 2048] (multi-chunk RNS32 on GPU 0)
    L0::T* d_addr_lvl0 = nullptr;        // [max(1, A) * lvl0_stride]
    L0::T* d_read_lvl0 = nullptr;        // [W * lvl0_stride]
    L0::T* d_wren_lvl0 = nullptr;        // [W * lvl0_stride] (expanded per bit)
    L0::T* d_wdata_lvl0 = nullptr;       // [W * lvl0_stride]
    L0::T* d_tfhe_lvl0 = nullptr;        // [W * cells * lvl0_stride] (only for GPU_TFHE)
    uint32_t* d_selectors_raw = nullptr; // [max(1, A) * kTrgswStride]
    uint32_t* d_selectors_ntt = nullptr; // [max(1, A) * 2 * kTrgswStride]

    // Pinned host staging for fast small wire transfers and memory sync
    L0::T* h_addr_lvl0 = nullptr;
    L0::T* h_read_lvl0 = nullptr;
    L0::T* h_wren_lvl0 = nullptr;
    L0::T* h_wdata_lvl0 = nullptr;

    // Secondary GPU scratch for multi-GPU RNS32/TUTTI/TFHE refresh
    struct PeerScratch {
        int gpu = 0;
        cudaStream_t stream = nullptr;
        uint32_t* d_tlwe = nullptr;   // [batch * 1025]
        uint32_t* d_trlwe = nullptr;  // [batch * 2048]
        L0::T* d_lvl0 = nullptr;      // [batch * lvl0_stride] (only for GPU_TFHE)
    };
    std::vector<PeerScratch> peers;
    cudaEvent_t readyForRefreshEvent = nullptr;

    ~Impl()
    {
        for (auto& p : peers) {
            cudaSetDevice(p.gpu);
            if (p.d_tlwe) cudaFree(p.d_tlwe);
            if (p.d_trlwe) cudaFree(p.d_trlwe);
            if (p.d_lvl0) cudaFree(p.d_lvl0);
            if (p.stream) cudaStreamDestroy(p.stream);
        }
        cudaSetDevice(primaryGpu);
        if (readyForRefreshEvent) cudaEventDestroy(readyForRefreshEvent);
        if (d_memory) cudaFree(d_memory);
        if (d_tree) cudaFree(d_tree);
        if (d_read_a) cudaFree(d_read_a);
        if (d_read_b) cudaFree(d_read_b);
        if (d_selected) cudaFree(d_selected);
        if (d_value) cudaFree(d_value);
        if (d_read_tlwe) cudaFree(d_read_tlwe);
        if (d_updated_tlwe) cudaFree(d_updated_tlwe);
        if (d_rns32_tlwe) cudaFree(d_rns32_tlwe);
        if (d_rns32_trlwe) cudaFree(d_rns32_trlwe);
        if (d_addr_lvl0) cudaFree(d_addr_lvl0);
        if (d_read_lvl0) cudaFree(d_read_lvl0);
        if (d_wren_lvl0) cudaFree(d_wren_lvl0);
        if (d_wdata_lvl0) cudaFree(d_wdata_lvl0);
        if (d_tfhe_lvl0) cudaFree(d_tfhe_lvl0);
        if (d_selectors_raw) cudaFree(d_selectors_raw);
        if (d_selectors_ntt) cudaFree(d_selectors_ntt);
        if (h_addr_lvl0) cudaFreeHost(h_addr_lvl0);
        if (h_read_lvl0) cudaFreeHost(h_read_lvl0);
        if (h_wren_lvl0) cudaFreeHost(h_wren_lvl0);
        if (h_wdata_lvl0) cudaFreeHost(h_wdata_lvl0);
        if (stream) cudaStreamDestroy(stream);
    }
};

GpuMultiBitRam::GpuMultiBitRam(std::size_t addressWidth, std::size_t dataWidth,
                               std::size_t wrenWidth,
                               GpuRamRefreshMode refreshMode,
                               unsigned cudaDevices, std::size_t rns32MaxSlots)
    : impl_(std::make_unique<Impl>())
{
    int available = 0;
    CuSafeCall(cudaGetDeviceCount(&available));
    if (available <= 0 || cudaDevices == 0)
        throw std::runtime_error("GpuMultiBitRam requires at least 1 CUDA GPU");

    unsigned activeGpus =
        std::min<unsigned>(cudaDevices, static_cast<unsigned>(available));
    if (refreshMode == GpuRamRefreshMode::Rns32) {
        auto& pool = rns32GpuPool();
        std::lock_guard<std::mutex> lock(pool.initMutex);
        if (!pool.current || pool.current->deviceCount == 0) {
            throw std::runtime_error(
                "GpuMultiBitRam with RNS32 refresh requires initialized RNS32 "
                "GPU engines");
        }
        if (rns32MaxSlots > 0 && pool.current->maxSlots != rns32MaxSlots) {
            throw std::runtime_error(
                "GpuMultiBitRam RNS32 engine slot-count mismatch");
        }
        impl_->rns32Set = pool.current;
        activeGpus = std::min(activeGpus, impl_->rns32Set->deviceCount);
    } else if (refreshMode == GpuRamRefreshMode::Tutti) {
        const unsigned tuttiGpus = tuttiGpuStateDeviceCount();
        if (tuttiGpus == 0)
            throw std::runtime_error(
                "GpuMultiBitRam with TUTTI refresh requires uploaded TUTTI GPU "
                "keys");
        activeGpus = std::min(activeGpus, tuttiGpus);
    }

    impl_->addressWidth = addressWidth;
    impl_->cells = std::size_t{1} << addressWidth;
    impl_->dataWidth = dataWidth;
    impl_->wrenWidth = wrenWidth;
    impl_->totalCells = dataWidth * impl_->cells;
    impl_->refreshMode = refreshMode;
    impl_->gpuCount = activeGpus;
    impl_->primaryGpu = 0;

    if (activeGpus > 1) enablePeerAccessBetweenGpus(activeGpus);

    CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    impl_->ntt = &getRamNtt1024(impl_->primaryGpu);
    CuSafeCall(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
    CuSafeCall(cudaEventCreateWithFlags(&impl_->readyForRefreshEvent,
                                        cudaEventDisableTiming));

    const std::size_t W = dataWidth;
    const std::size_t cells = impl_->cells;
    const std::size_t total = impl_->totalCells;
    const std::size_t A = std::max<std::size_t>(1, addressWidth);

    CuSafeCall(cudaMalloc(&impl_->d_memory, total * kTrlweElems * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_tree, total * kTrlweElems * sizeof(uint32_t)));
    if (addressWidth >= 2) {
        CuSafeCall(cudaMalloc(&impl_->d_read_a,
                              W * (cells / 2) * kTrlweElems * sizeof(uint32_t)));
        CuSafeCall(cudaMalloc(
            &impl_->d_read_b,
            W * std::max<std::size_t>(1, cells / 4) * kTrlweElems * sizeof(uint32_t)));
    }
    CuSafeCall(cudaMalloc(&impl_->d_selected, W * kTrlweElems * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_value, W * kTrlweElems * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_read_tlwe, W * kLvl1Stride * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_updated_tlwe,
                          total * kLvl1Stride * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_addr_lvl0, A * kLvl0Stride * sizeof(L0::T)));
    CuSafeCall(cudaMalloc(&impl_->d_read_lvl0, W * kLvl0Stride * sizeof(L0::T)));
    CuSafeCall(cudaMalloc(&impl_->d_wren_lvl0, W * kLvl0Stride * sizeof(L0::T)));
    CuSafeCall(cudaMalloc(&impl_->d_wdata_lvl0, W * kLvl0Stride * sizeof(L0::T)));
    if (refreshMode == GpuRamRefreshMode::Tfhe) {
        CuSafeCall(cudaMalloc(&impl_->d_tfhe_lvl0,
                              total * kLvl0Stride * sizeof(L0::T)));
    }
    if (addressWidth > 0) {
        CuSafeCall(cudaMalloc(&impl_->d_selectors_raw,
                              addressWidth * kTrgswStride * sizeof(uint32_t)));
        CuSafeCall(cudaMalloc(&impl_->d_selectors_ntt,
                              addressWidth * 2 * kTrgswStride * sizeof(uint32_t)));
    }

    CuSafeCall(cudaHostAlloc(&impl_->h_addr_lvl0,
                             A * kLvl0Stride * sizeof(L0::T),
                             cudaHostAllocPortable));
    CuSafeCall(cudaHostAlloc(&impl_->h_read_lvl0,
                             W * kLvl0Stride * sizeof(L0::T),
                             cudaHostAllocPortable));
    CuSafeCall(cudaHostAlloc(&impl_->h_wren_lvl0,
                             W * kLvl0Stride * sizeof(L0::T),
                             cudaHostAllocPortable));
    CuSafeCall(cudaHostAlloc(&impl_->h_wdata_lvl0,
                             W * kLvl0Stride * sizeof(L0::T),
                             cudaHostAllocPortable));

    // Allocate peer scratch buffers on secondary GPUs when multi-GPU refresh applies.
    std::size_t peerBatchCap = 0;
    unsigned peerGpusToAlloc = 0;
    if (refreshMode == GpuRamRefreshMode::Rns32) {
        const std::size_t kBatch = impl_->rns32Set->maxSlots;
        const std::size_t numChunks = (total + kBatch - 1) / kBatch;
        const unsigned usedGpus = static_cast<unsigned>(
            std::min<std::size_t>(numChunks, activeGpus));
        peerBatchCap = kBatch;
        if (usedGpus > 1) peerGpusToAlloc = usedGpus - 1;
        if (numChunks > usedGpus) {
            CuSafeCall(cudaMalloc(&impl_->d_rns32_tlwe,
                                  kBatch * kLvl1Stride * sizeof(uint32_t)));
            CuSafeCall(cudaMalloc(&impl_->d_rns32_trlwe,
                                  kBatch * kTrlweElems * sizeof(uint32_t)));
            CuSafeCall(cudaMemsetAsync(impl_->d_rns32_tlwe, 0,
                                       kBatch * kLvl1Stride * sizeof(uint32_t),
                                       impl_->stream));
        }
    } else if (refreshMode == GpuRamRefreshMode::Tutti) {
        constexpr std::size_t kBatch = cufhe::CKKSTuttiBooleanGpuLL13::batch;
        const std::size_t numChunks = (total + kBatch - 1) / kBatch;
        const unsigned usedGpus = static_cast<unsigned>(
            std::min<std::size_t>(numChunks, activeGpus));
        peerBatchCap = kBatch;
        if (usedGpus > 1) peerGpusToAlloc = usedGpus - 1;
    } else {
        peerBatchCap = (total + activeGpus - 1) / activeGpus;
        if (activeGpus > 1 && total >= 512) peerGpusToAlloc = activeGpus - 1;
    }

    if (peerGpusToAlloc > 0) {
        impl_->peers.reserve(peerGpusToAlloc);
        for (unsigned g = 1; g <= peerGpusToAlloc; ++g) {
            Impl::PeerScratch peer;
            peer.gpu = static_cast<int>(g);
            CuSafeCall(cudaSetDevice(peer.gpu));
            CuSafeCall(cudaStreamCreateWithFlags(&peer.stream,
                                                 cudaStreamNonBlocking));
            CuSafeCall(cudaMalloc(&peer.d_tlwe,
                                  peerBatchCap * kLvl1Stride * sizeof(uint32_t)));
            CuSafeCall(cudaMalloc(&peer.d_trlwe,
                                  peerBatchCap * kTrlweElems * sizeof(uint32_t)));
            if (refreshMode == GpuRamRefreshMode::Rns32) {
                CuSafeCall(cudaMemsetAsync(
                    peer.d_tlwe, 0,
                    peerBatchCap * kLvl1Stride * sizeof(uint32_t),
                    peer.stream));
            }
            if (refreshMode == GpuRamRefreshMode::Tfhe) {
                CuSafeCall(cudaMalloc(&peer.d_lvl0,
                                      peerBatchCap * kLvl0Stride * sizeof(L0::T)));
            }
            impl_->peers.push_back(peer);
        }
        CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    }

    // Pre-capture RNS32 CUDA Graphs sequentially across active GPUs before
    // uploading initial cells so hot-path multi-GPU refreshes only replay graphs.
    if (refreshMode == GpuRamRefreshMode::Rns32 &&
        impl_->rns32Set->useCudaGraph) {
        auto& set = *impl_->rns32Set;
        const std::size_t kBatch = set.maxSlots;
        const std::size_t numChunks = (total + kBatch - 1) / kBatch;
        const std::size_t usedGpus =
            std::min<std::size_t>(numChunks, impl_->peers.size() + 1);
        const bool multiChunkPerGpu = (numChunks > usedGpus);

        CuSafeCall(cudaSetDevice(impl_->primaryGpu));
        CuSafeCall(cudaMemsetAsync(impl_->d_updated_tlwe, 0,
                                   total * kLvl1Stride * sizeof(uint32_t),
                                   impl_->stream));
        {
            std::lock_guard<std::mutex> devLock(*set.deviceMutexes[0]);
            if (multiChunkPerGpu) {
                runRns32RefreshLocked(set, 0, impl_->d_rns32_trlwe,
                                      impl_->d_rns32_tlwe, kBatch,
                                      impl_->stream);
            } else {
                const std::size_t cnt = std::min(kBatch, total);
                runRns32RefreshLocked(set, 0, impl_->d_memory,
                                      impl_->d_updated_tlwe, cnt,
                                      impl_->stream);
            }
            CuSafeCall(cudaStreamSynchronize(impl_->stream));
        }
        for (std::size_t g = 1; g < usedGpus; ++g) {
            auto& peer = impl_->peers[g - 1];
            const std::size_t cnt =
                multiChunkPerGpu ? kBatch
                                 : std::min(kBatch, total - g * kBatch);
            CuSafeCall(cudaSetDevice(peer.gpu));
            std::lock_guard<std::mutex> devLock(*set.deviceMutexes[g]);
            runRns32RefreshLocked(set, static_cast<unsigned>(g), peer.d_trlwe,
                                  peer.d_tlwe, cnt, peer.stream);
            CuSafeCall(cudaStreamSynchronize(peer.stream));
        }
        CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    }

    // Initialize memory to valid trivial encryption of false (-mu).
    std::vector<Cell> initCells(total);
    for (auto& c : initCells) {
        c[0].fill(0);
        c[1].fill(static_cast<L::T>(-L::μ));
    }
    uploadAll(initCells.data());
}

GpuMultiBitRam::~GpuMultiBitRam() = default;

void GpuMultiBitRam::uploadPlane(std::size_t bitPlane, const Cell* planeCells)
{
    static_assert(sizeof(Cell) == kTrlweElems * sizeof(uint32_t));
    CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    CuSafeCall(cudaMemcpyAsync(
        impl_->d_memory + bitPlane * impl_->cells * kTrlweElems, planeCells,
        impl_->cells * sizeof(Cell), cudaMemcpyHostToDevice, impl_->stream));
    CuSafeCall(cudaStreamSynchronize(impl_->stream));
}

void GpuMultiBitRam::downloadPlane(std::size_t bitPlane, Cell* planeCells) const
{
    static_assert(sizeof(Cell) == kTrlweElems * sizeof(uint32_t));
    CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    CuSafeCall(cudaMemcpyAsync(
        planeCells, impl_->d_memory + bitPlane * impl_->cells * kTrlweElems,
        impl_->cells * sizeof(Cell), cudaMemcpyDeviceToHost, impl_->stream));
    CuSafeCall(cudaStreamSynchronize(impl_->stream));
}

void GpuMultiBitRam::uploadAll(const Cell* planeMajorCells)
{
    static_assert(sizeof(Cell) == kTrlweElems * sizeof(uint32_t));
    CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    CuSafeCall(cudaMemcpyAsync(impl_->d_memory, planeMajorCells,
                               impl_->totalCells * sizeof(Cell),
                               cudaMemcpyHostToDevice, impl_->stream));
    CuSafeCall(cudaStreamSynchronize(impl_->stream));
}

void GpuMultiBitRam::downloadAll(Cell* planeMajorCells) const
{
    static_assert(sizeof(Cell) == kTrlweElems * sizeof(uint32_t));
    CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    CuSafeCall(cudaMemcpyAsync(planeMajorCells, impl_->d_memory,
                               impl_->totalCells * sizeof(Cell),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CuSafeCall(cudaStreamSynchronize(impl_->stream));
}

void GpuMultiBitRam::read(const Wire* addr, Wire* rdataOut,
                          CkksRamTimings* timings)
{
    using Clock = std::chrono::steady_clock;
    if (impl_->primaryGpu >= static_cast<int>(cufhe::ksk_devs.size()) ||
        !cufhe::ksk_devs[impl_->primaryGpu]) {
        throw std::runtime_error(
            "cufhe::Initialize(evalKey) must be called before GpuMultiBitRam");
    }
    if (impl_->addressWidth > 0 && !cufhe::IsCircuitBootstrappingInitialized()) {
        throw std::runtime_error(
            "cufhe::InitializeCircuitBootstrapping(evalKey, ...) must be "
            "called before GpuMultiBitRam");
    }

    CuSafeCall(cudaSetDevice(impl_->primaryGpu));
    const int A = static_cast<int>(impl_->addressWidth);
    const int W = static_cast<int>(impl_->dataWidth);
    const int cells = static_cast<int>(impl_->cells);
    const auto& ntt = *impl_->ntt;
    cudaStream_t stream = impl_->stream;

    auto t0 = Clock::now();
    auto elapsed = [&]() {
        const auto now = Clock::now();
        const double sec = std::chrono::duration<double>(now - t0).count();
        t0 = now;
        return sec;
    };

    // Phase 1: Address CircuitBootstrapping (shared across all W bit-planes) + NTT1024
    if (A > 0) {
        for (int i = 0; i < A; ++i) {
            std::copy(addr[i].begin(), addr[i].end(),
                      impl_->h_addr_lvl0 + static_cast<std::size_t>(i) * kLvl0Stride);
        }
        CuSafeCall(cudaMemcpyAsync(impl_->d_addr_lvl0, impl_->h_addr_lvl0,
                                   static_cast<std::size_t>(A) * kLvl0Stride *
                                       sizeof(L0::T),
                                   cudaMemcpyHostToDevice, stream));
        cufhe::CircuitBootstrappingSubsetBatch(
            impl_->d_selectors_raw, kTrgswStride, impl_->d_addr_lvl0,
            kLvl0Stride, static_cast<uint32_t>(A), stream, impl_->primaryGpu);
        {
            dim3 grid(A * kRamRows * 2, 2);
            tangor_trgsw_to_ntt1024_kernel<<<grid, 128, 0, stream>>>(
                impl_->d_selectors_ntt, impl_->d_selectors_raw, kTrgswStride, A,
                ntt.d_fwd_w2, ntt.p[0], ntt.p[1]);
        }
    }
    if (timings) {
        CuSafeCall(cudaStreamSynchronize(stream));
        timings->addressSeconds += elapsed();
    }

    // Phase 2: Batched Binary CMUX Read Tree across all W bit-planes
    if (A == 0) {
        CuSafeCall(cudaMemcpyAsync(impl_->d_selected, impl_->d_memory,
                                   static_cast<std::size_t>(W) * kTrlweElems *
                                       sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, stream));
    } else if (A == 1) {
        dim3 grid(1, W);
        tangor_ram_cmux_read_level_kernel<<<grid, 128, 0, stream>>>(
            impl_->d_selected, 1, impl_->d_memory, 2, impl_->d_selectors_ntt, 1,
            ntt.d_fwd_w2, ntt.d_inv_w2, ntt.p[0], ntt.p[1], ntt.inv_p0_mod_p1,
            ntt.inv_p0_mod_p1_q, static_cast<uint32_t>(ntt.M_mod_2_32));
    } else {
        const uint32_t* cur_in = impl_->d_memory;
        std::size_t cur_in_stride = static_cast<std::size_t>(cells);
        uint32_t* cur_out = impl_->d_read_a;
        uint32_t* alt_out = impl_->d_read_b;
        for (int bit = 0; bit < A; ++bit) {
            const int nodes = cells >> (bit + 1);
            const uint32_t* sel_ntt =
                impl_->d_selectors_ntt +
                static_cast<std::size_t>(bit) * 2 * kTrgswStride;
            uint32_t* dst = (bit == A - 1) ? impl_->d_selected : cur_out;
            const std::size_t dst_stride =
                (bit == A - 1) ? std::size_t{1}
                               : static_cast<std::size_t>(nodes);
            dim3 grid(nodes, W);
            tangor_ram_cmux_read_level_kernel<<<grid, 128, 0, stream>>>(
                dst, dst_stride, cur_in, cur_in_stride, sel_ntt, nodes,
                ntt.d_fwd_w2, ntt.d_inv_w2, ntt.p[0], ntt.p[1],
                ntt.inv_p0_mod_p1, ntt.inv_p0_mod_p1_q,
                static_cast<uint32_t>(ntt.M_mod_2_32));
            cur_in = dst;
            cur_in_stride = dst_stride;
            std::swap(cur_out, alt_out);
        }
    }

    tangor_ram_sample_extract0_batch_kernel<<<W, 256, 0, stream>>>(
        impl_->d_read_tlwe, impl_->d_selected, W);
    tangor_ram_ks_lvl10_batch_kernel<<<W, 256, 0, stream>>>(
        impl_->d_read_lvl0, kLvl0Stride, impl_->d_read_tlwe, kLvl1Stride, W,
        cufhe::ksk_devs[impl_->primaryGpu]);

    CuSafeCall(cudaMemcpyAsync(impl_->h_read_lvl0, impl_->d_read_lvl0,
                               static_cast<std::size_t>(W) * kLvl0Stride *
                                   sizeof(L0::T),
                               cudaMemcpyDeviceToHost, stream));
    CuSafeCall(cudaStreamSynchronize(stream));
    for (int w = 0; w < W; ++w) {
        std::copy_n(impl_->h_read_lvl0 + static_cast<std::size_t>(w) * kLvl0Stride,
                    kLvl0Stride, rdataOut[w].begin());
    }
    if (timings) timings->readSeconds += elapsed();
}

void GpuMultiBitRam::writeAndRefresh(const Wire* wren, const Wire* wdata,
                                     CkksRamTimings* timings)
{
    using Clock = std::chrono::steady_clock;
    CuSafeCall(cudaSetDevice(impl_->primaryGpu));

    const int A = static_cast<int>(impl_->addressWidth);
    const int W = static_cast<int>(impl_->dataWidth);
    const int cells = static_cast<int>(impl_->cells);
    const std::size_t total = impl_->totalCells;
    const std::size_t laneWidth = impl_->dataWidth / impl_->wrenWidth;
    const auto& ntt = *impl_->ntt;
    cudaStream_t stream = impl_->stream;

    auto t0 = Clock::now();
    auto elapsed = [&]() {
        const auto now = Clock::now();
        const double sec = std::chrono::duration<double>(now - t0).count();
        t0 = now;
        return sec;
    };

    // Pack wren (replicated per lane) and wdata into pinned host staging -> H2D
    for (int w = 0; w < W; ++w) {
        const std::size_t lane = static_cast<std::size_t>(w) / laneWidth;
        std::copy(wren[lane].begin(), wren[lane].end(),
                  impl_->h_wren_lvl0 + static_cast<std::size_t>(w) * kLvl0Stride);
        std::copy(wdata[w].begin(), wdata[w].end(),
                  impl_->h_wdata_lvl0 + static_cast<std::size_t>(w) * kLvl0Stride);
    }
    const std::size_t wireBytes =
        static_cast<std::size_t>(W) * kLvl0Stride * sizeof(L0::T);
    CuSafeCall(cudaMemcpyAsync(impl_->d_wren_lvl0, impl_->h_wren_lvl0,
                               wireBytes, cudaMemcpyHostToDevice, stream));
    CuSafeCall(cudaMemcpyAsync(impl_->d_wdata_lvl0, impl_->h_wdata_lvl0,
                               wireBytes, cudaMemcpyHostToDevice, stream));

    // Phase 3: Batched HomMUXwoSE + Batched Demux ExternalProduct Tree + Add + SE
    cufhe::MuxWoSEBootstrapBatch(
        impl_->d_value, kTrlweElems, impl_->d_wren_lvl0, kLvl0Stride,
        impl_->d_wdata_lvl0, kLvl0Stride, impl_->d_read_lvl0, kLvl0Stride,
        static_cast<uint32_t>(W), stream, impl_->primaryGpu);

    if (A == 0) {
        tangor_ram_sample_extract0_batch_kernel<<<W, 256, 0, stream>>>(
            impl_->d_updated_tlwe, impl_->d_value, W);
    } else {
        tangor_ram_sub_trlwe_batch_kernel<<<W, 256, 0, stream>>>(
            impl_->d_tree, static_cast<std::size_t>(cells), impl_->d_value,
            impl_->d_selected, W);
        for (int bit = A - 1; bit >= 0; --bit) {
            const int stride = 1 << bit;
            const int nodes = cells >> (bit + 1);
            const uint32_t* sel_ntt =
                impl_->d_selectors_ntt +
                static_cast<std::size_t>(bit) * 2 * kTrgswStride;
            dim3 grid(nodes, W);
            tangor_ram_demux_write_level_kernel<<<grid, 128, 0, stream>>>(
                impl_->d_tree, static_cast<std::size_t>(cells), sel_ntt, nodes,
                stride, ntt.d_fwd_w2, ntt.d_inv_w2, ntt.p[0], ntt.p[1],
                ntt.inv_p0_mod_p1, ntt.inv_p0_mod_p1_q,
                static_cast<uint32_t>(ntt.M_mod_2_32));
        }
        tangor_ram_demux_add_extract_batch_kernel<<<
            static_cast<unsigned>(total), 256, 0, stream>>>(
            impl_->d_updated_tlwe, impl_->d_tree, impl_->d_memory,
            static_cast<int>(total));
    }

    if (timings) {
        CuSafeCall(cudaStreamSynchronize(stream));
        timings->writeSeconds += elapsed();
    }

    // Phase 4: Refresh all `total` cells directly into `d_memory`
    if (impl_->refreshMode == GpuRamRefreshMode::Rns32) {
        auto& set = *impl_->rns32Set;
        const std::size_t kBatch = set.maxSlots;
        const std::size_t numChunks = (total + kBatch - 1) / kBatch;
        const std::size_t activeGpus =
            std::min<std::size_t>(numChunks, impl_->peers.size() + 1);
        const bool multiChunkPerGpu = (numChunks > activeGpus);

        if (activeGpus <= 1) {
            std::lock_guard<std::mutex> devLock(*set.deviceMutexes[0]);
            if (!multiChunkPerGpu) {
                runRns32RefreshLocked(set, 0, impl_->d_memory,
                                      impl_->d_updated_tlwe, total, stream);
            } else {
                for (std::size_t off = 0; off < total; off += kBatch) {
                    const std::size_t cnt = std::min(kBatch, total - off);
                    CuSafeCall(cudaMemcpyAsync(
                        impl_->d_rns32_tlwe,
                        impl_->d_updated_tlwe + off * kLvl1Stride,
                        cnt * kLvl1Stride * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, stream));
                    runRns32RefreshLocked(set, 0, impl_->d_rns32_trlwe,
                                          impl_->d_rns32_tlwe, kBatch, stream);
                    CuSafeCall(cudaMemcpyAsync(
                        impl_->d_memory + off * kTrlweElems,
                        impl_->d_rns32_trlwe,
                        cnt * kTrlweElems * sizeof(uint32_t),
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
            CuSafeCall(cudaStreamSynchronize(stream));
        } else {
            // Parallelize RNS32 Discrete-CKKS chunks across multiple GPUs.
            CuSafeCall(cudaEventRecord(impl_->readyForRefreshEvent, stream));
            std::vector<std::thread> workers;
            workers.reserve(activeGpus - 1);

            for (std::size_t g = 1; g < activeGpus; ++g) {
                workers.emplace_back([&, g]() {
                    auto& peer = impl_->peers[g - 1];
                    CuSafeCall(cudaSetDevice(peer.gpu));
                    CuSafeCall(cudaStreamWaitEvent(
                        peer.stream, impl_->readyForRefreshEvent, 0));
                    std::lock_guard<std::mutex> devLock(*set.deviceMutexes[g]);
                    for (std::size_t c = g; c < numChunks; c += activeGpus) {
                        const std::size_t off = c * kBatch;
                        const std::size_t cnt = std::min(kBatch, total - off);
                        const std::size_t refreshCnt =
                            multiChunkPerGpu ? kBatch : cnt;
                        CuSafeCall(cudaMemcpyPeerAsync(
                            peer.d_tlwe, peer.gpu,
                            impl_->d_updated_tlwe + off * kLvl1Stride,
                            impl_->primaryGpu,
                            cnt * kLvl1Stride * sizeof(uint32_t), peer.stream));
                        runRns32RefreshLocked(set, static_cast<unsigned>(g),
                                              peer.d_trlwe, peer.d_tlwe,
                                              refreshCnt, peer.stream);
                        CuSafeCall(cudaMemcpyPeerAsync(
                            impl_->d_memory + off * kTrlweElems,
                            impl_->primaryGpu, peer.d_trlwe, peer.gpu,
                            cnt * kTrlweElems * sizeof(uint32_t), peer.stream));
                    }
                    CuSafeCall(cudaStreamSynchronize(peer.stream));
                });
            }

            // Primary GPU executes its chunks (in-place when 1 chunk/GPU).
            {
                CuSafeCall(cudaSetDevice(impl_->primaryGpu));
                std::lock_guard<std::mutex> devLock(*set.deviceMutexes[0]);
                if (!multiChunkPerGpu) {
                    const std::size_t cnt = std::min(kBatch, total);
                    runRns32RefreshLocked(set, 0, impl_->d_memory,
                                          impl_->d_updated_tlwe, cnt, stream);
                } else {
                    for (std::size_t c = 0; c < numChunks; c += activeGpus) {
                        const std::size_t off = c * kBatch;
                        const std::size_t cnt = std::min(kBatch, total - off);
                        CuSafeCall(cudaMemcpyAsync(
                            impl_->d_rns32_tlwe,
                            impl_->d_updated_tlwe + off * kLvl1Stride,
                            cnt * kLvl1Stride * sizeof(uint32_t),
                            cudaMemcpyDeviceToDevice, stream));
                        runRns32RefreshLocked(set, 0, impl_->d_rns32_trlwe,
                                              impl_->d_rns32_tlwe, kBatch,
                                              stream);
                        CuSafeCall(cudaMemcpyAsync(
                            impl_->d_memory + off * kTrlweElems,
                            impl_->d_rns32_trlwe,
                            cnt * kTrlweElems * sizeof(uint32_t),
                            cudaMemcpyDeviceToDevice, stream));
                    }
                }
                CuSafeCall(cudaStreamSynchronize(stream));
            }
            for (auto& w : workers) w.join();
        }
    } else if (impl_->refreshMode == GpuRamRefreshMode::Tutti) {
        auto& pool = tuttiGpuPool();
        constexpr std::size_t kBatch = cufhe::CKKSTuttiBooleanGpuLL13::batch;
        const std::size_t numChunks = (total + kBatch - 1) / kBatch;
        const std::size_t activeGpus =
            std::min<std::size_t>(numChunks, impl_->peers.size() + 1);

        if (activeGpus <= 1) {
            std::lock_guard<std::mutex> devLock(*pool.deviceMutexes[0]);
            for (std::size_t off = 0; off < total; off += kBatch) {
                const std::size_t cnt = std::min(kBatch, total - off);
                pool.engines[0]->refreshDeviceToTRLWE(
                    impl_->d_memory + off * kTrlweElems,
                    impl_->d_updated_tlwe + off * kLvl1Stride, kLvl1Stride, cnt,
                    nullptr, stream);
            }
            CuSafeCall(cudaStreamSynchronize(stream));
        } else {
            // Parallelize 4096-cell TUTTI chunks across multiple GPUs.
            CuSafeCall(cudaEventRecord(impl_->readyForRefreshEvent, stream));
            std::vector<std::thread> workers;
            workers.reserve(activeGpus - 1);

            for (std::size_t g = 1; g < activeGpus; ++g) {
                workers.emplace_back([&, g]() {
                    auto& peer = impl_->peers[g - 1];
                    CuSafeCall(cudaSetDevice(peer.gpu));
                    CuSafeCall(cudaStreamWaitEvent(
                        peer.stream, impl_->readyForRefreshEvent, 0));
                    std::lock_guard<std::mutex> devLock(*pool.deviceMutexes[g]);
                    for (std::size_t c = g; c < numChunks; c += activeGpus) {
                        const std::size_t off = c * kBatch;
                        const std::size_t cnt = std::min(kBatch, total - off);
                        CuSafeCall(cudaMemcpyPeerAsync(
                            peer.d_tlwe, peer.gpu,
                            impl_->d_updated_tlwe + off * kLvl1Stride,
                            impl_->primaryGpu,
                            cnt * kLvl1Stride * sizeof(uint32_t), peer.stream));
                        pool.engines[g]->refreshDeviceToTRLWE(
                            peer.d_trlwe, peer.d_tlwe, kLvl1Stride, cnt,
                            nullptr, peer.stream);
                        CuSafeCall(cudaMemcpyPeerAsync(
                            impl_->d_memory + off * kTrlweElems,
                            impl_->primaryGpu, peer.d_trlwe, peer.gpu,
                            cnt * kTrlweElems * sizeof(uint32_t), peer.stream));
                    }
                    CuSafeCall(cudaStreamSynchronize(peer.stream));
                });
            }

            // Primary GPU executes its chunks in-place (zero peer transfer).
            {
                CuSafeCall(cudaSetDevice(impl_->primaryGpu));
                std::lock_guard<std::mutex> devLock(*pool.deviceMutexes[0]);
                for (std::size_t c = 0; c < numChunks; c += activeGpus) {
                    const std::size_t off = c * kBatch;
                    const std::size_t cnt = std::min(kBatch, total - off);
                    pool.engines[0]->refreshDeviceToTRLWE(
                        impl_->d_memory + off * kTrlweElems,
                        impl_->d_updated_tlwe + off * kLvl1Stride, kLvl1Stride,
                        cnt, nullptr, stream);
                }
                CuSafeCall(cudaStreamSynchronize(stream));
            }
            for (auto& w : workers) w.join();
        }
    } else {
        // GPU_TFHE: batched lvl10 KeySwitch + BootstrapTLWE2TRLWEBatch
        const std::size_t activeGpus =
            (total >= 512) ? (impl_->peers.size() + 1) : 1;
        if (activeGpus <= 1) {
            tangor_ram_ks_lvl10_batch_kernel<<<
                static_cast<unsigned>(total), 256, 0, stream>>>(
                impl_->d_tfhe_lvl0, kLvl0Stride, impl_->d_updated_tlwe,
                kLvl1Stride, static_cast<int>(total),
                cufhe::ksk_devs[impl_->primaryGpu]);
            cufhe::BootstrapTLWE2TRLWEBatch(
                impl_->d_memory, kTrlweElems, impl_->d_tfhe_lvl0, kLvl0Stride,
                L::μ, static_cast<uint32_t>(total), stream, impl_->primaryGpu);
            CuSafeCall(cudaStreamSynchronize(stream));
        } else {
            CuSafeCall(cudaEventRecord(impl_->readyForRefreshEvent, stream));
            const std::size_t slice = (total + activeGpus - 1) / activeGpus;
            std::vector<std::thread> workers;
            workers.reserve(activeGpus - 1);

            for (std::size_t g = 1; g < activeGpus; ++g) {
                const std::size_t off = g * slice;
                if (off >= total) break;
                const std::size_t cnt = std::min(slice, total - off);
                workers.emplace_back([&, g, off, cnt]() {
                    auto& peer = impl_->peers[g - 1];
                    CuSafeCall(cudaSetDevice(peer.gpu));
                    CuSafeCall(cudaStreamWaitEvent(
                        peer.stream, impl_->readyForRefreshEvent, 0));
                    CuSafeCall(cudaMemcpyPeerAsync(
                        peer.d_tlwe, peer.gpu,
                        impl_->d_updated_tlwe + off * kLvl1Stride,
                        impl_->primaryGpu,
                        cnt * kLvl1Stride * sizeof(uint32_t), peer.stream));
                    tangor_ram_ks_lvl10_batch_kernel<<<
                        static_cast<unsigned>(cnt), 256, 0, peer.stream>>>(
                        peer.d_lvl0, kLvl0Stride, peer.d_tlwe, kLvl1Stride,
                        static_cast<int>(cnt), cufhe::ksk_devs[peer.gpu]);
                    cufhe::BootstrapTLWE2TRLWEBatch(
                        peer.d_trlwe, kTrlweElems, peer.d_lvl0, kLvl0Stride,
                        L::μ, static_cast<uint32_t>(cnt), peer.stream,
                        peer.gpu);
                    CuSafeCall(cudaMemcpyPeerAsync(
                        impl_->d_memory + off * kTrlweElems, impl_->primaryGpu,
                        peer.d_trlwe, peer.gpu,
                        cnt * kTrlweElems * sizeof(uint32_t), peer.stream));
                    CuSafeCall(cudaStreamSynchronize(peer.stream));
                });
            }

            {
                const std::size_t cnt = std::min(slice, total);
                CuSafeCall(cudaSetDevice(impl_->primaryGpu));
                tangor_ram_ks_lvl10_batch_kernel<<<
                    static_cast<unsigned>(cnt), 256, 0, stream>>>(
                    impl_->d_tfhe_lvl0, kLvl0Stride, impl_->d_updated_tlwe,
                    kLvl1Stride, static_cast<int>(cnt),
                    cufhe::ksk_devs[impl_->primaryGpu]);
                cufhe::BootstrapTLWE2TRLWEBatch(
                    impl_->d_memory, kTrlweElems, impl_->d_tfhe_lvl0,
                    kLvl0Stride, L::μ, static_cast<uint32_t>(cnt), stream,
                    impl_->primaryGpu);
                CuSafeCall(cudaStreamSynchronize(stream));
            }
            for (auto& w : workers) w.join();
        }
    }

    if (timings) timings->refreshSeconds += elapsed();
}

}  // namespace detail
}  // namespace Tangor

#endif
