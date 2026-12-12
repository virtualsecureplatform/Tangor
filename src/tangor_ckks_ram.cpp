#include "tangor_ckks_ram_internal.hpp"

#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/array.hpp>
#include <cereal/types/vector.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace Tangor {

namespace {

constexpr char kTuttiKeyMagic[] = "TANGOR-TUTTI-BOOL-LL13-V1\n";
constexpr std::size_t kTuttiKeyMagicSize = sizeof(kTuttiKeyMagic) - 1;

std::string toLowerCopy(const char* raw)
{
    std::string out(raw);
    for (char& ch : out)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

constexpr std::size_t kRns32MinAutoSlots = 1024;
constexpr std::size_t kRns32MaxSlots = 16384;

std::size_t validateRns32Slots(std::size_t slots, const char* context)
{
    if (slots == 0 || slots > kRns32MaxSlots || !std::has_single_bit(slots)) {
        throw std::invalid_argument(
            std::string(context) +
            " must be a power of 2 in [1, 16384], got " +
            std::to_string(slots));
    }
    return slots;
}

std::size_t parseRns32EnvSlots()
{
    const char* const raw = std::getenv("TANGOR_RNS32_SLOTS");
    if (raw == nullptr || raw[0] == '\0') return 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &end, 10);
    if (end == raw || *end != '\0' || parsed == 0 || parsed > kRns32MaxSlots ||
        !std::has_single_bit(static_cast<std::size_t>(parsed))) {
        throw std::runtime_error(
            "Invalid TANGOR_RNS32_SLOTS value '" + std::string(raw) +
            "' (expected a power of 2 in [1, 16384])");
    }
    return static_cast<std::size_t>(parsed);
}

bool parseRns32CudaGraphEnabled()
{
    const char* const raw = std::getenv("TANGOR_RNS32_CUDA_GRAPH");
    if (raw == nullptr || raw[0] == '\0') return true;
    const std::string value = toLowerCopy(raw);
    return !(value == "0" || value == "false" || value == "off" ||
             value == "no");
}

std::size_t computeAutoRns32Slots(std::size_t totalCells)
{
    // A single A100 refreshes up to 16,384 cells in 6.7–12.3 ms via one RNS32
    // CUDA Graph pass, which is faster than paying PCIe peer transfer overhead
    // to split <= 16,384 cells across multiple GPUs and leaves peer GPUs free
    // for circuit gates. Multi-GPU fan-out engages automatically when
    // totalCells > 16,384 (or when TANGOR_RNS32_SLOTS explicitly requests a
    // smaller batch size).
    if (totalCells <= kRns32MinAutoSlots) return kRns32MinAutoSlots;
    const std::size_t rounded = std::bit_ceil(totalCells);
    return std::min(rounded, kRns32MaxSlots);
}

#ifdef TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS
struct GlobalCkksRuntime {
    std::mutex mutex;
    std::string evalKeyPath;
    TuttiRefreshKeyHandle keyHandle;
    bool autoLoadAttempted = false;
    std::string autoLoadedPath;

    bool hasRns32Key = false;
    TFHEpp::Key<TFHEpp::lvl1param> rns32Lvl1Key{};
    std::size_t rns32ExplicitMaxSlots = 0;
    bool rns32AutoLoadAttempted = false;
    std::string rns32AutoLoadedPath;
};

GlobalCkksRuntime& runtimeState()
{
    static GlobalCkksRuntime state;
    return state;
}

void generateRawTuttiRefreshKey(TuttiRefreshKey& key,
                                const TFHEpp::SecretKey& sk, bool prepareCpu)
{
    using L = TFHEpp::lvl1param;
    using P = TuttiParam;
    using Linear = typename TuttiRefreshKey::Linear;
    using T = typename P::T;

    const auto& secret = sk.key.getSubset<L>();
    auto dense = std::make_unique<TFHEpp::Key<P>>();
    auto sparse = std::make_unique<TFHEpp::Key<P>>();
    TFHEpp::CKKSTuttiDenseKeyGen<P>(*dense, TuttiConfig::dense_weight);
    TFHEpp::CKKSTuttiSparseKeyGen<TuttiSchedule>(*sparse);

    if (prepareCpu) {
        TFHEpp::CKKSTuttiBooleanKeyGen(key, secret, *dense, *sparse);
        return;
    }

    const TFHEpp::CKKSNoise noise{P::α, 0};
    // Raw TUTTI bootstrap key (opening_s2c == false for CKKSTuttiBooleanLL13Config).
    TFHEpp::CKKSSecretKeySwitchKeyGen<typename TuttiSchedule::SparseParam,
                                      TuttiSchedule::coefficient_log_q>(
        key.bootstrap.to_sparse, *dense, *sparse, noise);
    key.bootstrap.indicators.resize(TuttiSchedule::indicator_count);
    auto plain = std::make_unique<TFHEpp::Polynomial<P>>();
    plain->fill(T{0});
    for (std::size_t row = 0; row < key.bootstrap.indicators.size(); ++row) {
        const auto position =
            TuttiSchedule::block_width + row * TuttiSchedule::stride;
        (*plain)[0] = (*sparse)[position] << TuttiSchedule::indicator_log_delta;
        TFHEpp::ckksEncryptPolynomial<P>(key.bootstrap.indicators[row], *plain,
                                         *dense, noise);
    }
    TFHEpp::CKKSDDRelinKeyChainGen<P, TuttiSchedule::relin_chain_start_log_q,
                                   TuttiSchedule::log_delta,
                                   TuttiSchedule::tree_depth>(
        key.bootstrap.relin, *dense, noise);
    TFHEpp::CKKSAutoKeyGen<P, TuttiSchedule::output_key_log_q>(
        key.bootstrap.conjugation, 2 * P::n - 1, *dense, noise);

    // Packing, closing S2C plan + Galois keys, and subring switch to TFHE lvl1.
    TFHEpp::TLWECoefficientPackingKeyGen48(key.packing, secret, *dense);
    TFHEpp::CKKSBuildPackedSlotToCoeffPlan<
        P, Linear::evaluation_input_log_q, Linear::evaluation_input_log_delta,
        TuttiConfig::s2c_plain_log_delta>(key.s2c_plan, Linear::bsgs_step);
    TFHEpp::CKKSGaloisKeyGen<P, Linear::evaluation_input_log_q>(
        key.s2c_input_galois, *dense, noise);
    TFHEpp::CKKSGaloisKeyGen<P, Linear::evaluation_coefficient_log_q>(
        key.s2c_output_galois, *dense, noise);
    TFHEpp::CKKSToTFHESubringSwitchKeyGen32(key.to_tfhe, *dense, secret);
}

class CpuMultiBitRam {
public:
    using Wire = CkksHomomorphicRam::Wire;
    using Cell = CkksHomomorphicRam::Cell;
    using L = TFHEpp::lvl1param;

    CpuMultiBitRam(std::size_t addressWidth, std::size_t dataWidth,
                   std::size_t wrenWidth, bool useTutti,
                   TuttiRefreshKeyHandle tuttiKey)
        : addressWidth_(addressWidth),
          cells_(std::size_t{1} << addressWidth),
          dataWidth_(dataWidth),
          wrenWidth_(wrenWidth),
          useTutti_(useTutti),
          tuttiKey_(std::move(tuttiKey)),
          memory_(dataWidth * (std::size_t{1} << addressWidth)),
          selectorsNormal_(addressWidth),
          selectorsInv_(addressWidth),
          selected_(dataWidth),
          lastReadLvl0_(dataWidth)
    {
        for (auto& cell : memory_) {
            cell[0].fill(0);
            cell[1].fill(-L::μ);
        }
        if (useTutti_ && !tuttiKey_.valid())
            throw std::invalid_argument(
                "CpuMultiBitRam with TUTTI refresh requires a valid TUTTI key");
    }

    void uploadPlane(std::size_t bitPlane, const Cell* planeCells)
    {
        std::copy_n(planeCells, cells_, memory_.data() + bitPlane * cells_);
    }

    void downloadPlane(std::size_t bitPlane, Cell* planeCells) const
    {
        std::copy_n(memory_.data() + bitPlane * cells_, cells_, planeCells);
    }

    void uploadAll(const Cell* planeMajorCells)
    {
        std::copy_n(planeMajorCells, memory_.size(), memory_.data());
    }

    void downloadAll(Cell* planeMajorCells) const
    {
        std::copy_n(memory_.data(), memory_.size(), planeMajorCells);
    }

    void read(const Wire* addr, Wire* rdataOut, const TFHEpp::EvalKey& ek,
              CkksRamTimings* timings)
    {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        auto step = [&]() {
            const auto now = Clock::now();
            const double sec =
                std::chrono::duration<double>(now - t0).count();
            t0 = now;
            return sec;
        };

        if (addressWidth_ > 0) {
#pragma omp parallel for schedule(dynamic)
            for (std::size_t i = 0; i < addressWidth_; ++i) {
                TFHEpp::CircuitBootstrappingSubsetWithInv<TFHEpp::lvl02param,
                                                          TFHEpp::lvl21param>(
                    selectorsNormal_[i], selectorsInv_[i], addr[i], ek);
            }
        }
        if (timings) timings->addressSeconds += step();

        for (std::size_t w = 0; w < dataWidth_; ++w) {
            const Cell* plane = memory_.data() + w * cells_;
            if (addressWidth_ == 0) {
                selected_[w] = plane[0];
            }
            else if (addressWidth_ == 1) {
                TFHEpp::CMUXFFT<L>(selected_[w], selectorsInv_[0], plane[0],
                                   plane[1]);
            }
            else {
                std::vector<Cell> rtree(cells_ / 2);
                for (std::size_t bit = 0; bit < addressWidth_; ++bit) {
                    const std::size_t nodes = cells_ >> (bit + 1);
                    const std::size_t stride = std::size_t{1} << bit;
#pragma omp parallel for schedule(static) if (nodes >= 64)
                    for (std::size_t i = 0; i < nodes; ++i) {
                        if (bit == 0) {
                            TFHEpp::CMUXFFT<L>(rtree[i], selectorsInv_[0],
                                               plane[2 * i], plane[2 * i + 1]);
                        }
                        else {
                            TFHEpp::CMUXFFT<L>(
                                rtree[2 * i * stride / 2], selectorsInv_[bit],
                                rtree[2 * i * stride / 2],
                                rtree[(2 * i + 1) * stride / 2]);
                        }
                    }
                }
                selected_[w] = rtree[0];
            }
            TFHEpp::TLWE<L> readLvl1{};
            TFHEpp::SampleExtractIndex<L>(readLvl1, selected_[w], 0);
            TFHEpp::EvalIdentityKeySwitch<TFHEpp::lvl10param>(lastReadLvl0_[w],
                                                              readLvl1, ek);
            rdataOut[w] = lastReadLvl0_[w];
        }
        if (timings) timings->readSeconds += step();
    }

    void writeAndRefresh(const Wire* wren, const Wire* wdata,
                         const TFHEpp::EvalKey& ek, CkksRamTimings* timings)
    {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        auto step = [&]() {
            const auto now = Clock::now();
            const double sec =
                std::chrono::duration<double>(now - t0).count();
            t0 = now;
            return sec;
        };

        const std::size_t laneWidth = dataWidth_ / wrenWidth_;
        const std::size_t totalCells = dataWidth_ * cells_;
        std::vector<TFHEpp::TLWE<L>> updated(totalCells);

        for (std::size_t w = 0; w < dataWidth_; ++w) {
            Cell value{};
            TFHEpp::HomMUXwoSE<TFHEpp::lvl01param>(
                value, wren[w / laneWidth], wdata[w], lastReadLvl0_[w], ek);

            const Cell* plane = memory_.data() + w * cells_;
            if (addressWidth_ == 0) {
                TFHEpp::SampleExtractIndex<L>(updated[w], value, 0);
                continue;
            }

            std::vector<Cell> wtree(cells_);
            for (std::size_t k = 0; k <= L::k; ++k)
                for (std::size_t j = 0; j < L::n; ++j)
                    wtree[0][k][j] = value[k][j] - selected_[w][k][j];

            for (std::size_t bit = addressWidth_; bit-- > 0;) {
                const std::size_t stride = std::size_t{1} << bit;
                const std::size_t nodes = cells_ >> (bit + 1);
#pragma omp parallel for schedule(static) if (nodes >= 64)
                for (std::size_t i = 0; i < nodes; ++i) {
                    auto& zero = wtree[2 * i * stride];
                    auto& one = wtree[(2 * i + 1) * stride];
                    TFHEpp::ExternalProduct<L>(one, zero,
                                               selectorsNormal_[bit]);
                    for (std::size_t k = 0; k <= L::k; ++k)
                        for (std::size_t j = 0; j < L::n; ++j)
                            zero[k][j] -= one[k][j];
                }
            }
#pragma omp parallel for schedule(static)
            for (std::size_t i = 0; i < cells_; ++i) {
                for (std::size_t k = 0; k <= L::k; ++k)
                    for (std::size_t j = 0; j < L::n; ++j)
                        wtree[i][k][j] += plane[i][k][j];
                TFHEpp::SampleExtractIndex<L>(updated[w * cells_ + i], wtree[i],
                                              0);
            }
        }
        if (timings) timings->writeSeconds += step();

        if (useTutti_) {
            const TuttiRefreshKey& preparedKey =
                tuttiKey_.impl()->ensureCpuPrepared();
            constexpr std::size_t kBatch = TuttiRefreshKey::batch;
            for (std::size_t off = 0; off < totalCells; off += kBatch) {
                const std::size_t cnt = std::min(kBatch, totalCells - off);
                std::vector<TFHEpp::TLWE<L>> part(updated.begin() + off,
                                                  updated.begin() + off + cnt);
                std::vector<TFHEpp::TLWE<L>> refreshed;
                TFHEpp::CKKSTuttiBooleanRefresh(refreshed, part, preparedKey,
                                                nullptr, nullptr, true);
                for (std::size_t i = 0; i < cnt; ++i) {
                    TFHEpp::InvSampleExtractIndex<L>(memory_[off + i],
                                                     refreshed[i], 0);
                }
            }
        }
        else {
#pragma omp parallel for schedule(static)
            for (std::size_t idx = 0; idx < totalCells; ++idx) {
                Wire lvl0{};
                TFHEpp::EvalIdentityKeySwitch<TFHEpp::lvl10param>(
                    lvl0, updated[idx], ek);
                TFHEpp::BlindRotate<TFHEpp::lvl01param>(
                    memory_[idx], lvl0, ek.getbkfft<TFHEpp::lvl01param>(),
                    TFHEpp::μpolygen<L, L::μ>());
            }
        }
        if (timings) timings->refreshSeconds += step();
    }

private:
    std::size_t addressWidth_;
    std::size_t cells_;
    std::size_t dataWidth_;
    std::size_t wrenWidth_;
    bool useTutti_;
    TuttiRefreshKeyHandle tuttiKey_;
    std::vector<Cell> memory_;
    std::vector<TFHEpp::TRGSWFFT<L>> selectorsNormal_;
    std::vector<TFHEpp::TRGSWFFT<L>> selectorsInv_;
    std::vector<Cell> selected_;
    std::vector<Wire> lastReadLvl0_;
};
#endif

}  // namespace

CkksRamBackend configuredCkksRamBackend()
{
    const char* const raw = std::getenv("TANGOR_RAM_BACKEND");
    if (raw == nullptr || raw[0] == '\0') return CkksRamBackend::Auto;
    const std::string value = toLowerCopy(raw);
    if (value == "auto") return CkksRamBackend::Auto;
    if (value == "rns32" || value == "gpu_rns32" || value == "rns32_ckks" ||
        value == "gpu_rns32_ckks") {
        return CkksRamBackend::GpuRns32;
    }
    if (value == "ckks") {
#ifdef USE_CUFHEPP
        if (hasCkksRamRns32Key() || !resolveRns32SecretKeyPath().empty())
            return CkksRamBackend::GpuRns32;
        return CkksRamBackend::GpuTutti;
#else
        return CkksRamBackend::CpuTutti;
#endif
    }
    if (value == "tutti") {
#ifdef USE_CUFHEPP
        return CkksRamBackend::GpuTutti;
#else
        return CkksRamBackend::CpuTutti;
#endif
    }
    if (value == "gpu_ckks") {
        if (hasCkksRamRns32Key() || !resolveRns32SecretKeyPath().empty())
            return CkksRamBackend::GpuRns32;
        return CkksRamBackend::GpuTutti;
    }
    if (value == "gpu_tutti") return CkksRamBackend::GpuTutti;
    if (value == "gpu_tfhe") return CkksRamBackend::GpuTfhe;
    if (value == "cpu_tutti" || value == "cpu_ckks")
        return CkksRamBackend::CpuTutti;
    if (value == "cpu_tfhe") return CkksRamBackend::CpuTfhe;
    if (value == "legacy") return CkksRamBackend::Legacy;
    throw std::runtime_error(
        "Unknown TANGOR_RAM_BACKEND value '" + std::string(raw) +
        "' (expected auto, ckks, rns32, gpu_rns32, tutti, gpu_tutti, "
        "gpu_tfhe, cpu_tutti, cpu_tfhe, or legacy)");
}

const char* ckksRamBackendName(CkksRamBackend backend)
{
    switch (backend) {
    case CkksRamBackend::Auto: return "auto";
    case CkksRamBackend::GpuRns32: return "gpu_rns32";
    case CkksRamBackend::GpuTutti: return "gpu_tutti";
    case CkksRamBackend::GpuTfhe: return "gpu_tfhe";
    case CkksRamBackend::CpuTutti: return "cpu_tutti";
    case CkksRamBackend::CpuTfhe: return "cpu_tfhe";
    case CkksRamBackend::Legacy: return "legacy";
    }
    return "unknown";
}

std::string resolveTuttiRefreshKeyPath(const std::string& evalKeyPath)
{
    const char* const envPath = std::getenv("TANGOR_TUTTI_KEY");
    if (envPath != nullptr && envPath[0] != '\0')
        return std::string(envPath);
    if (!evalKeyPath.empty()) {
        const std::string sidecar = evalKeyPath + ".tutti";
        std::error_code ec;
        if (std::filesystem::exists(sidecar, ec)) return sidecar;
    }
    return {};
}

std::string resolveRns32SecretKeyPath()
{
    const char* const envPath = std::getenv("TANGOR_RNS32_SECRET_KEY");
    if (envPath != nullptr && envPath[0] != '\0')
        return std::string(envPath);
    return {};
}

TuttiRefreshKeyHandle::TuttiRefreshKeyHandle() = default;
TuttiRefreshKeyHandle::TuttiRefreshKeyHandle(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl))
{
}
TuttiRefreshKeyHandle::~TuttiRefreshKeyHandle() = default;

bool TuttiRefreshKeyHandle::valid() const
{
#ifdef TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS
    return impl_ && impl_->key != nullptr;
#else
    return false;
#endif
}

const TuttiRefreshKeyHandle::Impl* TuttiRefreshKeyHandle::impl() const
{
    return impl_.get();
}

TuttiRefreshKeyHandle::Impl* TuttiRefreshKeyHandle::impl()
{
    return impl_.get();
}

#ifdef TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS
const TuttiRefreshKey& TuttiRefreshKeyHandle::Impl::ensureCpuPrepared() const
{
    std::lock_guard<std::mutex> lock(cpuPrepareMutex);
    if (!cpuPrepared) {
        if (!key)
            throw std::runtime_error("TUTTI Boolean refresh key is empty");
        if (key->bootstrap.indicator_ntt.empty())
            TFHEpp::CKKSTuttiPrepareKey<TuttiSchedule>(key->bootstrap);
        if (!key->packing_ntt)
            TFHEpp::CKKSTuttiBooleanPrepareKey(*key);
        cpuPrepared = true;
    }
    return *key;
}

TuttiRefreshKeyHandle generateTuttiRefreshKey(const TFHEpp::SecretKey& sk,
                                              bool prepareCpu)
{
    auto impl = std::make_shared<TuttiRefreshKeyHandle::Impl>();
    impl->key = std::make_unique<TuttiRefreshKey>();
    generateRawTuttiRefreshKey(*impl->key, sk, prepareCpu);
    impl->cpuPrepared = prepareCpu;
    return TuttiRefreshKeyHandle(std::move(impl));
}

void saveTuttiRefreshKey(const std::string& path,
                         const TuttiRefreshKeyHandle& handle)
{
    if (!handle.valid())
        throw std::invalid_argument("Cannot save an empty TUTTI refresh key");
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs)
        throw std::runtime_error("Could not open TUTTI key file for writing: " +
                                 path);
    ofs.write(kTuttiKeyMagic, kTuttiKeyMagicSize);
    cereal::PortableBinaryOutputArchive ar(ofs);
    const std::uint32_t lvl1N = TFHEpp::lvl1param::n;
    const std::uint32_t lvl1K = TFHEpp::lvl1param::k;
    const auto& key = *handle.impl()->key;
    ar(lvl1N, lvl1K, key.bootstrap, key.packing, key.s2c_plan.has_direct,
       key.s2c_plan.has_conjugate, key.s2c_plan.direct, key.s2c_plan.conjugate,
       key.s2c_input_galois, key.s2c_output_galois, key.to_tfhe);
    if (!ofs)
        throw std::runtime_error("Failed writing TUTTI key file: " + path);
}

TuttiRefreshKeyHandle loadTuttiRefreshKey(const std::string& path,
                                          bool prepareCpu)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs)
        throw std::runtime_error("Could not open TUTTI key file: " + path);
    std::string magic(kTuttiKeyMagicSize, '\0');
    ifs.read(magic.data(), static_cast<std::streamsize>(kTuttiKeyMagicSize));
    if (ifs.gcount() != static_cast<std::streamsize>(kTuttiKeyMagicSize) ||
        magic != kTuttiKeyMagic) {
        throw std::runtime_error("Invalid TUTTI key file header: " + path);
    }

    auto impl = std::make_shared<TuttiRefreshKeyHandle::Impl>();
    impl->key = std::make_unique<TuttiRefreshKey>();
    cereal::PortableBinaryInputArchive ar(ifs);
    std::uint32_t lvl1N = 0;
    std::uint32_t lvl1K = 0;
    auto& key = *impl->key;
    ar(lvl1N, lvl1K, key.bootstrap, key.packing, key.s2c_plan.has_direct,
       key.s2c_plan.has_conjugate, key.s2c_plan.direct, key.s2c_plan.conjugate,
       key.s2c_input_galois, key.s2c_output_galois, key.to_tfhe);
    if (lvl1N != TFHEpp::lvl1param::n || lvl1K != TFHEpp::lvl1param::k) {
        throw std::runtime_error(
            "TUTTI key file lvl1param mismatch (expected n=" +
            std::to_string(TFHEpp::lvl1param::n) + ", k=" +
            std::to_string(TFHEpp::lvl1param::k) + "): " + path);
    }
    if (prepareCpu) {
        impl->ensureCpuPrepared();
    }
    return TuttiRefreshKeyHandle(std::move(impl));
}

void setCkksRamEvalKeyPath(const std::string& evalKeyPath)
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.evalKeyPath != evalKeyPath) {
        state.evalKeyPath = evalKeyPath;
        state.autoLoadAttempted = false;
    }
}

std::string ckksRamEvalKeyPath()
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.evalKeyPath;
}

void initializeCkksRamTuttiKey(const TuttiRefreshKeyHandle& key,
                               unsigned cudaDevices)
{
    if (!key.valid())
        throw std::invalid_argument(
            "initializeCkksRamTuttiKey received an empty key");
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.keyHandle = key;
    state.autoLoadAttempted = true;
#ifdef USE_CUFHEPP
    if (cudaDevices > 0) {
        detail::uploadTuttiKeyToGpus(*state.keyHandle.impl()->key, cudaDevices);
    }
#else
    (void)cudaDevices;
#endif
}

bool initializeCkksRamTuttiKeyFromFile(const std::string& path,
                                       unsigned cudaDevices)
{
    if (path.empty()) return false;
    auto handle = loadTuttiRefreshKey(path, /*prepareCpu=*/false);
    initializeCkksRamTuttiKey(handle, cudaDevices);
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.autoLoadedPath = path;
    return true;
}

bool ensureCkksRamTuttiRuntime(unsigned cudaDevices)
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.keyHandle.valid()) {
#ifdef USE_CUFHEPP
        if (cudaDevices > 0 && !detail::hasTuttiGpuState()) {
            detail::uploadTuttiKeyToGpus(*state.keyHandle.impl()->key,
                                         cudaDevices);
        }
#endif
        return true;
    }
    if (state.autoLoadAttempted) return false;
    state.autoLoadAttempted = true;
    const std::string path = resolveTuttiRefreshKeyPath(state.evalKeyPath);
    if (path.empty()) return false;

    auto handle = loadTuttiRefreshKey(path, /*prepareCpu=*/false);
    state.keyHandle = std::move(handle);
    state.autoLoadedPath = path;
#ifdef USE_CUFHEPP
    if (cudaDevices > 0) {
        detail::uploadTuttiKeyToGpus(*state.keyHandle.impl()->key, cudaDevices);
    }
#else
    (void)cudaDevices;
#endif
    return true;
}

bool hasCkksRamTuttiKey()
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.keyHandle.valid();
}

bool hasCkksRamTuttiGpu()
{
#ifdef USE_CUFHEPP
    return detail::hasTuttiGpuState();
#else
    return false;
#endif
}

unsigned ckksRamTuttiGpuCount()
{
#ifdef USE_CUFHEPP
    return detail::tuttiGpuStateDeviceCount();
#else
    return 0;
#endif
}

void initializeCkksRamRns32Key(const TFHEpp::SecretKey& sk,
                               unsigned cudaDevices, std::size_t maxSlots)
{
    initializeCkksRamRns32Key(sk.key.getSubset<TFHEpp::lvl1param>(),
                              cudaDevices, maxSlots);
}

void initializeCkksRamRns32Key(const TFHEpp::Key<TFHEpp::lvl1param>& lvl1Key,
                               unsigned cudaDevices, std::size_t maxSlots)
{
    const std::size_t envSlots = parseRns32EnvSlots();
    const std::size_t explicitSlots =
        (maxSlots > 0) ? validateRns32Slots(maxSlots, "RNS32 maxSlots")
                       : envSlots;

    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rns32Lvl1Key = lvl1Key;
    state.hasRns32Key = true;
    state.rns32ExplicitMaxSlots = explicitSlots;
    state.rns32AutoLoadAttempted = true;
#ifdef USE_CUFHEPP
    detail::clearRns32GpuState();
    if (cudaDevices > 0 && explicitSlots > 0) {
        detail::initializeRns32Gpus(state.rns32Lvl1Key, cudaDevices,
                                    explicitSlots,
                                    parseRns32CudaGraphEnabled());
    }
#else
    (void)cudaDevices;
#endif
}

bool initializeCkksRamRns32KeyFromFile(const std::string& secretKeyPath,
                                       unsigned cudaDevices,
                                       std::size_t maxSlots)
{
    if (secretKeyPath.empty()) return false;
    TFHEpp::SecretKey sk;
    {
        std::ifstream ifs(secretKeyPath, std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("Could not open RNS32 secret key file: " +
                                     secretKeyPath);
        }
        cereal::PortableBinaryInputArchive ar(ifs);
        ar(sk);
    }
    initializeCkksRamRns32Key(sk, cudaDevices, maxSlots);
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.rns32AutoLoadedPath = secretKeyPath;
    return true;
}

bool ensureCkksRamRns32RuntimeLocked(GlobalCkksRuntime& state,
                                     unsigned cudaDevices,
                                     std::size_t desiredSlots,
                                     std::size_t totalCellsHint)
{
    if (!state.hasRns32Key) {
        if (state.rns32AutoLoadAttempted) return false;
        state.rns32AutoLoadAttempted = true;
        const std::string path = resolveRns32SecretKeyPath();
        if (path.empty()) return false;
        TFHEpp::SecretKey sk;
        {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error(
                    "Could not open TANGOR_RNS32_SECRET_KEY file: " + path);
            }
            cereal::PortableBinaryInputArchive ar(ifs);
            ar(sk);
        }
        state.rns32Lvl1Key = sk.key.getSubset<TFHEpp::lvl1param>();
        state.hasRns32Key = true;
        state.rns32ExplicitMaxSlots = parseRns32EnvSlots();
        state.rns32AutoLoadedPath = path;
    }

#ifdef USE_CUFHEPP
    if (cudaDevices > 0) {
        std::size_t targetSlots = state.rns32ExplicitMaxSlots;
        if (targetSlots == 0) {
            if (desiredSlots > 0) {
                targetSlots = std::min(
                    kRns32MaxSlots,
                    std::bit_ceil(std::max<std::size_t>(1, desiredSlots)));
            }
            else if (detail::hasRns32GpuState()) {
                targetSlots = detail::rns32GpuStateMaxSlots();
            }
            else {
                targetSlots = kRns32MaxSlots;
            }
        }
        unsigned neededGpus = cudaDevices;
        if (totalCellsHint > 0) {
            const std::size_t numChunks =
                (totalCellsHint + targetSlots - 1) / targetSlots;
            neededGpus = std::min<unsigned>(
                cudaDevices,
                static_cast<unsigned>(std::max<std::size_t>(1, numChunks)));
        }
        detail::ensureRns32GpuEngines(state.rns32Lvl1Key, neededGpus,
                                      targetSlots,
                                      parseRns32CudaGraphEnabled());
    }
    return true;
#else
    (void)cudaDevices;
    (void)desiredSlots;
    (void)totalCellsHint;
    return false;
#endif
}

bool ensureCkksRamRns32Runtime(unsigned cudaDevices, std::size_t desiredSlots)
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return ensureCkksRamRns32RuntimeLocked(state, cudaDevices, desiredSlots, 0);
}

bool hasCkksRamRns32Key()
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.hasRns32Key;
}

bool hasCkksRamRns32Gpu()
{
#ifdef USE_CUFHEPP
    return detail::hasRns32GpuState();
#else
    return false;
#endif
}

unsigned ckksRamRns32GpuCount()
{
#ifdef USE_CUFHEPP
    return detail::rns32GpuStateDeviceCount();
#else
    return 0;
#endif
}

std::size_t ckksRamRns32MaxSlots()
{
#ifdef USE_CUFHEPP
    return detail::rns32GpuStateMaxSlots();
#else
    return 0;
#endif
}

void shutdownCkksRamRuntime()
{
    auto& state = runtimeState();
    std::lock_guard<std::mutex> lock(state.mutex);
#ifdef USE_CUFHEPP
    detail::clearTuttiGpuState();
    detail::clearRns32GpuState();
#endif
    state.keyHandle = TuttiRefreshKeyHandle();
    state.autoLoadAttempted = false;
    state.autoLoadedPath.clear();
    state.rns32Lvl1Key.fill(0);
    state.hasRns32Key = false;
    state.rns32ExplicitMaxSlots = 0;
    state.rns32AutoLoadAttempted = false;
    state.rns32AutoLoadedPath.clear();
}

struct CkksHomomorphicRam::Impl {
    std::size_t addressWidth = 0;
    std::size_t cells = 1;
    std::size_t dataWidth = 0;
    std::size_t wrenWidth = 1;
    CkksRamBackend activeBackend = CkksRamBackend::CpuTfhe;
#ifdef USE_CUFHEPP
    std::unique_ptr<detail::GpuMultiBitRam> gpuRam;
#endif
    std::unique_ptr<CpuMultiBitRam> cpuRam;
};

CkksHomomorphicRam::CkksHomomorphicRam(std::size_t addressWidth,
                                       std::size_t dataWidth,
                                       std::size_t wrenWidth,
                                       CkksRamBackend backend,
                                       unsigned cudaDevices)
    : impl_(std::make_unique<Impl>())
{
    if (addressWidth > 16)
        throw std::invalid_argument(
            "CkksHomomorphicRam addressWidth exceeds 16");
    if (dataWidth == 0 || wrenWidth == 0 || (dataWidth % wrenWidth) != 0)
        throw std::invalid_argument(
            "CkksHomomorphicRam requires dataWidth > 0, wrenWidth > 0, and "
            "dataWidth % wrenWidth == 0");

    impl_->addressWidth = addressWidth;
    impl_->cells = std::size_t{1} << addressWidth;
    impl_->dataWidth = dataWidth;
    impl_->wrenWidth = wrenWidth;

    const std::size_t totalCells = dataWidth * impl_->cells;
    const std::size_t autoRns32Slots = computeAutoRns32Slots(totalCells);
    auto ensureRns32ForThisRam = [&]() {
        auto& state = runtimeState();
        std::lock_guard<std::mutex> lock(state.mutex);
        return ensureCkksRamRns32RuntimeLocked(state, cudaDevices,
                                               autoRns32Slots, totalCells);
    };

    CkksRamBackend resolved = backend;
    bool hasRns32 = false;
    bool hasTutti = false;

    if (resolved == CkksRamBackend::Auto) {
#ifdef USE_CUFHEPP
        if (cudaDevices > 0) {
            hasRns32 = ensureRns32ForThisRam();
            if (hasRns32) {
                resolved = CkksRamBackend::GpuRns32;
            }
            else {
                hasTutti = ensureCkksRamTuttiRuntime(cudaDevices);
                resolved = hasTutti ? CkksRamBackend::GpuTutti
                                    : CkksRamBackend::GpuTfhe;
            }
        }
        else
#endif
        {
            hasTutti = ensureCkksRamTuttiRuntime(0);
            resolved = hasTutti ? CkksRamBackend::CpuTutti
                                : CkksRamBackend::CpuTfhe;
        }
    }

    if (resolved == CkksRamBackend::Legacy) {
        throw std::invalid_argument(
            "CkksHomomorphicRam cannot be constructed with Legacy backend");
    }

    if (resolved == CkksRamBackend::GpuRns32) {
#ifdef USE_CUFHEPP
        if (cudaDevices == 0) {
            throw std::runtime_error(
                "GPU RNS32 CKKS RAM backend requires at least 1 CUDA device");
        }
        if (!hasRns32) {
            hasRns32 = ensureRns32ForThisRam();
        }
        if (!hasRns32) {
            throw std::runtime_error(
                "GPU RNS32 CKKS RAM backend requested, but no RNS32 secret key "
                "was configured. Call Tangor::initializeCkksRamRns32Key(sk, "
                "numGpus) or set TANGOR_RNS32_SECRET_KEY=/path/to/secret.key.");
        }
#else
        throw std::runtime_error(
            "GPU RNS32 CKKS RAM backend requires a USE_CUFHEPP=ON build");
#endif
    }

    if (resolved == CkksRamBackend::GpuTutti ||
        resolved == CkksRamBackend::GpuTfhe) {
#ifdef USE_CUFHEPP
        if (cudaDevices == 0) {
            if (backend == CkksRamBackend::GpuTutti) {
                hasTutti = ensureCkksRamTuttiRuntime(0);
                if (hasTutti) {
                    resolved = CkksRamBackend::CpuTutti;
                }
                else {
                    throw std::runtime_error(
                        "GPU CKKS RAM backend requested with 0 CUDA devices");
                }
            }
            else {
                throw std::runtime_error(
                    "GPU CKKS RAM backend requested with 0 CUDA devices");
            }
        }
#else
        if (backend == CkksRamBackend::GpuTutti) {
            hasTutti = ensureCkksRamTuttiRuntime(0);
            if (hasTutti) {
                resolved = CkksRamBackend::CpuTutti;
            }
            else {
                throw std::runtime_error(
                    "GPU CKKS RAM backend requires a USE_CUFHEPP=ON build");
            }
        }
        else {
            throw std::runtime_error(
                "GPU CKKS RAM backend requires a USE_CUFHEPP=ON build");
        }
#endif
    }

    if (resolved == CkksRamBackend::GpuTutti ||
        resolved == CkksRamBackend::CpuTutti) {
        if (!hasTutti) {
            hasTutti = ensureCkksRamTuttiRuntime(
                resolved == CkksRamBackend::GpuTutti ? cudaDevices : 0);
        }
        if (!hasTutti) {
            throw std::runtime_error(
                "TUTTI CKKS RAM backend requested, but no TUTTI Boolean "
                "refresh key was found. Generate one with `tangor-tutti-keygen "
                "-i secret.key -o <eval.key>.tutti` or set TANGOR_TUTTI_KEY.");
        }
    }

    impl_->activeBackend = resolved;

    if (resolved == CkksRamBackend::GpuRns32 ||
        resolved == CkksRamBackend::GpuTutti ||
        resolved == CkksRamBackend::GpuTfhe) {
#ifdef USE_CUFHEPP
        const auto mode =
            (resolved == CkksRamBackend::GpuRns32)
                ? detail::GpuRamRefreshMode::Rns32
                : ((resolved == CkksRamBackend::GpuTutti)
                       ? detail::GpuRamRefreshMode::Tutti
                       : detail::GpuRamRefreshMode::Tfhe);
        const std::size_t rns32Slots =
            (resolved == CkksRamBackend::GpuRns32) ? ckksRamRns32MaxSlots() : 0;
        impl_->gpuRam = std::make_unique<detail::GpuMultiBitRam>(
            addressWidth, dataWidth, wrenWidth, mode, cudaDevices, rns32Slots);
#endif
    }
    else {
        TuttiRefreshKeyHandle keyCopy;
        {
            auto& state = runtimeState();
            std::lock_guard<std::mutex> lock(state.mutex);
            keyCopy = state.keyHandle;
        }
        impl_->cpuRam = std::make_unique<CpuMultiBitRam>(
            addressWidth, dataWidth, wrenWidth,
            resolved == CkksRamBackend::CpuTutti, std::move(keyCopy));
    }
}

CkksHomomorphicRam::~CkksHomomorphicRam() = default;

std::size_t CkksHomomorphicRam::addressWidth() const
{
    return impl_->addressWidth;
}
std::size_t CkksHomomorphicRam::cells() const { return impl_->cells; }
std::size_t CkksHomomorphicRam::dataWidth() const { return impl_->dataWidth; }
std::size_t CkksHomomorphicRam::wrenWidth() const { return impl_->wrenWidth; }
CkksRamBackend CkksHomomorphicRam::activeBackend() const
{
    return impl_->activeBackend;
}

void CkksHomomorphicRam::uploadPlane(std::size_t bitPlane,
                                     const Cell* planeCells)
{
    if (bitPlane >= impl_->dataWidth)
        throw std::out_of_range("CkksHomomorphicRam bitPlane out of range");
#ifdef USE_CUFHEPP
    if (impl_->gpuRam) {
        impl_->gpuRam->uploadPlane(bitPlane, planeCells);
        return;
    }
#endif
    impl_->cpuRam->uploadPlane(bitPlane, planeCells);
}

void CkksHomomorphicRam::downloadPlane(std::size_t bitPlane,
                                       Cell* planeCells) const
{
    if (bitPlane >= impl_->dataWidth)
        throw std::out_of_range("CkksHomomorphicRam bitPlane out of range");
#ifdef USE_CUFHEPP
    if (impl_->gpuRam) {
        impl_->gpuRam->downloadPlane(bitPlane, planeCells);
        return;
    }
#endif
    impl_->cpuRam->downloadPlane(bitPlane, planeCells);
}

void CkksHomomorphicRam::uploadAll(const Cell* planeMajorCells)
{
#ifdef USE_CUFHEPP
    if (impl_->gpuRam) {
        impl_->gpuRam->uploadAll(planeMajorCells);
        return;
    }
#endif
    impl_->cpuRam->uploadAll(planeMajorCells);
}

void CkksHomomorphicRam::downloadAll(Cell* planeMajorCells) const
{
#ifdef USE_CUFHEPP
    if (impl_->gpuRam) {
        impl_->gpuRam->downloadAll(planeMajorCells);
        return;
    }
#endif
    impl_->cpuRam->downloadAll(planeMajorCells);
}

void CkksHomomorphicRam::read(const Wire* addr, Wire* rdataOut,
                              const TFHEpp::EvalKey& ek,
                              CkksRamTimings* timings)
{
#ifdef USE_CUFHEPP
    if (impl_->gpuRam) {
        (void)ek;
        impl_->gpuRam->read(addr, rdataOut, timings);
        return;
    }
#endif
    impl_->cpuRam->read(addr, rdataOut, ek, timings);
}

void CkksHomomorphicRam::writeAndRefresh(const Wire* wren, const Wire* wdata,
                                         const TFHEpp::EvalKey& ek,
                                         CkksRamTimings* timings)
{
#ifdef USE_CUFHEPP
    if (impl_->gpuRam) {
        (void)ek;
        impl_->gpuRam->writeAndRefresh(wren, wdata, timings);
        return;
    }
#endif
    impl_->cpuRam->writeAndRefresh(wren, wdata, ek, timings);
}

void CkksHomomorphicRam::access(const Wire* addr, const Wire* wren,
                                const Wire* wdata, Wire* rdataOut,
                                const TFHEpp::EvalKey& ek,
                                CkksRamTimings* timings)
{
    read(addr, rdataOut, ek, timings);
    writeAndRefresh(wren, wdata, ek, timings);
}

#else

TuttiRefreshKeyHandle generateTuttiRefreshKey(const TFHEpp::SecretKey&, bool)
{
    throw std::runtime_error(
        "TFHEpp extended multilimb parameters are unavailable");
}
void saveTuttiRefreshKey(const std::string&, const TuttiRefreshKeyHandle&)
{
    throw std::runtime_error(
        "TFHEpp extended multilimb parameters are unavailable");
}
TuttiRefreshKeyHandle loadTuttiRefreshKey(const std::string&, bool)
{
    throw std::runtime_error(
        "TFHEpp extended multilimb parameters are unavailable");
}
void setCkksRamEvalKeyPath(const std::string&) {}
std::string ckksRamEvalKeyPath() { return {}; }
void initializeCkksRamTuttiKey(const TuttiRefreshKeyHandle&, unsigned) {}
bool initializeCkksRamTuttiKeyFromFile(const std::string&, unsigned)
{
    return false;
}
bool ensureCkksRamTuttiRuntime(unsigned) { return false; }
bool hasCkksRamTuttiKey() { return false; }
bool hasCkksRamTuttiGpu() { return false; }
unsigned ckksRamTuttiGpuCount() { return 0; }
void initializeCkksRamRns32Key(const TFHEpp::SecretKey&, unsigned, std::size_t)
{
    throw std::runtime_error(
        "TFHEpp extended multilimb parameters are unavailable");
}
void initializeCkksRamRns32Key(const TFHEpp::Key<TFHEpp::lvl1param>&, unsigned,
                               std::size_t)
{
    throw std::runtime_error(
        "TFHEpp extended multilimb parameters are unavailable");
}
bool initializeCkksRamRns32KeyFromFile(const std::string&, unsigned,
                                       std::size_t)
{
    return false;
}
bool ensureCkksRamRns32Runtime(unsigned, std::size_t) { return false; }
bool hasCkksRamRns32Key() { return false; }
bool hasCkksRamRns32Gpu() { return false; }
unsigned ckksRamRns32GpuCount() { return 0; }
std::size_t ckksRamRns32MaxSlots() { return 0; }
void shutdownCkksRamRuntime() {}

struct CkksHomomorphicRam::Impl {};
CkksHomomorphicRam::CkksHomomorphicRam(std::size_t, std::size_t, std::size_t,
                                       CkksRamBackend, unsigned)
{
    throw std::runtime_error(
        "TFHEpp extended multilimb parameters are unavailable");
}
CkksHomomorphicRam::~CkksHomomorphicRam() = default;
std::size_t CkksHomomorphicRam::addressWidth() const { return 0; }
std::size_t CkksHomomorphicRam::cells() const { return 0; }
std::size_t CkksHomomorphicRam::dataWidth() const { return 0; }
std::size_t CkksHomomorphicRam::wrenWidth() const { return 0; }
CkksRamBackend CkksHomomorphicRam::activeBackend() const
{
    return CkksRamBackend::Legacy;
}
void CkksHomomorphicRam::uploadPlane(std::size_t, const Cell*) {}
void CkksHomomorphicRam::downloadPlane(std::size_t, Cell*) const {}
void CkksHomomorphicRam::uploadAll(const Cell*) {}
void CkksHomomorphicRam::downloadAll(Cell*) const {}
void CkksHomomorphicRam::read(const Wire*, Wire*, const TFHEpp::EvalKey&,
                              CkksRamTimings*)
{
}
void CkksHomomorphicRam::writeAndRefresh(const Wire*, const Wire*,
                                         const TFHEpp::EvalKey&,
                                         CkksRamTimings*)
{
}
void CkksHomomorphicRam::access(const Wire*, const Wire*, const Wire*, Wire*,
                                const TFHEpp::EvalKey&, CkksRamTimings*)
{
}
#endif

}  // namespace Tangor
