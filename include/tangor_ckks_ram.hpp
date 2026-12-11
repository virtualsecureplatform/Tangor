#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "tangor_tfhe.hpp"

namespace Tangor {

enum class CkksRamBackend {
    Auto,      // GPU_TUTTI > GPU_TFHE (when CUDA enabled); CPU_TUTTI > CPU_TFHE (CPU-only)
    GpuTutti,  // CUDA multi-bit 2-prime NTT CMUX/demux + CKKSTuttiBooleanGpuLL13 refresh
    GpuTfhe,   // CUDA multi-bit 2-prime NTT CMUX/demux + BootstrapTLWE2TRLWEBatch refresh
    CpuTutti,  // CPU parallel demux + TFHEpp::CKKSTuttiBooleanRefresh
    CpuTfhe,   // CPU parallel demux + OpenMP BlindRotate<lvl01>
    Legacy,    // Original Iyokan per-cell RAM graph (Iyokan compatibility mode only)
};

struct CkksRamTimings {
    double addressSeconds = 0.0;
    double readSeconds = 0.0;
    double writeSeconds = 0.0;
    double refreshSeconds = 0.0;
};

// Parse TANGOR_RAM_BACKEND env var ("auto", "ckks", "tutti", "gpu_tutti",
// "gpu_tfhe", "cpu_tutti", "cpu_tfhe", "legacy"). Defaults to Auto.
CkksRamBackend configuredCkksRamBackend();
const char* ckksRamBackendName(CkksRamBackend backend);

// Resolve the TUTTI Boolean refresh key path:
//   1. TANGOR_TUTTI_KEY environment variable if set and non-empty.
//   2. "<evalKeyPath>.tutti" if evalKeyPath is non-empty and that file exists.
//   3. Empty string if no key file is found.
std::string resolveTuttiRefreshKeyPath(const std::string& evalKeyPath);

// Opaque handle holding a TFHEpp::CKKSTuttiBooleanRefreshKey<
//     TFHEpp::CKKSTuttiBooleanLL13Config, TFHEpp::lvl1param>.
class TuttiRefreshKeyHandle {
public:
    struct Impl;

    TuttiRefreshKeyHandle();
    explicit TuttiRefreshKeyHandle(std::shared_ptr<Impl> impl);
    ~TuttiRefreshKeyHandle();

    bool valid() const;
    const Impl* impl() const;
    Impl* impl();

private:
    std::shared_ptr<Impl> impl_;
};

// Generate a TUTTI Boolean refresh key for sk.key.getSubset<TFHEpp::lvl1param>().
// When prepareCpu is false (recommended for GPU-only or serialization), skips
// building the large CPU FFT caches.
TuttiRefreshKeyHandle generateTuttiRefreshKey(const TFHEpp::SecretKey& sk,
                                              bool prepareCpu = false);
void saveTuttiRefreshKey(const std::string& path,
                         const TuttiRefreshKeyHandle& key);
TuttiRefreshKeyHandle loadTuttiRefreshKey(const std::string& path,
                                          bool prepareCpu = false);

// Process-wide runtime holding the shared TUTTI Boolean refresh key (and
// per-GPU CKKSTuttiBooleanGpuLL13 uploads when CUDA is enabled).
// Also tracks the active eval.key path for Iyokan/KVSP sidecar discovery.
void setCkksRamEvalKeyPath(const std::string& evalKeyPath);
std::string ckksRamEvalKeyPath();
void initializeCkksRamTuttiKey(const TuttiRefreshKeyHandle& key,
                               unsigned cudaDevices);
bool initializeCkksRamTuttiKeyFromFile(const std::string& path,
                                       unsigned cudaDevices);
bool ensureCkksRamTuttiRuntime(unsigned cudaDevices);
bool hasCkksRamTuttiKey();
bool hasCkksRamTuttiGpu();
unsigned ckksRamTuttiGpuCount();
void shutdownCkksRamRuntime();

// Multi-bit read-before-write homomorphic RAM for TFHEpp::lvl1param cells
// with lvl0param circuit wire I/O (matching Tangor / Iyokan / KVSP).
//
// Memory layout: `dataWidth` bit-planes, each with `2^addressWidth` cells of
// `TFHEpp::TRLWE<TFHEpp::lvl1param>`. Plane `w`, word `addr` is at index
// `w * cells() + addr`.
// Write-enable lanes: `wrenWidth` must divide `dataWidth`; bit `w` uses
// `wren[w / (dataWidth / wrenWidth)]`.
class CkksHomomorphicRam {
public:
    using Wire = TFHEpp::TLWE<TFHEpp::lvl0param>;
    using Cell = TFHEpp::TRLWE<TFHEpp::lvl1param>;

    CkksHomomorphicRam(std::size_t addressWidth, std::size_t dataWidth,
                       std::size_t wrenWidth = 1,
                       CkksRamBackend backend = CkksRamBackend::Auto,
                       unsigned cudaDevices = 0);
    ~CkksHomomorphicRam();

    CkksHomomorphicRam(const CkksHomomorphicRam&) = delete;
    CkksHomomorphicRam& operator=(const CkksHomomorphicRam&) = delete;

    std::size_t addressWidth() const;
    std::size_t cells() const;
    std::size_t dataWidth() const;
    std::size_t wrenWidth() const;
    CkksRamBackend activeBackend() const;

    // Upload/download memory cells (plane-major: plane * cells() + addr).
    void uploadPlane(std::size_t bitPlane, const Cell* planeCells);
    void downloadPlane(std::size_t bitPlane, Cell* planeCells) const;
    void uploadAll(const Cell* planeMajorCells);
    void downloadAll(Cell* planeMajorCells) const;

    // Split-phase access:
    //   1. read() runs address CB + read tree across all bit-planes and writes
    //      `dataWidth` lvl0 TLWEs to `rdataOut`, while retaining address
    //      selectors and read results for writeAndRefresh().
    //   2. writeAndRefresh() runs MuxWoSE + demux write tree + refresh across
    //      all `dataWidth * cells()` cells (batching up to 4096 cells per TUTTI
    //      CKKS bootstrap and parallelizing across multiple GPUs when available).
    void read(const Wire* addr, Wire* rdataOut, const TFHEpp::EvalKey& ek,
              CkksRamTimings* timings = nullptr);
    void writeAndRefresh(const Wire* wren, const Wire* wdata,
                         const TFHEpp::EvalKey& ek,
                         CkksRamTimings* timings = nullptr);

    // Combined read + writeAndRefresh convenience call.
    void access(const Wire* addr, const Wire* wren, const Wire* wdata,
                Wire* rdataOut, const TFHEpp::EvalKey& ek,
                CkksRamTimings* timings = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace Tangor
