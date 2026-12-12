#pragma once

#include "tangor_ckks_ram.hpp"

#include <ckks/tutti_boolean.hpp>

#include <memory>
#include <mutex>

namespace Tangor {

#ifdef TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS
using TuttiConfig = TFHEpp::CKKSTuttiBooleanLL13Config;
using TuttiSchedule = TFHEpp::CKKSTuttiSchedule<TuttiConfig>;
using TuttiParam = typename TuttiSchedule::Param;
using TuttiRefreshKey =
    TFHEpp::CKKSTuttiBooleanRefreshKey<TuttiConfig, TFHEpp::lvl1param>;

struct TuttiRefreshKeyHandle::Impl {
    std::unique_ptr<TuttiRefreshKey> key;
    mutable std::mutex cpuPrepareMutex;
    mutable bool cpuPrepared = false;

    const TuttiRefreshKey& ensureCpuPrepared() const;
};

#ifdef USE_CUFHEPP
namespace detail {

enum class GpuRamRefreshMode {
    Rns32,
    Tutti,
    Tfhe,
};

void uploadTuttiKeyToGpus(const TuttiRefreshKey& key, unsigned cudaDevices);
void clearTuttiGpuState();
bool hasTuttiGpuState();
unsigned tuttiGpuStateDeviceCount();

void initializeRns32Gpus(const TFHEpp::Key<TFHEpp::lvl1param>& lvl1Key,
                         unsigned cudaDevices, std::size_t maxSlots,
                         bool useCudaGraph);
void ensureRns32GpuEngines(const TFHEpp::Key<TFHEpp::lvl1param>& lvl1Key,
                           unsigned cudaDevices, std::size_t maxSlots,
                           bool useCudaGraph);
void clearRns32GpuState();
bool hasRns32GpuState();
unsigned rns32GpuStateDeviceCount();
std::size_t rns32GpuStateMaxSlots();

class GpuMultiBitRam {
public:
    using Wire = CkksHomomorphicRam::Wire;
    using Cell = CkksHomomorphicRam::Cell;

    GpuMultiBitRam(std::size_t addressWidth, std::size_t dataWidth,
                   std::size_t wrenWidth, GpuRamRefreshMode refreshMode,
                   unsigned cudaDevices, std::size_t rns32MaxSlots = 0);
    ~GpuMultiBitRam();

    GpuMultiBitRam(const GpuMultiBitRam&) = delete;
    GpuMultiBitRam& operator=(const GpuMultiBitRam&) = delete;

    void uploadPlane(std::size_t bitPlane, const Cell* planeCells);
    void downloadPlane(std::size_t bitPlane, Cell* planeCells) const;
    void uploadAll(const Cell* planeMajorCells);
    void downloadAll(Cell* planeMajorCells) const;

    void read(const Wire* addr, Wire* rdataOut, CkksRamTimings* timings);
    void writeAndRefresh(const Wire* wren, const Wire* wdata,
                         CkksRamTimings* timings);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace detail
#endif
#endif

}  // namespace Tangor
