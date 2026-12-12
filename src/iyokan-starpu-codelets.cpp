#include "iyokan-starpu-codelets.hpp"
#include "tangor_ckks_ram.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include <starpu.h>

#ifdef USE_CUFHEPP
#include <cuda_runtime.h>
#include <include/cufhe_gpu.cuh>
#endif
#ifdef TANGOR_HAS_CUPTI
#include <cupti.h>
#include <cupti_activity.h>
#endif

namespace Tangor {
struct IyokanStarpuTask::State {
    std::atomic_bool finished{false};
    std::atomic_int error{0};
    std::atomic_size_t remaining{1};
    starpu_data_handle_t output{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
    std::chrono::steady_clock::time_point criticalQueuedAt{};
};

namespace {

using P = TFHEpp::lvl0param;

const TFHEpp::EvalKey* currentEvalKey = nullptr;
std::mutex backendMutex;
std::once_flag starpuInitOnce;
int starpuInitStatus = -1;
bool starpuRunning = false;
unsigned configuredCpuWorkers = 0;
unsigned configuredCudaDevices = 0;
unsigned configuredFrontendWorkers = 0;
std::vector<int> cudaWorkerIds;
std::atomic_uint nextCudaWorker{0};

using ProfileClock = std::chrono::steady_clock;
constexpr size_t profileKindCount = 8;

struct ProfileMetric {
    std::atomic_uint64_t samples{0};
    std::atomic_uint64_t operations{0};
    std::atomic_uint64_t totalNanoseconds{0};
    std::atomic_uint64_t maximumNanoseconds{0};
};

std::array<ProfileMetric, profileKindCount> profileMetrics;
std::atomic_size_t gateMaximumQueueDepth{0};
std::atomic_size_t ramMaximumQueueDepth{0};
std::atomic_size_t gateProfileSlots{0};
std::atomic_size_t ramProfileSlots{0};
std::array<std::atomic_uint64_t, 9> gateProfileKindCounts{};
std::array<std::atomic_uint64_t, 9> gateProfileKindServiceNanoseconds{};
thread_local ProfileClock::time_point captureProfileStart;
thread_local std::uint64_t captureProfileCmuxOperations = 0;
thread_local bool captureProfileActive = false;

size_t profileIndex(IyokanProfileKind kind)
{
    return static_cast<size_t>(kind);
}

const char* gateProfileName(IyokanBinaryGate gate)
{
    constexpr std::array<const char*, 9> names{
        "and", "nand", "andnot", "or", "nor", "ornot", "xor", "xnor",
        "mux"};
    return names.at(static_cast<size_t>(gate));
}

const char* profileName(IyokanProfileKind kind)
{
    switch (kind) {
    case IyokanProfileKind::CpuCmuxChain: return "cpu_cmux_chain";
    case IyokanProfileKind::MuxWoSE: return "cpu_mux_without_sample_extract";
    case IyokanProfileKind::SampleExtractIdentityKeySwitch:
        return "cpu_sample_extract_identity_keyswitch";
    case IyokanProfileKind::CircuitBootstrap:
        return "cpu_circuit_bootstrap";
    case IyokanProfileKind::CudaGateQueue: return "cuda_gate_queue";
    case IyokanProfileKind::CudaGateService: return "cuda_gate_service";
    case IyokanProfileKind::CudaRamQueue: return "cuda_ram_queue";
    case IyokanProfileKind::CudaRamService: return "cuda_ram_service";
    }
    return "unknown";
}

template <class T>
void updateMaximum(std::atomic<T>& maximum, T value)
{
    T previous = maximum.load(std::memory_order_relaxed);
    while (previous < value &&
           !maximum.compare_exchange_weak(previous, value,
                                          std::memory_order_relaxed)) {
    }
}

std::uint64_t profileElapsed(ProfileClock::time_point start,
                             ProfileClock::time_point end)
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count());
}

void printRuntimeProfile()
{
    if (!iyokanRuntimeProfileEnabled()) return;
    std::fprintf(stderr, "\nTangor runtime profile (TANGOR_RUNTIME_PROFILE=1):\n");
    for (size_t i = 0; i < profileMetrics.size(); ++i) {
        const auto kind = static_cast<IyokanProfileKind>(i);
        const auto& metric = profileMetrics[i];
        const std::uint64_t samples =
            metric.samples.load(std::memory_order_relaxed);
        if (samples == 0) continue;
        const std::uint64_t operations =
            metric.operations.load(std::memory_order_relaxed);
        const std::uint64_t total =
            metric.totalNanoseconds.load(std::memory_order_relaxed);
        const std::uint64_t maximum =
            metric.maximumNanoseconds.load(std::memory_order_relaxed);
        std::fprintf(stderr,
                     "TPROF:%s:samples=%llu:operations=%llu:total_ms=%.3f:"
                     "avg_us=%.3f:max_us=%.3f\n",
                     profileName(kind),
                     static_cast<unsigned long long>(samples),
                     static_cast<unsigned long long>(operations),
                     static_cast<double>(total) / 1.0e6,
                     static_cast<double>(total) / samples / 1.0e3,
                     static_cast<double>(maximum) / 1.0e3);
    }
    const size_t gateSlots = gateProfileSlots.load(std::memory_order_relaxed);
    const size_t ramSlots = ramProfileSlots.load(std::memory_order_relaxed);
    const auto slotWorkMilliseconds = [](IyokanProfileKind kind,
                                         size_t slots) {
        if (slots == 0) return 0.0;
        const auto total = profileMetrics[profileIndex(kind)]
                               .totalNanoseconds.load(std::memory_order_relaxed);
        return static_cast<double>(total) / slots / 1.0e6;
    };
    std::fprintf(stderr,
                 "TPROF:cuda_gate_pool:slots=%zu:max_queue_depth=%zu:"
                 "slot_work_ms=%.3f\n",
                 gateSlots,
                 gateMaximumQueueDepth.load(std::memory_order_relaxed),
                 slotWorkMilliseconds(IyokanProfileKind::CudaGateService,
                                      gateSlots));
    std::fprintf(stderr,
                 "TPROF:cuda_ram_pool:slots=%zu:max_queue_depth=%zu:"
                 "slot_work_ms=%.3f\n",
                 ramSlots,
                 ramMaximumQueueDepth.load(std::memory_order_relaxed),
                 slotWorkMilliseconds(IyokanProfileKind::CudaRamService,
                                      ramSlots));
    constexpr std::array<const char*, 9> gateNames{
        "and", "nand", "andnot", "or", "nor", "ornot", "xor", "xnor",
        "mux"};
    for (size_t i = 0; i < gateNames.size(); ++i) {
        const auto count =
            gateProfileKindCounts[i].load(std::memory_order_relaxed);
        if (count != 0)
            std::fprintf(stderr,
                         "TPROF:cuda_gate_kind:%s=%llu:service_avg_us=%.3f\n",
                         gateNames[i],
                         static_cast<unsigned long long>(count),
                         static_cast<double>(gateProfileKindServiceNanoseconds[i]
                                                 .load(std::memory_order_relaxed)) /
                             count / 1.0e3);
    }
}

std::mutex persistentHandlesMutex;
std::unordered_map<P::T*, starpu_data_handle_t> persistentHandles;
std::unordered_map<void*, starpu_data_handle_t> persistentVariableHandles;
std::atomic_bool hasPersistentHandles{false};
std::atomic_bool hasPersistentVariableHandles{false};
thread_local bool captureActive = false;
thread_local std::shared_ptr<IyokanStarpuTask> capturedTask;
std::atomic_bool criticalProfileEnabled{false};
std::atomic_uint64_t nextCriticalOperationId{1};
std::mutex criticalProfileMutex;
ProfileClock::time_point criticalCycleStart = ProfileClock::now();
std::vector<IyokanCriticalOperation> criticalOperations;
std::vector<unsigned> criticalGateBlockBudgets;
std::vector<unsigned> criticalRamBlockBudgets;
thread_local int captureCriticalNodeId = -1;
thread_local std::string captureCriticalKind;
thread_local int captureGatePriority = 0;

#ifdef TANGOR_HAS_CUPTI
struct RawCudaActivity {
    std::uint32_t correlationId = 0;
    std::string kind;
    std::string name;
    std::uint64_t start = 0, end = 0, bytes = 0;
    int device = -1;
    std::uint64_t stream = 0;
    int gridX = 0, gridY = 0, gridZ = 0;
    int blockX = 0, blockY = 0, blockZ = 0;
};

std::once_flag cuptiInitializeOnce;
std::atomic_bool cuptiCapturing{false};
std::atomic_bool cuptiFailed{false};
std::atomic_uint64_t cuptiDroppedRecords{0};
std::unordered_map<std::uint32_t, std::uint64_t> cuptiCorrelations;
std::vector<RawCudaActivity> rawCudaActivities;
std::uint64_t cuptiCycleStartTimestamp = 0, cuptiCycleEndTimestamp = 0;
std::uint64_t hostCycleStartTimestamp = 0, hostCycleEndTimestamp = 0;
std::uint64_t cuptiClockUncertainty = 0;

std::uint64_t steadyEpochNanoseconds(ProfileClock::time_point value)
{
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            value.time_since_epoch()).count());
}

void sampleCuptiClock(std::uint64_t& cuptiTimestamp,
                      std::uint64_t& hostTimestamp)
{
    const auto before = ProfileClock::now();
    if (cuptiGetTimestamp(&cuptiTimestamp) != CUPTI_SUCCESS) {
        cuptiFailed.store(true, std::memory_order_relaxed);
        cuptiTimestamp = 0;
    }
    const auto after = ProfileClock::now();
    hostTimestamp = (steadyEpochNanoseconds(before) +
                     steadyEpochNanoseconds(after)) / 2;
    cuptiClockUncertainty = std::max(
        cuptiClockUncertainty, profileElapsed(before, after));
}

void CUPTIAPI criticalBufferRequested(std::uint8_t** buffer, size_t* size,
                                      size_t* maximumRecords)
{
    constexpr size_t bufferSize = 4 * 1024 * 1024;
    *buffer = static_cast<std::uint8_t*>(std::malloc(bufferSize));
    *size = *buffer ? bufferSize : 0;
    *maximumRecords = 0;
    if (!*buffer) cuptiFailed.store(true, std::memory_order_relaxed);
}

void CUPTIAPI criticalBufferCompleted(CUcontext context, std::uint32_t stream,
                                      std::uint8_t* buffer, size_t,
                                      size_t validSize)
{
    if (buffer == nullptr) return;
    if (cuptiCapturing.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(criticalProfileMutex);
        CUpti_Activity* record = nullptr;
        while (cuptiActivityGetNextRecord(buffer, validSize, &record) ==
               CUPTI_SUCCESS) {
            if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
                const auto* correlation =
                    reinterpret_cast<const CUpti_ActivityExternalCorrelation*>(record);
                if (correlation->externalKind ==
                    CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0)
                    cuptiCorrelations[correlation->correlationId] =
                        correlation->externalId;
            }
            else if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                const auto* kernel =
                    reinterpret_cast<const CUpti_ActivityKernel12*>(record);
                rawCudaActivities.push_back(
                    {kernel->correlationId, "kernel",
                     kernel->name ? kernel->name : "", kernel->start,
                     kernel->end, 0, static_cast<int>(kernel->deviceId),
                     kernel->streamId, kernel->gridX, kernel->gridY,
                     kernel->gridZ, kernel->blockX, kernel->blockY,
                     kernel->blockZ});
            }
            else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                const auto* copy =
                    reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
                const char* copyName = "memcpy";
                switch (copy->copyKind) {
                case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: copyName = "h2d"; break;
                case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: copyName = "d2h"; break;
                case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: copyName = "d2d"; break;
                case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: copyName = "h2h"; break;
                default: break;
                }
                rawCudaActivities.push_back(
                    {copy->correlationId, "memcpy", copyName, copy->start,
                     copy->end, copy->bytes, static_cast<int>(copy->deviceId),
                     copy->streamId});
            }
        }
        size_t dropped = 0;
        if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) ==
            CUPTI_SUCCESS)
            cuptiDroppedRecords.fetch_add(dropped, std::memory_order_relaxed);
    }
    std::free(buffer);
}

void initializeCriticalCupti()
{
    std::call_once(cuptiInitializeOnce, [] {
        if (cuptiActivityRegisterCallbacks(criticalBufferRequested,
                                           criticalBufferCompleted) !=
                CUPTI_SUCCESS ||
            // External-correlation records are emitted for CUDA API activity
            // records.  The custom pools launch through the runtime API, so
            // enabling EXTERNAL_CORRELATION alone cannot connect a kernel or
            // copy correlationId back to our operation ID.
            cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME) != CUPTI_SUCCESS ||
            cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) !=
                CUPTI_SUCCESS ||
            cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY) != CUPTI_SUCCESS ||
            cuptiActivityEnable(CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) !=
                CUPTI_SUCCESS)
            cuptiFailed.store(true, std::memory_order_relaxed);
    });
}

class CriticalCuptiCorrelation {
public:
    explicit CriticalCuptiCorrelation(std::uint64_t operationId)
        : active_(operationId != 0 && iyokanCriticalProfileEnabled())
    {
        if (active_ && cuptiActivityPushExternalCorrelationId(
                           CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0,
                           operationId) != CUPTI_SUCCESS) {
            cuptiFailed.store(true, std::memory_order_relaxed);
            active_ = false;
        }
    }
    ~CriticalCuptiCorrelation()
    {
        if (!active_) return;
        std::uint64_t ignored = 0;
        if (cuptiActivityPopExternalCorrelationId(
                CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &ignored) !=
            CUPTI_SUCCESS)
            cuptiFailed.store(true, std::memory_order_relaxed);
    }
private:
    bool active_;
};
#else
class CriticalCuptiCorrelation {
public:
    explicit CriticalCuptiCorrelation(std::uint64_t) {}
};
#endif

std::uint64_t criticalNanoseconds(ProfileClock::time_point value)
{
    if (value <= criticalCycleStart) return 0;
    return profileElapsed(criticalCycleStart, value);
}

void appendCriticalOperation(std::uint64_t id, int nodeId,
                             const std::string& resource,
                             const std::string& kind,
                             ProfileClock::time_point queued,
                             ProfileClock::time_point started,
                             ProfileClock::time_point finished, int device,
                             std::uint64_t stream, unsigned batch = 1,
                             ProfileClock::time_point submitted = {})
{
    if (!criticalProfileEnabled.load(std::memory_order_relaxed)) return;
    IyokanCriticalOperation operation;
    operation.id = id;
    operation.nodeId = nodeId;
    operation.resource = resource;
    operation.kind = kind;
    operation.submittedNs = criticalNanoseconds(
        submitted == ProfileClock::time_point{} ? queued : submitted);
    operation.queuedNs = criticalNanoseconds(queued);
    operation.startedNs = criticalNanoseconds(started);
    operation.finishedNs = criticalNanoseconds(finished);
    operation.device = device;
    operation.stream = stream;
    operation.batch = batch;
    std::lock_guard<std::mutex> lock(criticalProfileMutex);
    criticalOperations.push_back(std::move(operation));
}

std::uint64_t currentThreadCPUNanoseconds()
{
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0) return 0;
    return static_cast<std::uint64_t>(value.tv_sec) * 1000000000ULL +
           static_cast<std::uint64_t>(value.tv_nsec);
}

void initializeCriticalState(
    const std::shared_ptr<IyokanStarpuTask::State>& state)
{
    if (!criticalProfileEnabled.load(std::memory_order_relaxed)) return;
    state->criticalOperationId = nextCriticalOperationId.fetch_add(
        1, std::memory_order_relaxed);
    state->criticalNodeId = captureCriticalNodeId;
    state->criticalKind = captureCriticalKind;
    state->criticalQueuedAt = ProfileClock::now();
}

class CriticalStarpuCpuSpan {
public:
    CriticalStarpuCpuSpan()
    {
        if (!iyokanCriticalProfileEnabled()) return;
        started_ = ProfileClock::now();
        cpuStarted_ = currentThreadCPUNanoseconds();
        starpu_task* task = starpu_task_get_current();
        if (task == nullptr || task->callback_arg == nullptr) return;
        const auto* holder = static_cast<const std::shared_ptr<
            IyokanStarpuTask::State>*>(task->callback_arg);
        state_ = holder->get();
    }

    ~CriticalStarpuCpuSpan()
    {
        if (state_ == nullptr || state_->criticalOperationId == 0) return;
        const auto finished = ProfileClock::now();
        IyokanCriticalOperation operation;
        operation.id = state_->criticalOperationId;
        operation.nodeId = state_->criticalNodeId;
        operation.resource = "starpu_cpu";
        operation.kind = state_->criticalKind;
        operation.submittedNs = criticalNanoseconds(state_->criticalQueuedAt);
        operation.queuedNs = criticalNanoseconds(state_->criticalQueuedAt);
        operation.startedNs = criticalNanoseconds(started_);
        operation.finishedNs = criticalNanoseconds(finished);
        operation.threadCpuNs = currentThreadCPUNanoseconds() - cpuStarted_;
        std::lock_guard<std::mutex> lock(criticalProfileMutex);
        criticalOperations.push_back(std::move(operation));
    }

private:
    IyokanStarpuTask::State* state_ = nullptr;
    ProfileClock::time_point started_;
    std::uint64_t cpuStarted_ = 0;
};

struct CMUXBatchArguments {
    unsigned count;
    struct Operation {
        unsigned output;
        unsigned select;
        unsigned whenTrue;
        unsigned whenFalse;
    } operations[1];
};

struct PendingCMUX {
    IyokanTRLWE* output;
    const IyokanTRGSWFFT* select;
    const IyokanTRLWE* whenTrue;
    const IyokanTRLWE* whenFalse;
};

thread_local std::vector<PendingCMUX> pendingCMUX;
bool cudaCMUXBatchingEnabled = false;
bool cudaGatePoolEnabled = false;

#ifdef USE_CUFHEPP
static unsigned parsePositiveEnvOrDefault(const char* name, unsigned fallback)
{
    const char* const raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<unsigned>::max())
        throw std::runtime_error(std::string(name) + " must be a positive integer");
    return static_cast<unsigned>(parsed);
}

static unsigned parseNonNegativeEnvOrDefault(const char* name, unsigned fallback)
{
    const char* const raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' ||
        parsed > std::numeric_limits<unsigned>::max())
        throw std::runtime_error(std::string(name) + " must be a non-negative integer");
    return static_cast<unsigned>(parsed);
}

static cufhe::GateOpKind toCufheGateKind(IyokanBinaryGate gate)
{
    switch (gate) {
    case IyokanBinaryGate::AND:    return cufhe::GateOpKind::AND;
    case IyokanBinaryGate::NAND:   return cufhe::GateOpKind::NAND;
    case IyokanBinaryGate::ANDNOT: return cufhe::GateOpKind::ANDYN;
    case IyokanBinaryGate::OR:     return cufhe::GateOpKind::OR;
    case IyokanBinaryGate::NOR:    return cufhe::GateOpKind::NOR;
    case IyokanBinaryGate::ORNOT:  return cufhe::GateOpKind::ORYN;
    case IyokanBinaryGate::XOR:    return cufhe::GateOpKind::XOR;
    case IyokanBinaryGate::XNOR:   return cufhe::GateOpKind::XNOR;
    case IyokanBinaryGate::MUX:    return cufhe::GateOpKind::MUX;
    }
    return cufhe::GateOpKind::NAND;
}

// Unified multi-GPU priority pool for all A100 workloads:
//   P0: CircuitBootstrapping (lvl02 ManyLUT blind rotation + parallel CPU subset KS/FFT)
//   P1: HomMUXwoSE (lvl01 2x BR -> TRLWE)
//   P2: Logic gates (strict FIFO binary + MUX via MixedGateBootstrapBatch)
//   P3: RAM cell refreshes (BootstrapTLWE2TRLWEBatch, chunked while gates are active)
//
// All 4 job classes bypass StarPU task submission/completion round-trips and
// publish IyokanStarpuTask::State::finished directly once host outputs are written.
struct RamBootstrapJob {
    IyokanTRLWE* output;
    IyokanTLWE input;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{};
    ProfileClock::time_point launchedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
};

struct GateBootstrapJob {
    IyokanBinaryGate gate;
    IyokanTLWE* output;
    const IyokanTLWE* first;
    const IyokanTLWE* second;
    const IyokanTLWE* third = nullptr;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{};
    ProfileClock::time_point launchedAt{};
    ProfileClock::time_point submittedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
    int priority = 0;
    std::uint64_t seq = 0;
};

struct GateBootstrapJobLess {
    bool operator()(const GateBootstrapJob& a, const GateBootstrapJob& b) const
    {
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.seq > b.seq;
    }
};

struct MuxWoSEJob {
    IyokanTRLWE* output;
    const IyokanTLWE* select;
    const IyokanTLWE* whenTrue;
    const IyokanTLWE* whenFalse;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{};
    ProfileClock::time_point launchedAt{};
    ProfileClock::time_point submittedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
};

struct CircuitBootstrapJob {
    IyokanTRGSWFFT* outputNormal;
    IyokanTRGSWFFT* outputInverted;  // nullptr for Subset / SubsetInv
    bool invertInput;
    IyokanTLWE input;
    const TFHEpp::EvalKey* evalKey;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{};
    ProfileClock::time_point launchedAt{};
    ProfileClock::time_point submittedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
};

class UnifiedCudaPool {
public:
    std::shared_ptr<IyokanStarpuTask> submitGate(
        IyokanBinaryGate gate, IyokanTLWE* output,
        const IyokanTLWE* first, const IyokanTLWE* second,
        const IyokanTLWE* third, unsigned devices)
    {
        start(devices);
        auto state = std::make_shared<IyokanStarpuTask::State>();
        initializeCriticalState(state);
        const auto now = ProfileClock::now();
        GateBootstrapJob job{
            gate, output, first, second, third, state,
            now, {}, state->criticalQueuedAt,
            state->criticalOperationId, state->criticalNodeId,
            state->criticalKind, captureGatePriority, 0};
        if (iyokanRuntimeProfileEnabled())
            gateProfileKindCounts[static_cast<size_t>(gate)].fetch_add(
                1, std::memory_order_relaxed);
        bool wakeAll = false;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            const size_t cost = (gate == IyokanBinaryGate::MUX) ? 2 : 1;
            job.seq = nextGateSeq_++;
            gateJobs_.push_back(std::move(job));
            std::push_heap(gateJobs_.begin(), gateJobs_.end(),
                           GateBootstrapJobLess{});
            pendingGateBR_ += cost;
            lastGateArrival_ = now;
            if (iyokanRuntimeProfileEnabled())
                updateMaximum(gateMaximumQueueDepth, gateJobs_.size());
            wakeAll = (idleDevices_ > 1 && pendingGateBR_ > narrowGateLimitBR_);
            updateFastReadyLocked();
        }
        if (wakeAll) ready_.notify_all();
        else ready_.notify_one();
        return std::shared_ptr<IyokanStarpuTask>(
            new IyokanStarpuTask(std::move(state)));
    }

    std::shared_ptr<IyokanStarpuTask> submitMuxWoSE(
        IyokanTRLWE& output, const IyokanTLWE& select,
        const IyokanTLWE& whenTrue, const IyokanTLWE& whenFalse,
        unsigned devices)
    {
        start(devices);
        auto state = std::make_shared<IyokanStarpuTask::State>();
        initializeCriticalState(state);
        const auto now = ProfileClock::now();
        MuxWoSEJob job{
            &output, &select, &whenTrue, &whenFalse, state,
            now, {}, state->criticalQueuedAt,
            state->criticalOperationId, state->criticalNodeId,
            state->criticalKind};
        bool wakeAll = false;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            muxWoSEJobs_.push_back(std::move(job));
            lastMuxWoSEArrival_ = now;
            wakeAll = (idleDevices_ > 1 && muxWoSEJobs_.size() > narrowMuxWoSELimit_);
            updateFastReadyLocked();
        }
        if (wakeAll) ready_.notify_all();
        else ready_.notify_one();
        return std::shared_ptr<IyokanStarpuTask>(
            new IyokanStarpuTask(std::move(state)));
    }

    std::shared_ptr<IyokanStarpuTask> submitCircuitBootstrap(
        IyokanTRGSWFFT* outputNormal, IyokanTRGSWFFT* outputInverted,
        bool invertInput, const IyokanTLWE& input,
        const TFHEpp::EvalKey& evalKey, unsigned devices)
    {
        start(devices);
        ensureCBPostWorkers();
        auto state = std::make_shared<IyokanStarpuTask::State>();
        initializeCriticalState(state);
        const auto now = ProfileClock::now();
        CircuitBootstrapJob job{
            outputNormal, outputInverted, invertInput, input, &evalKey, state,
            now, {}, state->criticalQueuedAt,
            state->criticalOperationId, state->criticalNodeId,
            state->criticalKind};
        bool wakeAll = false;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            cbJobs_.push_back(std::move(job));
            lastCBArrival_ = now;
            wakeAll = (idleDevices_ > 1 && cbJobs_.size() > narrowCBLimit_);
            updateFastReadyLocked();
        }
        if (wakeAll) ready_.notify_all();
        else ready_.notify_one();
        return std::shared_ptr<IyokanStarpuTask>(
            new IyokanStarpuTask(std::move(state)));
    }

    std::shared_ptr<IyokanStarpuTask> submitRam(
        IyokanTRLWE& output, const IyokanTLWE& input, unsigned devices)
    {
        return submitRamBatch({&output}, {input}, devices);
    }

    std::shared_ptr<IyokanStarpuTask> submitRamBatch(
        const std::vector<IyokanTRLWE*>& outputs,
        const std::vector<IyokanTLWE>& inputs, unsigned devices)
    {
        if (outputs.empty() || outputs.size() != inputs.size())
            throw std::invalid_argument(
                "Tangor RAM bootstrap batch has mismatched inputs and outputs");
        start(devices);
        auto state = std::make_shared<IyokanStarpuTask::State>();
        state->remaining.store(outputs.size(), std::memory_order_relaxed);
        const auto now = ProfileClock::now();
        bool wakeAll = false;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            for (size_t i = 0; i < outputs.size(); ++i) {
                RamBootstrapJob job{outputs[i], inputs[i], state,
                                    now, {}, 0, -1, {}};
                if (criticalProfileEnabled.load(std::memory_order_relaxed)) {
                    job.criticalOperationId = nextCriticalOperationId.fetch_add(
                        1, std::memory_order_relaxed);
                    job.criticalNodeId = captureCriticalNodeId;
                    job.criticalKind = captureCriticalKind;
                }
                ramJobs_.push_back(std::move(job));
            }
            lastRamArrival_ = now;
            if (iyokanRuntimeProfileEnabled())
                updateMaximum(ramMaximumQueueDepth, ramJobs_.size());
            wakeAll = (idleDevices_ > 1 && ramJobs_.size() > narrowGateLimitBR_);
            updateFastReadyLocked();
        }
        if (wakeAll) ready_.notify_all();
        else ready_.notify_one();
        return std::shared_ptr<IyokanStarpuTask>(
            new IyokanStarpuTask(std::move(state)));
    }

    void shutdown()
    {
        if (!dispatchers_.empty()) {
            {
                std::lock_guard<std::mutex> lock(queueMutex_);
                stopping_ = true;
            }
            ready_.notify_all();
            for (auto& d : dispatchers_) d.join();
            dispatchers_.clear();
            deviceLanes_.clear();
        }
        if (!cbPostWorkers_.empty()) {
            {
                std::lock_guard<std::mutex> lock(cbPostMutex_);
                cbPostStopping_ = true;
            }
            cbPostReady_.notify_all();
            for (auto& w : cbPostWorkers_) w.join();
            cbPostWorkers_.clear();
            {
                std::lock_guard<std::mutex> lock(cbPostMutex_);
                cbPostStopping_ = false;
                cbPostQueue_.clear();
            }
        }
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = false;
            gateJobs_.clear();
            ramJobs_.clear();
            muxWoSEJobs_.clear();
            cbJobs_.clear();
            pendingGateBR_ = 0;
            fastReady_.store(false, std::memory_order_relaxed);
            idleDevices_ = 0;
        }
        devices_ = 0;
    }

private:
    static constexpr size_t l0Elems = P::n + 1;
    static constexpr size_t trlwe1Elems =
        (TFHEpp::lvl1param::k + 1) * TFHEpp::lvl1param::n;
    static constexpr size_t trgsw1Elems =
        (TFHEpp::lvl1param::k + 1) * TFHEpp::lvl1param::l * trlwe1Elems;
    static constexpr unsigned maxMuxWoSE_ = 128;
    static constexpr unsigned maxCB_ = 64;

    enum class SlotKind { None, CB, MuxWoSE, Gate, Ram };

    struct CBPostItem {
        CircuitBootstrapJob job;
        TFHEpp::TRGSW<TFHEpp::lvl1param> trgsw;
        cudaError_t status;
        int device;
        std::uintptr_t stream;
        unsigned batchSize;
    };

    struct UnifiedSlot {
        UnifiedSlot(int cudaDevice, unsigned maxGateOps, unsigned maxRamOps)
            : device(cudaDevice), maxGateOps(maxGateOps), maxRamOps(maxRamOps)
        {
            cudaSetDevice(device);
            const size_t gateInBytes = size_t(3 * maxGateOps) * l0Elems * sizeof(P::T);
            const size_t gateOutBytes = size_t(maxGateOps) * l0Elems * sizeof(P::T);
            const size_t gateOpsBytes = size_t(maxGateOps) * sizeof(cufhe::IndexedGateOp);
            const size_t ramInBytes = size_t(maxRamOps) * l0Elems * sizeof(P::T);
            const size_t ramOutBytes = size_t(maxRamOps) * trlwe1Elems * sizeof(TFHEpp::lvl1param::T);
            const size_t muxInBytes = size_t(maxMuxWoSE_) * l0Elems * sizeof(P::T);
            const size_t muxOutBytes = size_t(maxMuxWoSE_) * trlwe1Elems * sizeof(TFHEpp::lvl1param::T);
            const size_t cbInBytes = size_t(maxCB_) * l0Elems * sizeof(P::T);
            const size_t cbOutBytes = size_t(maxCB_) * trgsw1Elems * sizeof(TFHEpp::lvl1param::T);

            if (cudaEventCreateWithFlags(&completion, cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&gateInHost), gateInBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&gateOutHost), gateOutBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&gateOpsHost), gateOpsBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&gateInDev), gateInBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&gateOutDev), gateOutBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&gateOpsDev), gateOpsBytes) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&ramInHost), ramInBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&ramOutHost), ramOutBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&ramInDev), ramInBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&ramOutDev), ramOutBytes) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&muxSelHost), muxInBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&muxTHost), muxInBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&muxFHost), muxInBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&muxOutHost), muxOutBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&muxSelDev), muxInBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&muxTDev), muxInBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&muxFDev), muxInBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&muxOutDev), muxOutBytes) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&cbInHost), cbInBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&cbOutHost), cbOutBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&cbInDev), cbInBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&cbOutDev), cbOutBytes) != cudaSuccess) {
                cleanup();
                throw std::runtime_error("Tangor could not allocate unified CUDA batch slot");
            }
            gateJobs.reserve(maxGateOps);
            ramJobs.reserve(maxRamOps);
            muxJobs.reserve(maxMuxWoSE_);
            cbJobs.reserve(maxCB_);
        }

        ~UnifiedSlot() { cleanup(); }

        void cleanup()
        {
            cudaSetDevice(device);
            if (completion != nullptr) cudaEventDestroy(completion);
            if (gateInDev != nullptr) cudaFree(gateInDev);
            if (gateOutDev != nullptr) cudaFree(gateOutDev);
            if (gateOpsDev != nullptr) cudaFree(gateOpsDev);
            if (gateInHost != nullptr) cudaFreeHost(gateInHost);
            if (gateOutHost != nullptr) cudaFreeHost(gateOutHost);
            if (gateOpsHost != nullptr) cudaFreeHost(gateOpsHost);
            if (ramInDev != nullptr) cudaFree(ramInDev);
            if (ramOutDev != nullptr) cudaFree(ramOutDev);
            if (ramInHost != nullptr) cudaFreeHost(ramInHost);
            if (ramOutHost != nullptr) cudaFreeHost(ramOutHost);
            if (muxSelDev != nullptr) cudaFree(muxSelDev);
            if (muxTDev != nullptr) cudaFree(muxTDev);
            if (muxFDev != nullptr) cudaFree(muxFDev);
            if (muxOutDev != nullptr) cudaFree(muxOutDev);
            if (muxSelHost != nullptr) cudaFreeHost(muxSelHost);
            if (muxTHost != nullptr) cudaFreeHost(muxTHost);
            if (muxFHost != nullptr) cudaFreeHost(muxFHost);
            if (muxOutHost != nullptr) cudaFreeHost(muxOutHost);
            if (cbInDev != nullptr) cudaFree(cbInDev);
            if (cbOutDev != nullptr) cudaFree(cbOutDev);
            if (cbInHost != nullptr) cudaFreeHost(cbInHost);
            if (cbOutHost != nullptr) cudaFreeHost(cbOutHost);
        }

        int device;
        unsigned maxGateOps;
        unsigned maxRamOps;
        SlotKind kind = SlotKind::None;
        cudaEvent_t completion = nullptr;

        P::T* gateInHost = nullptr;
        P::T* gateOutHost = nullptr;
        cufhe::IndexedGateOp* gateOpsHost = nullptr;
        P::T* gateInDev = nullptr;
        P::T* gateOutDev = nullptr;
        cufhe::IndexedGateOp* gateOpsDev = nullptr;
        std::vector<GateBootstrapJob> gateJobs;
        uint32_t numBinary = 0;
        uint32_t numMux = 0;

        P::T* ramInHost = nullptr;
        TFHEpp::lvl1param::T* ramOutHost = nullptr;
        P::T* ramInDev = nullptr;
        TFHEpp::lvl1param::T* ramOutDev = nullptr;
        std::vector<RamBootstrapJob> ramJobs;

        P::T* muxSelHost = nullptr;
        P::T* muxTHost = nullptr;
        P::T* muxFHost = nullptr;
        TFHEpp::lvl1param::T* muxOutHost = nullptr;
        P::T* muxSelDev = nullptr;
        P::T* muxTDev = nullptr;
        P::T* muxFDev = nullptr;
        TFHEpp::lvl1param::T* muxOutDev = nullptr;
        std::vector<MuxWoSEJob> muxJobs;

        P::T* cbInHost = nullptr;
        TFHEpp::lvl1param::T* cbOutHost = nullptr;
        P::T* cbInDev = nullptr;
        TFHEpp::lvl1param::T* cbOutDev = nullptr;
        std::vector<CircuitBootstrapJob> cbJobs;
    };

    struct DeviceLane {
        DeviceLane(int cudaDevice, unsigned maxGateOps, unsigned maxRamOps)
            : device(cudaDevice)
        {
            cudaSetDevice(device);
            int leastPriority = 0, greatestPriority = 0;
            cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
            if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatestPriority) != cudaSuccess) {
                if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                    throw std::runtime_error("Tangor could not create unified CUDA stream");
            }
            slots[0] = std::make_unique<UnifiedSlot>(device, maxGateOps, maxRamOps);
            slots[1] = std::make_unique<UnifiedSlot>(device, maxGateOps, maxRamOps);
        }

        ~DeviceLane()
        {
            slots[0].reset();
            slots[1].reset();
            cudaSetDevice(device);
            if (stream != nullptr) cudaStreamDestroy(stream);
        }

        int device;
        cudaStream_t stream = nullptr;
        std::array<std::unique_ptr<UnifiedSlot>, 2> slots;
    };

    void ensureCBPostWorkers()
    {
        std::lock_guard<std::mutex> lock(cbPostInitMutex_);
        if (!cbPostWorkers_.empty()) return;
        const unsigned n = std::max(2u, std::min(8u, std::thread::hardware_concurrency()));
        cbPostWorkers_.reserve(n);
        for (unsigned i = 0; i < n; ++i)
            cbPostWorkers_.emplace_back([this] { runCBPostWorker(); });
    }

    void runCBPostWorker()
    {
        using targetP = TFHEpp::lvl1param;
        for (;;) {
            CBPostItem item;
            {
                std::unique_lock<std::mutex> lock(cbPostMutex_);
                cbPostReady_.wait(lock, [&] {
                    return cbPostStopping_ || !cbPostQueue_.empty();
                });
                if (cbPostStopping_ && cbPostQueue_.empty()) break;
                item = std::move(cbPostQueue_.front());
                cbPostQueue_.pop_front();
            }
            if (item.status == cudaSuccess) {
                TFHEpp::ApplyFFT2trgsw<targetP>(*item.job.outputNormal, item.trgsw);
                if (item.job.outputInverted != nullptr) {
                    for (auto& row : item.trgsw)
                        for (auto& poly : row)
                            for (auto& coeff : poly) coeff = -coeff;
                    TFHEpp::trgswhoneadd<targetP>(item.trgsw);
                    TFHEpp::ApplyFFT2trgsw<targetP>(*item.job.outputInverted, item.trgsw);
                }
            } else {
                item.job.state->error.store(static_cast<int>(item.status),
                                            std::memory_order_release);
            }
            const auto finishedAt = ProfileClock::now();
            if (iyokanRuntimeProfileEnabled())
                recordIyokanRuntimeProfile(
                    IyokanProfileKind::CircuitBootstrap,
                    profileElapsed(item.job.launchedAt, finishedAt));
            appendCriticalOperation(
                item.job.criticalOperationId, item.job.criticalNodeId,
                "cuda_cb",
                item.job.criticalKind.empty() ? "circuit_bootstrap" : item.job.criticalKind,
                item.job.queuedAt, item.job.launchedAt, finishedAt,
                item.device, item.stream, item.batchSize, item.job.submittedAt);
            item.job.state->finished.store(true, std::memory_order_release);
        }
    }

    void start(unsigned devices)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!dispatchers_.empty()) {
            if (devices_ != devices)
                throw std::runtime_error(
                    "Tangor's CUDA worker configuration changed at runtime");
            return;
        }
        std::vector<unsigned> gateBudgets(devices);
        std::vector<unsigned> ramBudgets(devices);
        unsigned totalGateBudget = 0;
        unsigned totalSm = 0;
        unsigned minSm = 108;
        for (unsigned d = 0; d < devices; ++d) {
            cudaDeviceProp properties{};
            if (cudaGetDeviceProperties(&properties, static_cast<int>(d)) != cudaSuccess)
                throw std::runtime_error("Tangor could not inspect a CUDA device");
            const unsigned sm = static_cast<unsigned>(properties.multiProcessorCount);
            gateBudgets[d] = 2u * sm;
            ramBudgets[d] = sm;
            totalGateBudget += gateBudgets[d];
            totalSm += sm;
            if (sm < minSm) minSm = sm;
        }
        // One full GPU wave (2 * SM blocks on A100 = 216 BRs) maximizes SM
        // occupancy while minimizing critical-path batch turnaround latency
        // when gateJobs_ is priority-ordered by RANKU.
        maxGateBatchBR_ = parsePositiveEnvOrDefault("TANGOR_CUDA_BATCH_MAX_BR",
                                                    2u * minSm);
        preQueueMinBR_ = std::min<unsigned>(maxGateBatchBR_, 2u * minSm);
        gateCoalesceGapUs_ = parseNonNegativeEnvOrDefault("TANGOR_CUDA_BATCH_COALESCE_US", 0);
        gateCoalesceMaxUs_ = parseNonNegativeEnvOrDefault(
            "TANGOR_CUDA_BATCH_COALESCE_MAX_US",
            std::max(gateCoalesceGapUs_ * 4, 160u));
        maxRamBatch_ = parsePositiveEnvOrDefault("TANGOR_RAM_CUDA_BATCH_SIZE",
                                                 2u * minSm);
        ramActiveChunk_ = std::min<unsigned>(maxRamBatch_, 2u * minSm);
        narrowGateLimitBR_ = parsePositiveEnvOrDefault("TANGOR_CUDA_NARROW_BR", 4);
        narrowMuxWoSELimit_ = 2;
        narrowCBLimit_ = 4;

        devices_ = devices;
        idleDevices_ = devices;
        {
            std::lock_guard<std::mutex> profileLock(criticalProfileMutex);
            criticalGateBlockBudgets = gateBudgets;
            criticalRamBlockBudgets = ramBudgets;
        }
        deviceLanes_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            deviceLanes_.emplace_back(std::make_unique<DeviceLane>(
                static_cast<int>(d), maxGateBatchBR_, maxRamBatch_));
        gateProfileSlots.store(totalGateBudget, std::memory_order_relaxed);
        ramProfileSlots.store(totalSm, std::memory_order_relaxed);
        dispatchers_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            dispatchers_.emplace_back([this, d] {
                cudaSetDevice(static_cast<int>(d));
                run(static_cast<int>(d));
            });
    }

    bool hasAnyWorkLocked() const
    {
        return !cbJobs_.empty() || !muxWoSEJobs_.empty() ||
               !gateJobs_.empty() || !ramJobs_.empty();
    }

    void updateFastReadyLocked()
    {
        const bool ready = !cbJobs_.empty() || !muxWoSEJobs_.empty() ||
                           pendingGateBR_ >= preQueueMinBR_ ||
                           (gateJobs_.empty() && ramJobs_.size() >= ramActiveChunk_);
        fastReady_.store(ready, std::memory_order_relaxed);
    }

    // Pull highest-priority batch into `slot`. Returns true if work was pulled.
    // Must be called with queueMutex_ held.
    bool pullHighestPriorityLocked(UnifiedSlot& slot, unsigned idle, bool immediateOnly)
    {
        if (!cbJobs_.empty()) {
            const size_t total = cbJobs_.size();
            size_t take = total;
            if (idle > 1 && total > narrowCBLimit_)
                take = (total + idle - 1) / idle;
            if (take > maxCB_) take = maxCB_;
            for (size_t i = 0; i < take; ++i) {
                slot.cbJobs.push_back(std::move(cbJobs_.front()));
                cbJobs_.pop_front();
            }
            slot.kind = SlotKind::CB;
            updateFastReadyLocked();
            return true;
        }
        if (!muxWoSEJobs_.empty()) {
            const size_t total = muxWoSEJobs_.size();
            size_t take = total;
            if (idle > 1 && total > narrowMuxWoSELimit_)
                take = (total + idle - 1) / idle;
            if (take > maxMuxWoSE_) take = maxMuxWoSE_;
            for (size_t i = 0; i < take; ++i) {
                slot.muxJobs.push_back(std::move(muxWoSEJobs_.front()));
                muxWoSEJobs_.pop_front();
            }
            slot.kind = SlotKind::MuxWoSE;
            updateFastReadyLocked();
            return true;
        }
        if (!gateJobs_.empty()) {
            if (immediateOnly && pendingGateBR_ < preQueueMinBR_)
                return false;
            const size_t totalBR = pendingGateBR_;
            size_t budgetBR = maxGateBatchBR_;
            // Keep narrow waves (<= 1 8-CTA cooperative wave) on a single GPU to
            // avoid splitting small bursts across GPUs and straggler variance.
            if (idle > 1 && totalBR > narrowGateLimitBR_) {
                const size_t fairShare = (totalBR + idle - 1) / idle;
                budgetBR = std::min<size_t>(budgetBR, fairShare);
            }
            size_t usedBR = 0;
            uint32_t takenBin = 0;
            uint32_t takenMux = 0;
            while (!gateJobs_.empty()) {
                const bool isMux = (gateJobs_.front().gate == IyokanBinaryGate::MUX);
                const size_t cost = isMux ? 2 : 1;
                if (usedBR + cost > budgetBR && (takenBin + takenMux) > 0)
                    break;
                std::pop_heap(gateJobs_.begin(), gateJobs_.end(),
                              GateBootstrapJobLess{});
                slot.gateJobs.push_back(std::move(gateJobs_.back()));
                gateJobs_.pop_back();
                pendingGateBR_ -= cost;
                usedBR += cost;
                if (isMux) ++takenMux;
                else ++takenBin;
            }
            if (takenBin > 0 && takenMux > 0) {
                std::stable_partition(
                    slot.gateJobs.begin(), slot.gateJobs.end(),
                    [](const GateBootstrapJob& j) {
                        return j.gate != IyokanBinaryGate::MUX;
                    });
            }
            slot.numBinary = takenBin;
            slot.numMux = takenMux;
            slot.kind = SlotKind::Gate;
            updateFastReadyLocked();
            return true;
        }
        if (!ramJobs_.empty()) {
            const auto now = ProfileClock::now();
            const bool gatesRecentlyActive =
                (lastGateArrival_ != ProfileClock::time_point{}) &&
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - lastGateArrival_).count() < 2;
            const size_t cap = gatesRecentlyActive ? ramActiveChunk_ : maxRamBatch_;
            if (immediateOnly && ramJobs_.size() < ramActiveChunk_)
                return false;
            const size_t total = ramJobs_.size();
            size_t take = total;
            if (idle > 1 && total > narrowGateLimitBR_)
                take = (total + idle - 1) / idle;
            if (take > cap) take = cap;
            for (size_t i = 0; i < take; ++i) {
                slot.ramJobs.push_back(std::move(ramJobs_.front()));
                ramJobs_.pop_front();
            }
            slot.kind = SlotKind::Ram;
            updateFastReadyLocked();
            return true;
        }
        return false;
    }

    void finish(DeviceLane& lane, UnifiedSlot& slot, cudaError_t status)
    {
        const auto finishedAt = ProfileClock::now();
        switch (slot.kind) {
        case SlotKind::Gate: {
            const unsigned batchSize = static_cast<unsigned>(slot.gateJobs.size());
            for (size_t i = 0; i < slot.gateJobs.size(); ++i) {
                auto& job = slot.gateJobs[i];
                if (iyokanRuntimeProfileEnabled()) {
                    const std::uint64_t serviceNs = profileElapsed(job.launchedAt, finishedAt);
                    recordIyokanRuntimeProfile(IyokanProfileKind::CudaGateService, serviceNs);
                    gateProfileKindServiceNanoseconds[static_cast<size_t>(job.gate)]
                        .fetch_add(serviceNs, std::memory_order_relaxed);
                }
                appendCriticalOperation(
                    job.criticalOperationId, job.criticalNodeId, "cuda_gate",
                    gateProfileName(job.gate), job.queuedAt, job.launchedAt,
                    finishedAt, lane.device,
                    reinterpret_cast<std::uintptr_t>(lane.stream),
                    batchSize, job.submittedAt);
                if (status == cudaSuccess) {
                    std::copy_n(slot.gateOutHost + i * l0Elems, l0Elems,
                                job.output->begin());
                } else {
                    job.state->error.store(static_cast<int>(status),
                                           std::memory_order_release);
                }
                job.state->finished.store(true, std::memory_order_release);
            }
            slot.gateJobs.clear();
            slot.numBinary = 0;
            slot.numMux = 0;
            break;
        }
        case SlotKind::Ram: {
            const unsigned batchSize = static_cast<unsigned>(slot.ramJobs.size());
            for (size_t i = 0; i < slot.ramJobs.size(); ++i) {
                auto& job = slot.ramJobs[i];
                if (iyokanRuntimeProfileEnabled())
                    recordIyokanRuntimeProfile(
                        IyokanProfileKind::CudaRamService,
                        profileElapsed(job.launchedAt, finishedAt));
                appendCriticalOperation(
                    job.criticalOperationId, job.criticalNodeId, "cuda_ram",
                    job.criticalKind.empty() ? "ram_bootstrap" : job.criticalKind,
                    job.queuedAt, job.launchedAt, finishedAt, lane.device,
                    reinterpret_cast<std::uintptr_t>(lane.stream), batchSize);
                if (status == cudaSuccess) {
                    const auto* src = slot.ramOutHost + i * trlwe1Elems;
                    std::copy_n(src, TFHEpp::lvl1param::n, (*job.output)[0].begin());
                    std::copy_n(src + TFHEpp::lvl1param::n, TFHEpp::lvl1param::n,
                                (*job.output)[1].begin());
                } else {
                    job.state->error.store(static_cast<int>(status),
                                           std::memory_order_release);
                }
                if (job.state->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
                    job.state->finished.store(true, std::memory_order_release);
            }
            slot.ramJobs.clear();
            break;
        }
        case SlotKind::MuxWoSE: {
            const unsigned batchSize = static_cast<unsigned>(slot.muxJobs.size());
            for (size_t i = 0; i < slot.muxJobs.size(); ++i) {
                auto& job = slot.muxJobs[i];
                if (iyokanRuntimeProfileEnabled())
                    recordIyokanRuntimeProfile(
                        IyokanProfileKind::MuxWoSE,
                        profileElapsed(job.launchedAt, finishedAt));
                appendCriticalOperation(
                    job.criticalOperationId, job.criticalNodeId, "cuda_muxwose",
                    job.criticalKind.empty() ? "mux_wose" : job.criticalKind,
                    job.queuedAt, job.launchedAt, finishedAt, lane.device,
                    reinterpret_cast<std::uintptr_t>(lane.stream),
                    batchSize, job.submittedAt);
                if (status == cudaSuccess) {
                    const auto* src = slot.muxOutHost + i * trlwe1Elems;
                    std::copy_n(src, TFHEpp::lvl1param::n, (*job.output)[0].begin());
                    std::copy_n(src + TFHEpp::lvl1param::n, TFHEpp::lvl1param::n,
                                (*job.output)[1].begin());
                } else {
                    job.state->error.store(static_cast<int>(status),
                                           std::memory_order_release);
                }
                job.state->finished.store(true, std::memory_order_release);
            }
            slot.muxJobs.clear();
            break;
        }
        case SlotKind::CB: {
            const unsigned batchSize = static_cast<unsigned>(slot.cbJobs.size());
            const auto streamId = reinterpret_cast<std::uintptr_t>(lane.stream);
            {
                std::lock_guard<std::mutex> lock(cbPostMutex_);
                for (size_t i = 0; i < slot.cbJobs.size(); ++i) {
                    CBPostItem item;
                    item.job = std::move(slot.cbJobs[i]);
                    item.status = status;
                    item.device = lane.device;
                    item.stream = streamId;
                    item.batchSize = batchSize;
                    if (status == cudaSuccess) {
                        const auto* src = slot.cbOutHost + i * trgsw1Elems;
                        constexpr size_t rows = (TFHEpp::lvl1param::k + 1) * TFHEpp::lvl1param::l;
                        for (size_t r = 0; r < rows; ++r) {
                            const auto* rowSrc = src + r * trlwe1Elems;
                            std::copy_n(rowSrc, TFHEpp::lvl1param::n,
                                        item.trgsw[r][0].begin());
                            std::copy_n(rowSrc + TFHEpp::lvl1param::n,
                                        TFHEpp::lvl1param::n,
                                        item.trgsw[r][1].begin());
                        }
                    }
                    cbPostQueue_.push_back(std::move(item));
                }
            }
            cbPostReady_.notify_all();
            slot.cbJobs.clear();
            break;
        }
        case SlotKind::None:
            break;
        }
        slot.kind = SlotKind::None;
    }

    bool launch(DeviceLane& lane, UnifiedSlot& slot)
    {
        const auto launchedAt = ProfileClock::now();
        switch (slot.kind) {
        case SlotKind::Gate: {
            const uint32_t totalOps = slot.numBinary + slot.numMux;
            uint32_t inCount = 0;
            for (uint32_t i = 0; i < totalOps; ++i) {
                auto& job = slot.gateJobs[i];
                job.launchedAt = launchedAt;
                if (iyokanRuntimeProfileEnabled())
                    recordIyokanRuntimeProfile(
                        IyokanProfileKind::CudaGateQueue,
                        profileElapsed(job.queuedAt, launchedAt));
                const uint32_t idx0 = inCount++;
                std::copy(job.first->begin(), job.first->end(),
                          slot.gateInHost + size_t(idx0) * l0Elems);
                const uint32_t idx1 = inCount++;
                std::copy(job.second->begin(), job.second->end(),
                          slot.gateInHost + size_t(idx1) * l0Elems);
                uint32_t idx2 = 0;
                if (job.third != nullptr) {
                    idx2 = inCount++;
                    std::copy(job.third->begin(), job.third->end(),
                              slot.gateInHost + size_t(idx2) * l0Elems);
                }
                slot.gateOpsHost[i] = {
                    i, idx0, idx1, idx2,
                    static_cast<uint8_t>(toCufheGateKind(job.gate)), {0, 0, 0}};
            }
            CriticalCuptiCorrelation correlation(
                slot.gateJobs.empty() ? 0 : slot.gateJobs.front().criticalOperationId);
            cudaMemcpyAsync(slot.gateInDev, slot.gateInHost,
                            size_t(inCount) * l0Elems * sizeof(P::T),
                            cudaMemcpyHostToDevice, lane.stream);
            cudaMemcpyAsync(slot.gateOpsDev, slot.gateOpsHost,
                            size_t(totalOps) * sizeof(cufhe::IndexedGateOp),
                            cudaMemcpyHostToDevice, lane.stream);
            cufhe::MixedGateBootstrapBatch<TFHEpp::lvl01param,
                                           TFHEpp::lvl1param::μ,
                                           TFHEpp::lvl10param>(
                slot.gateOutDev, l0Elems, slot.gateInDev, l0Elems,
                slot.gateOpsDev, slot.numBinary, slot.numMux,
                lane.stream, lane.device);
            cudaMemcpyAsync(slot.gateOutHost, slot.gateOutDev,
                            size_t(totalOps) * l0Elems * sizeof(P::T),
                            cudaMemcpyDeviceToHost, lane.stream);
            break;
        }
        case SlotKind::Ram: {
            const size_t count = slot.ramJobs.size();
            for (size_t i = 0; i < count; ++i) {
                auto& job = slot.ramJobs[i];
                job.launchedAt = launchedAt;
                if (iyokanRuntimeProfileEnabled())
                    recordIyokanRuntimeProfile(
                        IyokanProfileKind::CudaRamQueue,
                        profileElapsed(job.queuedAt, launchedAt));
                std::copy(job.input.begin(), job.input.end(),
                          slot.ramInHost + i * l0Elems);
            }
            CriticalCuptiCorrelation correlation(
                slot.ramJobs.empty() ? 0 : slot.ramJobs.front().criticalOperationId);
            cudaMemcpyAsync(slot.ramInDev, slot.ramInHost,
                            count * l0Elems * sizeof(P::T),
                            cudaMemcpyHostToDevice, lane.stream);
            cufhe::BootstrapTLWE2TRLWEBatch(
                slot.ramOutDev, trlwe1Elems, slot.ramInDev, l0Elems,
                TFHEpp::lvl1param::μ, static_cast<uint32_t>(count),
                lane.stream, lane.device);
            cudaMemcpyAsync(slot.ramOutHost, slot.ramOutDev,
                            count * trlwe1Elems * sizeof(TFHEpp::lvl1param::T),
                            cudaMemcpyDeviceToHost, lane.stream);
            break;
        }
        case SlotKind::MuxWoSE: {
            const size_t count = slot.muxJobs.size();
            for (size_t i = 0; i < count; ++i) {
                auto& job = slot.muxJobs[i];
                job.launchedAt = launchedAt;
                std::copy(job.select->begin(), job.select->end(),
                          slot.muxSelHost + i * l0Elems);
                std::copy(job.whenTrue->begin(), job.whenTrue->end(),
                          slot.muxTHost + i * l0Elems);
                std::copy(job.whenFalse->begin(), job.whenFalse->end(),
                          slot.muxFHost + i * l0Elems);
            }
            CriticalCuptiCorrelation correlation(
                slot.muxJobs.empty() ? 0 : slot.muxJobs.front().criticalOperationId);
            const size_t inBytes = count * l0Elems * sizeof(P::T);
            cudaMemcpyAsync(slot.muxSelDev, slot.muxSelHost, inBytes, cudaMemcpyHostToDevice, lane.stream);
            cudaMemcpyAsync(slot.muxTDev, slot.muxTHost, inBytes, cudaMemcpyHostToDevice, lane.stream);
            cudaMemcpyAsync(slot.muxFDev, slot.muxFHost, inBytes, cudaMemcpyHostToDevice, lane.stream);
            cufhe::MuxWoSEBootstrapBatch(
                slot.muxOutDev, trlwe1Elems, slot.muxSelDev, l0Elems,
                slot.muxTDev, l0Elems, slot.muxFDev, l0Elems,
                static_cast<uint32_t>(count), lane.stream, lane.device);
            cudaMemcpyAsync(slot.muxOutHost, slot.muxOutDev,
                            count * trlwe1Elems * sizeof(TFHEpp::lvl1param::T),
                            cudaMemcpyDeviceToHost, lane.stream);
            break;
        }
        case SlotKind::CB: {
            const size_t count = slot.cbJobs.size();
            for (size_t i = 0; i < count; ++i) {
                auto& job = slot.cbJobs[i];
                job.launchedAt = launchedAt;
                auto* dst = slot.cbInHost + i * l0Elems;
                if (job.invertInput) {
                    for (size_t j = 0; j < l0Elems; ++j)
                        dst[j] = static_cast<P::T>(-job.input[j]);
                } else {
                    std::copy(job.input.begin(), job.input.end(), dst);
                }
            }
            CriticalCuptiCorrelation correlation(
                slot.cbJobs.empty() ? 0 : slot.cbJobs.front().criticalOperationId);
            cudaMemcpyAsync(slot.cbInDev, slot.cbInHost,
                            count * l0Elems * sizeof(P::T),
                            cudaMemcpyHostToDevice, lane.stream);
            cufhe::CircuitBootstrappingSubsetBatch(
                slot.cbOutDev, trgsw1Elems, slot.cbInDev, l0Elems,
                static_cast<uint32_t>(count), lane.stream, lane.device);
            cudaMemcpyAsync(slot.cbOutHost, slot.cbOutDev,
                            count * trgsw1Elems * sizeof(TFHEpp::lvl1param::T),
                            cudaMemcpyDeviceToHost, lane.stream);
            break;
        }
        case SlotKind::None:
            return false;
        }
        const cudaError_t status = cudaEventRecord(slot.completion, lane.stream);
        if (status != cudaSuccess) {
            finish(lane, slot, status);
            return false;
        }
        return true;
    }

    void run(int device)
    {
        DeviceLane& lane = *deviceLanes_[static_cast<unsigned>(device)];
        int activeIdx = -1;

        for (;;) {
            if (activeIdx >= 0) {
                UnifiedSlot& doneSlot = *lane.slots[static_cast<size_t>(activeIdx)];
                cudaError_t doneStatus = cudaSuccess;
                for (unsigned spins = 0;; ++spins) {
                    doneStatus = cudaEventQuery(doneSlot.completion);
                    if (doneStatus != cudaErrorNotReady) break;
                    if (spins < 64)
                        std::this_thread::yield();
                    else
                        std::this_thread::sleep_for(std::chrono::microseconds(5));
                }

                // Overlap CPU unpack of doneSlot with GPU execution of the next batch
                // whenever high-priority work or a full wave is already queued.
                int nextIdx = -1;
                if (fastReady_.load(std::memory_order_relaxed)) {
                    const int altIdx = 1 - activeIdx;
                    UnifiedSlot& altSlot = *lane.slots[static_cast<size_t>(altIdx)];
                    bool gotWork = false;
                    bool moreWork = false;
                    {
                        std::lock_guard<std::mutex> lock(queueMutex_);
                        gotWork = pullHighestPriorityLocked(altSlot, idleDevices_ + 1u, true);
                        moreWork = hasAnyWorkLocked();
                    }
                    if (gotWork) {
                        if (moreWork) ready_.notify_one();
                        if (launch(lane, altSlot)) nextIdx = altIdx;
                    }
                }

                finish(lane, doneSlot, doneStatus);
                activeIdx = nextIdx;
                if (activeIdx >= 0) continue;

                {
                    std::lock_guard<std::mutex> lock(queueMutex_);
                    ++idleDevices_;
                }
            }

            UnifiedSlot& slot = *lane.slots[0];
            {
                std::unique_lock<std::mutex> lock(queueMutex_);
                ready_.wait(lock, [&] { return stopping_ || hasAnyWorkLocked(); });
                if (stopping_ && !hasAnyWorkLocked()) break;

                // Adaptive short coalescing per priority class.
                const unsigned idle = std::max(1u, idleDevices_);
                if (!cbJobs_.empty()) {
                    const auto waitStart = ProfileClock::now();
                    while (!stopping_ && cbJobs_.size() < size_t(narrowCBLimit_) * idle) {
                        const auto now = ProfileClock::now();
                        const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - lastCBArrival_).count();
                        const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - waitStart).count();
                        if (sinceLast >= 20 || totalWait >= 60) break;
                        ready_.wait_for(lock, std::chrono::microseconds(std::max<long>(1, 20 - sinceLast)));
                    }
                } else if (!muxWoSEJobs_.empty()) {
                    const auto waitStart = ProfileClock::now();
                    while (!stopping_ && cbJobs_.empty() &&
                           muxWoSEJobs_.size() < size_t(narrowMuxWoSELimit_) * idle) {
                        const auto now = ProfileClock::now();
                        const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - lastMuxWoSEArrival_).count();
                        const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - waitStart).count();
                        if (sinceLast >= 20 || totalWait >= 60) break;
                        ready_.wait_for(lock, std::chrono::microseconds(std::max<long>(1, 20 - sinceLast)));
                    }
                } else if (!gateJobs_.empty()) {
                    if (gateCoalesceGapUs_ > 0 &&
                        pendingGateBR_ < size_t(maxGateBatchBR_) * idle) {
                        const auto waitStart = ProfileClock::now();
                        while (!stopping_ && cbJobs_.empty() && muxWoSEJobs_.empty() &&
                               pendingGateBR_ < size_t(maxGateBatchBR_) * idle) {
                            const auto now = ProfileClock::now();
                            const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                                now - lastGateArrival_).count();
                            const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                                now - waitStart).count();
                            if (sinceLast >= gateCoalesceGapUs_ || totalWait >= gateCoalesceMaxUs_)
                                break;
                            const auto rem = std::min<long>(
                                gateCoalesceGapUs_ - sinceLast, gateCoalesceMaxUs_ - totalWait);
                            ready_.wait_for(lock, std::chrono::microseconds(std::max<long>(1, rem)));
                        }
                    }
                } else if (!ramJobs_.empty()) {
                    const auto waitStart = ProfileClock::now();
                    while (!stopping_ && cbJobs_.empty() && muxWoSEJobs_.empty() &&
                           gateJobs_.empty() && ramJobs_.size() < size_t(ramActiveChunk_) * idle) {
                        const auto now = ProfileClock::now();
                        const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - lastRamArrival_).count();
                        const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - waitStart).count();
                        if (sinceLast >= 25 || totalWait >= 100) break;
                        ready_.wait_for(lock, std::chrono::microseconds(std::max<long>(1, 25 - sinceLast)));
                    }
                }

                if (!pullHighestPriorityLocked(slot, std::max(1u, idleDevices_), false))
                    continue;
                --idleDevices_;
                const bool moreWork = hasAnyWorkLocked();
                lock.unlock();
                if (moreWork) ready_.notify_one();
            }

            if (launch(lane, slot)) {
                activeIdx = 0;
            } else {
                std::lock_guard<std::mutex> lock(queueMutex_);
                ++idleDevices_;
            }
        }
    }

    std::mutex mutex_;
    std::mutex queueMutex_;
    std::condition_variable ready_;
    std::vector<GateBootstrapJob> gateJobs_;
    std::uint64_t nextGateSeq_ = 0;
    std::deque<RamBootstrapJob> ramJobs_;
    std::deque<MuxWoSEJob> muxWoSEJobs_;
    std::deque<CircuitBootstrapJob> cbJobs_;
    size_t pendingGateBR_ = 0;
    std::atomic_bool fastReady_{false};
    ProfileClock::time_point lastGateArrival_{};
    ProfileClock::time_point lastRamArrival_{};
    ProfileClock::time_point lastMuxWoSEArrival_{};
    ProfileClock::time_point lastCBArrival_{};
    std::vector<std::unique_ptr<DeviceLane>> deviceLanes_;
    std::vector<std::thread> dispatchers_;

    std::mutex cbPostInitMutex_;
    std::mutex cbPostMutex_;
    std::condition_variable cbPostReady_;
    std::deque<CBPostItem> cbPostQueue_;
    std::vector<std::thread> cbPostWorkers_;
    bool cbPostStopping_ = false;

    bool stopping_ = false;
    unsigned devices_ = 0;
    unsigned idleDevices_ = 0;
    unsigned maxGateBatchBR_ = 432;
    unsigned preQueueMinBR_ = 216;
    unsigned gateCoalesceGapUs_ = 40;
    unsigned gateCoalesceMaxUs_ = 160;
    unsigned maxRamBatch_ = 512;
    unsigned ramActiveChunk_ = 256;
    unsigned narrowGateLimitBR_ = 13;
    unsigned narrowMuxWoSELimit_ = 6;
    unsigned narrowCBLimit_ = 12;
};

UnifiedCudaPool unifiedCudaPool;
#endif

void flushCapturedCMUXBatch();

starpu_data_handle_t persistentHandleFor(IyokanTLWE& value)
{
    auto* data = value.data();
    std::lock_guard<std::mutex> lock(persistentHandlesMutex);
    const auto it = persistentHandles.find(data);
    if (it != persistentHandles.end())
        return it->second;

    starpu_data_handle_t handle{};
    starpu_vector_data_register(&handle, STARPU_MAIN_RAM,
                                reinterpret_cast<uintptr_t>(data),
                                value.size(), sizeof(P::T));
    persistentHandles.emplace(data, handle);
    hasPersistentHandles.store(true, std::memory_order_release);
    return handle;
}

starpu_data_handle_t persistentVariableHandleFor(void* value, size_t size)
{
    std::lock_guard<std::mutex> lock(persistentHandlesMutex);
    const auto it = persistentVariableHandles.find(value);
    if (it != persistentVariableHandles.end())
        return it->second;

    starpu_data_handle_t handle{};
    starpu_variable_data_register(&handle, STARPU_MAIN_RAM,
                                  reinterpret_cast<uintptr_t>(value), size);
    persistentVariableHandles.emplace(value, handle);
    hasPersistentVariableHandles.store(true, std::memory_order_release);
    return handle;
}

void taskCompleted(void* arg)
{
    auto* stateRef =
        static_cast<std::shared_ptr<IyokanStarpuTask::State>*>(arg);
    (*stateRef)->finished.store(true, std::memory_order_release);
    delete stateRef;
}

void captureTask(std::shared_ptr<IyokanStarpuTask> task)
{
    if (!captureActive)
        return;
    // A frontend task may expand into multiple StarPU primitives (for
    // example, a ROM/RAM CMUX tree). The last submitted task depends on all
    // values that feed its output, so it is the completion token propagated
    // back to Iyokan's ready queue.
    capturedTask = std::move(task);
}

void ensureStarpuRuntime()
{
    std::call_once(starpuInitOnce, [] {
#ifdef TANGOR_STARPU_PROFILE_DEFAULT
        setenv("STARPU_PROFILING", "1", 0);
        setenv("STARPU_WORKER_STATS", "1", 0);
        setenv("STARPU_BUS_STATS", "1", 0);
        setenv("STARPU_PROFILING_TASK", "1", 0);
        setenv("STARPU_FXT_TRACE", "1", 0);
#endif
        if (configuredCudaDevices > 0)
            // Gate and RAM work use event-driven cuFHEpp stream pools. Keep
            // only one StarPU CUDA worker per device for CUDA runtime setup:
            // unlike a pool slot, every StarPU CUDA worker is an OS thread.
            setenv("STARPU_NWORKER_PER_CUDA",
                   cudaGatePoolEnabled ? "1" : "64", 0);

        starpu_conf config{};
        starpu_conf_init(&config);
        if (configuredCpuWorkers > 0) {
            unsigned starpuCpuWorkers = configuredCpuWorkers;
#ifdef USE_CUFHEPP
            if (configuredCudaDevices > 0 && cudaGatePoolEnabled &&
                std::getenv("STARPU_NCPU") == nullptr) {
                // StarPU CPU workers busy-poll by default. In CUDA gate-pool
                // mode, gate bootstraps and CKKS RAM run outside StarPU CPU
                // workers; occupying all host cores with StarPU busy-spin
                // workers starves the CUDA dispatchers and frontend loop.
                const unsigned cap = parsePositiveEnvOrDefault(
                    "TANGOR_GPU_STARPU_CPU_WORKERS", 8u);
                starpuCpuWorkers = std::min(starpuCpuWorkers, cap);
            }
#endif
            config.ncpus = static_cast<int>(starpuCpuWorkers);
        }
        config.ncuda = static_cast<int>(configuredCudaDevices);
        if (std::getenv("STARPU_SCHED") == nullptr)
            config.sched_policy_name = cudaGatePoolEnabled ? "eager" : "dmdas";

        starpuInitStatus = starpu_init(&config);
        if (starpuInitStatus == 0) {
            starpuRunning = true;
            std::atexit(shutdownIyokanStarpu);
        }
    });
    if (starpuInitStatus != 0)
        throw std::runtime_error("Tangor could not initialize StarPU");
}

void ensureStarpu(const TFHEpp::EvalKey& evalKey)
{
    ensureStarpuRuntime();
    std::lock_guard<std::mutex> lock(backendMutex);
    if (currentEvalKey == nullptr)
        currentEvalKey = &evalKey;
    else if (currentEvalKey != &evalKey)
        throw std::runtime_error(
            "Tangor's KVSP StarPU backend cannot evaluate two keys in one process");
    if (configuredCudaDevices != 0 && cudaWorkerIds.empty()) {
        const int count = starpu_worker_get_count_by_type(STARPU_CUDA_WORKER);
        if (count <= 0)
            throw std::runtime_error("Tangor started without CUDA StarPU workers");
        cudaWorkerIds.resize(static_cast<size_t>(count));
        const unsigned found = starpu_worker_get_ids_by_type(
            STARPU_CUDA_WORKER, cudaWorkerIds.data(), cudaWorkerIds.size());
        cudaWorkerIds.resize(found);
        if (cudaWorkerIds.empty())
            throw std::runtime_error("Tangor could not enumerate CUDA workers");
    }
#ifdef USE_CUFHEPP
    initializeIyokanCufhepp(evalKey);
#endif
}

int nextIyokanCudaWorker()
{
    if (cudaWorkerIds.empty()) return -1;
    const unsigned index = nextCudaWorker.fetch_add(1, std::memory_order_relaxed);
    return cudaWorkerIds[index % cudaWorkerIds.size()];
}

template <int caSign, int cbSign,
          std::make_signed_t<typename P::T> offset>
void binaryCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    IyokanTLWE output, left, right;
    const auto* leftData = reinterpret_cast<const P::T*>(
        STARPU_VECTOR_GET_PTR(buffers[1]));
    const auto* rightData = reinterpret_cast<const P::T*>(
        STARPU_VECTOR_GET_PTR(buffers[2]));
    for (size_t i = 0; i < output.size(); ++i) {
        left[i] = leftData[i];
        right[i] = rightData[i];
    }
    TFHEpp::HomGate<TFHEpp::lvl01param, TFHEpp::lvl1param::μ,
                    TFHEpp::lvl10param, caSign, cbSign, offset>(
        output, left, right, *currentEvalKey);
    auto* outputData = reinterpret_cast<P::T*>(STARPU_VECTOR_GET_PTR(buffers[0]));
    for (size_t i = 0; i < output.size(); ++i)
        outputData[i] = output[i];
}

void notCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    auto* output = reinterpret_cast<P::T*>(STARPU_VECTOR_GET_PTR(buffers[0]));
    const auto* input = reinterpret_cast<const P::T*>(
        STARPU_VECTOR_GET_PTR(buffers[1]));
    for (size_t i = 0; i < IyokanTLWE{}.size(); ++i)
        output[i] = -input[i];
}

void muxCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    IyokanTLWE output, select, whenTrue, whenFalse;
    const std::array<void*, 3> inputs{buffers[1], buffers[2], buffers[3]};
    const auto copyInput = [](IyokanTLWE& destination, void* source) {
        const auto* values = reinterpret_cast<const P::T*>(
            STARPU_VECTOR_GET_PTR(source));
        for (size_t i = 0; i < destination.size(); ++i)
            destination[i] = values[i];
    };
    copyInput(select, inputs[0]);
    copyInput(whenTrue, inputs[1]);
    copyInput(whenFalse, inputs[2]);
    TFHEpp::HomMUX<P>(output, select, whenTrue, whenFalse, *currentEvalKey);
    auto* values = reinterpret_cast<P::T*>(STARPU_VECTOR_GET_PTR(buffers[0]));
    for (size_t i = 0; i < output.size(); ++i)
        values[i] = output[i];
}

void cmuxFFTCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    auto& output = *reinterpret_cast<IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto& select = *reinterpret_cast<const IyokanTRGSWFFT*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    const auto& whenTrue = *reinterpret_cast<const IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    const auto& whenFalse = *reinterpret_cast<const IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[3]));
    TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, whenTrue, whenFalse);
}

void cmuxFFTInPlaceTrueCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    auto& output = *reinterpret_cast<IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto& select = *reinterpret_cast<const IyokanTRGSWFFT*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    const auto& whenFalse = *reinterpret_cast<const IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    const IyokanTRLWE whenTrue = output;
    TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, whenTrue, whenFalse);
}

void cmuxFFTInPlaceFalseCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    auto& output = *reinterpret_cast<IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto& select = *reinterpret_cast<const IyokanTRGSWFFT*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    const auto& whenTrue = *reinterpret_cast<const IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    const IyokanTRLWE whenFalse = output;
    TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, whenTrue, whenFalse);
}

void cmuxFFTBatchCodelet(void* buffers[], void* clArg)
{
    CriticalStarpuCpuSpan criticalSpan;
    const auto& args = *static_cast<const CMUXBatchArguments*>(clArg);
    for (unsigned i = 0; i < args.count; ++i) {
        const auto& op = args.operations[i];
        auto& output = *reinterpret_cast<IyokanTRLWE*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.output]));
        const auto& select = *reinterpret_cast<const IyokanTRGSWFFT*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.select]));
        // Preserve aliased branches just like the single-operation CPU
        // codelets.  Batches contain only independent operations, but an
        // individual RAM update may still use its accumulator in place.
        const auto& whenTrue = *reinterpret_cast<const IyokanTRLWE*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.whenTrue]));
        const auto& whenFalse = *reinterpret_cast<const IyokanTRLWE*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.whenFalse]));
        if (&output == &whenTrue || &output == &whenFalse) {
            const IyokanTRLWE trueCopy = whenTrue;
            const IyokanTRLWE falseCopy = whenFalse;
            TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, trueCopy,
                                               falseCopy);
        } else {
            TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, whenTrue,
                                               whenFalse);
        }
    }
}

void muxWoSECodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    const bool profiling = iyokanRuntimeProfileEnabled();
    const auto startedAt = profiling ? ProfileClock::now()
                                     : ProfileClock::time_point{};
    auto& output = *reinterpret_cast<IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto& select = *reinterpret_cast<const IyokanTLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    const auto& whenTrue = *reinterpret_cast<const IyokanTLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    const auto& whenFalse = *reinterpret_cast<const IyokanTLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[3]));
    TFHEpp::HomMUXwoSE<TFHEpp::lvl01param>(output, select, whenTrue,
                                             whenFalse, *currentEvalKey);
    if (profiling)
        recordIyokanRuntimeProfile(IyokanProfileKind::MuxWoSE,
                                   profileElapsed(startedAt,
                                                  ProfileClock::now()));
}

void ramGateBootstrapCodelet(void* buffers[], void*)
{
    CriticalStarpuCpuSpan criticalSpan;
    auto& output = *reinterpret_cast<IyokanTRLWE*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto& input = *reinterpret_cast<const IyokanTLWE*>(
        STARPU_VECTOR_GET_PTR(buffers[1]));
    TFHEpp::BlindRotate<TFHEpp::lvl01param>(
        output, input,
        currentEvalKey->getbkfft<TFHEpp::lvl01param>(),
        TFHEpp::μpolygen<TFHEpp::lvl1param, TFHEpp::lvl1param::μ>());
}

template <class Function>
starpu_codelet makeCodelet(Function function, const char* name,
                           std::initializer_list<enum starpu_data_access_mode> modes)
{
    starpu_codelet codelet{};
    codelet.where = STARPU_CPU;
    codelet.cpu_funcs[0] = function;
    codelet.cpu_funcs_name[0] = name;
    codelet.nbuffers = modes.size();
    size_t index = 0;
    for (const auto mode : modes)
        codelet.modes[index++] = mode;
    auto* model = new starpu_perfmodel{};
    model->type = STARPU_HISTORY_BASED;
    model->symbol = name;
    codelet.model = model;
    return codelet;
}

#ifdef USE_CUFHEPP
void addCudaImplementation(starpu_codelet& codelet,
                           starpu_cuda_func_t cudaFunction)
{
    codelet.where = STARPU_CPU | STARPU_CUDA;
    codelet.cuda_funcs[0] = cudaFunction;
    codelet.cuda_flags[0] = STARPU_CUDA_ASYNC;
}

#endif

#define TANGOR_BINARY_CODELET(name, caSign, cbSign, offset)                     \
    starpu_codelet name = makeCodelet(                                         \
        binaryCodelet<caSign, cbSign, offset>, #name,                           \
        {STARPU_W, STARPU_R, STARPU_R})

TANGOR_BINARY_CODELET(andCodelet, 1, 1, -P::μ);
TANGOR_BINARY_CODELET(nandCodelet, -1, -1, P::μ);
TANGOR_BINARY_CODELET(andNotCodelet, 1, -1, -P::μ);
TANGOR_BINARY_CODELET(orCodelet, 1, 1, P::μ);
TANGOR_BINARY_CODELET(norCodelet, -1, -1, -P::μ);
TANGOR_BINARY_CODELET(orNotCodelet, 1, -1, P::μ);
TANGOR_BINARY_CODELET(xorCodelet, 2, 2, 2 * P::μ);
TANGOR_BINARY_CODELET(xnorCodelet, -2, -2, -2 * P::μ);

#ifdef USE_CUFHEPP
struct IyokanCudaCodeletInitializer {
    IyokanCudaCodeletInitializer()
    {
        addCudaImplementation(andCodelet, iyokanCufheppHomAND);
        addCudaImplementation(nandCodelet, iyokanCufheppHomNAND);
        addCudaImplementation(andNotCodelet, iyokanCufheppHomANDNOT);
        addCudaImplementation(orCodelet, iyokanCufheppHomOR);
        addCudaImplementation(norCodelet, iyokanCufheppHomNOR);
        addCudaImplementation(orNotCodelet, iyokanCufheppHomORNOT);
        addCudaImplementation(xorCodelet, iyokanCufheppHomXOR);
        addCudaImplementation(xnorCodelet, iyokanCufheppHomXNOR);
    }
};

IyokanCudaCodeletInitializer iyokanCudaCodeletInitializer;
#endif

starpu_codelet notStarpuCodelet =
    makeCodelet(notCodelet, "IyokanNOT", {STARPU_W, STARPU_R});
starpu_codelet muxStarpuCodelet = makeCodelet(
    muxCodelet, "IyokanMUX", {STARPU_W, STARPU_R, STARPU_R, STARPU_R});
#ifdef USE_CUFHEPP
struct IyokanMuxCudaCodeletInitializer {
    IyokanMuxCudaCodeletInitializer()
    {
        addCudaImplementation(muxStarpuCodelet, iyokanCufheppHomMUX);
    }
};

IyokanMuxCudaCodeletInitializer iyokanMuxCudaCodeletInitializer;
#endif
starpu_codelet cmuxFFTStarpuCodelet = makeCodelet(
    cmuxFFTCodelet, "IyokanCMUXFFT", {STARPU_W, STARPU_R, STARPU_R, STARPU_R});
starpu_codelet cmuxFFTInPlaceTrueStarpuCodelet = makeCodelet(
    cmuxFFTInPlaceTrueCodelet, "IyokanCMUXFFTInPlaceTrue",
    {STARPU_RW, STARPU_R, STARPU_R});
starpu_codelet cmuxFFTInPlaceFalseStarpuCodelet = makeCodelet(
    cmuxFFTInPlaceFalseCodelet, "IyokanCMUXFFTInPlaceFalse",
    {STARPU_RW, STARPU_R, STARPU_R});
starpu_codelet cmuxFFTBatchStarpuCodelet = [] {
    starpu_codelet codelet{};
    codelet.where = STARPU_CPU;
    codelet.cpu_funcs[0] = cmuxFFTBatchCodelet;
    codelet.cpu_funcs_name[0] = "IyokanCMUXFFTBatch";
    codelet.nbuffers = STARPU_VARIABLE_NBUFFERS;
    auto* model = new starpu_perfmodel{};
    model->type = STARPU_HISTORY_BASED;
    model->symbol = "IyokanCMUXFFTBatch";
    codelet.model = model;
    return codelet;
}();
starpu_codelet muxWoSEStarpuCodelet = makeCodelet(
    muxWoSECodelet, "IyokanMUXwoSE", {STARPU_W, STARPU_R, STARPU_R, STARPU_R});
starpu_codelet ramGateBootstrapStarpuCodelet = makeCodelet(
    ramGateBootstrapCodelet, "IyokanRAMGateBootstrap", {STARPU_W, STARPU_R});

#ifdef USE_CUFHEPP
struct IyokanRamCudaCodeletInitializer {
    IyokanRamCudaCodeletInitializer()
    {
        const char* const enableCudaCmux =
            std::getenv("TANGOR_EXPERIMENTAL_CUDA_CMUX");
        if (enableCudaCmux == nullptr || enableCudaCmux[0] != '1' ||
            enableCudaCmux[1] != '\0')
            return;

        addCudaImplementation(cmuxFFTStarpuCodelet, iyokanCufheppCMUXFFT);
        addCudaImplementation(cmuxFFTInPlaceTrueStarpuCodelet,
                              iyokanCufheppCMUXFFTInPlaceTrue);
        addCudaImplementation(cmuxFFTInPlaceFalseStarpuCodelet,
                              iyokanCufheppCMUXFFTInPlaceFalse);
        // Keep batching independently switchable while validating the StarPU
        // data interface.  The CUDA kernel is correct in cuFHEpp's direct
        // regression, but a batch combines many variable handles and is the
        // first place to look if an integration result diverges.
        const char* const enableCudaCmuxBatch =
            std::getenv("TANGOR_EXPERIMENTAL_CUDA_CMUX_BATCH");
        if (enableCudaCmuxBatch != nullptr && enableCudaCmuxBatch[0] == '1' &&
            enableCudaCmuxBatch[1] == '\0') {
            addCudaImplementation(cmuxFFTBatchStarpuCodelet,
                                  iyokanCufheppCMUXFFTBatch);
            cudaCMUXBatchingEnabled = true;
        }
    }
};

IyokanRamCudaCodeletInitializer iyokanRamCudaCodeletInitializer;
#endif

starpu_codelet& codeletFor(IyokanBinaryGate gate)
{
    switch (gate) {
    case IyokanBinaryGate::AND: return andCodelet;
    case IyokanBinaryGate::NAND: return nandCodelet;
    case IyokanBinaryGate::ANDNOT: return andNotCodelet;
    case IyokanBinaryGate::OR: return orCodelet;
    case IyokanBinaryGate::NOR: return norCodelet;
    case IyokanBinaryGate::ORNOT: return orNotCodelet;
    case IyokanBinaryGate::XOR: return xorCodelet;
    case IyokanBinaryGate::XNOR: return xnorCodelet;
    case IyokanBinaryGate::MUX:
        throw std::logic_error("MUX has a dedicated StarPU codelet");
    }
    throw std::logic_error("unknown Iyokan binary gate");
}

template <size_t Count>
std::shared_ptr<IyokanStarpuTask> submitAsync(
    starpu_codelet& codelet, std::array<IyokanTLWE*, Count> values)
{
    std::array<starpu_data_handle_t, Count> handles{};
    for (size_t i = 0; i < Count; ++i)
        handles[i] = persistentHandleFor(*values[i]);

    auto state = std::make_shared<IyokanStarpuTask::State>();
    initializeCriticalState(state);
    state->output = handles[0];
    auto* callbackState =
        new std::shared_ptr<IyokanStarpuTask::State>(state);
    int status = 0;
    const int cudaWorker =
        codelet.where == STARPU_CUDA ? nextIyokanCudaWorker() : -1;
    if constexpr (Count == 2) {
        if (cudaWorker >= 0)
            status = starpu_task_insert(
                &codelet, STARPU_W, handles[0], STARPU_R, handles[1],
                STARPU_EXECUTE_ON_WORKER, cudaWorker,
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
        else
            status = starpu_task_insert(
                &codelet, STARPU_W, handles[0], STARPU_R, handles[1],
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
    }
    else if constexpr (Count == 3) {
        if (cudaWorker >= 0)
            status = starpu_task_insert(
                &codelet, STARPU_W, handles[0], STARPU_R, handles[1], STARPU_R,
                handles[2], STARPU_EXECUTE_ON_WORKER, cudaWorker,
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
        else
            status = starpu_task_insert(
                &codelet, STARPU_W, handles[0], STARPU_R, handles[1], STARPU_R,
                handles[2], STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted,
                callbackState, 0);
    }
    else {
        if (cudaWorker >= 0)
            status = starpu_task_insert(
                &codelet, STARPU_W, handles[0], STARPU_R, handles[1], STARPU_R,
                handles[2], STARPU_R, handles[3], STARPU_EXECUTE_ON_WORKER,
                cudaWorker, STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted,
                callbackState, 0);
        else
            status = starpu_task_insert(
                &codelet, STARPU_W, handles[0], STARPU_R, handles[1], STARPU_R,
                handles[2], STARPU_R, handles[3], STARPU_CALLBACK_WITH_ARG_NFREE,
                taskCompleted, callbackState, 0);
    }
    if (status != 0) {
        delete callbackState;
        throw std::runtime_error("Tangor could not submit an asynchronous StarPU gate");
    }
    return std::shared_ptr<IyokanStarpuTask>(
        new IyokanStarpuTask(std::move(state)));
}

#ifdef USE_CUFHEPP
template <size_t Count>
std::shared_ptr<IyokanStarpuTask> submitCudaGatePoolAsync(
    IyokanBinaryGate gate, std::array<IyokanTLWE*, Count> values)
{
    static_assert(Count == 3 || Count == 4);
    return unifiedCudaPool.submitGate(
        gate, values[0], values[1], values[2],
        Count == 4 ? values[3] : nullptr, configuredCudaDevices);
}
#endif

template <size_t Count>
std::shared_ptr<IyokanStarpuTask> submitVariableAsync(
    starpu_codelet& codelet, const std::array<void*, Count>& values,
    const std::array<size_t, Count>& sizes,
    const std::array<enum starpu_data_access_mode, Count>& modes)
{
    std::array<starpu_data_handle_t, Count> handles{};
    for (size_t i = 0; i < handles.size(); ++i) {
        handles[i] = persistentVariableHandleFor(values[i], sizes[i]);
    }

    auto state = std::make_shared<IyokanStarpuTask::State>();
    initializeCriticalState(state);
    state->output = handles[0];
    auto* callbackState =
        new std::shared_ptr<IyokanStarpuTask::State>(state);
    int status = 0;
    const int cudaWorker =
        codelet.where == STARPU_CUDA ? nextIyokanCudaWorker() : -1;
    if constexpr (Count == 2) {
        if (cudaWorker >= 0)
            status = starpu_task_insert(
                &codelet, modes[0], handles[0], modes[1], handles[1],
                STARPU_EXECUTE_ON_WORKER, cudaWorker,
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
        else
            status = starpu_task_insert(
                &codelet, modes[0], handles[0], modes[1], handles[1],
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
    }
    else if constexpr (Count == 3) {
        if (cudaWorker >= 0)
            status = starpu_task_insert(
                &codelet, modes[0], handles[0], modes[1], handles[1], modes[2],
                handles[2], STARPU_EXECUTE_ON_WORKER, cudaWorker,
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
        else
            status = starpu_task_insert(
                &codelet, modes[0], handles[0], modes[1], handles[1], modes[2],
                handles[2], STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted,
                callbackState, 0);
    }
    else {
        if (cudaWorker >= 0)
            status = starpu_task_insert(
                &codelet, modes[0], handles[0], modes[1], handles[1], modes[2],
                handles[2], modes[3], handles[3],
                STARPU_EXECUTE_ON_WORKER, cudaWorker,
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
        else
            status = starpu_task_insert(
                &codelet, modes[0], handles[0], modes[1], handles[1], modes[2],
                handles[2], modes[3], handles[3],
                STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
    }
    if (status != 0) {
        delete callbackState;
        throw std::runtime_error("Tangor could not submit a StarPU RAM task");
    }
    return std::shared_ptr<IyokanStarpuTask>(
        new IyokanStarpuTask(std::move(state)));
}

std::shared_ptr<IyokanStarpuTask> submitCMUXBatchAsync(
    const std::vector<PendingCMUX>& operations)
{
    std::unordered_map<void*, unsigned> indices;
    std::vector<starpu_data_descr> descriptors;
    const auto indexFor = [&](void* value, size_t size,
                              enum starpu_data_access_mode mode) {
        const auto [it, inserted] = indices.emplace(value, indices.size());
        if (inserted) {
            descriptors.push_back({persistentVariableHandleFor(value, size), mode});
        }
        else if ((mode & STARPU_W) != 0 || (mode & STARPU_RW) != 0) {
            descriptors[it->second].mode = STARPU_RW;
        }
        return it->second;
    };

    const size_t argumentSize = sizeof(CMUXBatchArguments) +
        (operations.size() - 1) * sizeof(CMUXBatchArguments::Operation);
    auto* args = static_cast<CMUXBatchArguments*>(std::malloc(argumentSize));
    args->count = static_cast<unsigned>(operations.size());
    for (unsigned i = 0; i < args->count; ++i) {
        const auto& op = operations[i];
        const bool aliasesOutput = op.output == op.whenTrue ||
                                   op.output == op.whenFalse;
        args->operations[i] = {
            indexFor(op.output, sizeof(IyokanTRLWE),
                     aliasesOutput ? STARPU_RW : STARPU_W),
            indexFor(const_cast<IyokanTRGSWFFT*>(op.select),
                     sizeof(IyokanTRGSWFFT), STARPU_R),
            indexFor(const_cast<IyokanTRLWE*>(op.whenTrue), sizeof(IyokanTRLWE),
                     STARPU_R),
            indexFor(const_cast<IyokanTRLWE*>(op.whenFalse), sizeof(IyokanTRLWE),
                     STARPU_R)};
    }

    auto state = std::make_shared<IyokanStarpuTask::State>();
    initializeCriticalState(state);
    state->output = descriptors[args->operations[args->count - 1].output].handle;
    auto* callbackState = new std::shared_ptr<IyokanStarpuTask::State>(state);
    const int status = starpu_task_insert(
        &cmuxFFTBatchStarpuCodelet, STARPU_DATA_MODE_ARRAY, descriptors.data(),
        static_cast<int>(descriptors.size()), STARPU_CL_ARGS_NFREE, args,
        argumentSize, STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted,
        callbackState, 0);
    if (status != 0) {
        std::free(args);
        delete callbackState;
        throw std::runtime_error("Tangor could not submit a batched StarPU CMUX task");
    }
    return std::shared_ptr<IyokanStarpuTask>(
        new IyokanStarpuTask(std::move(state)));
}

bool hasCMUXDependency(const PendingCMUX& left, const PendingCMUX& right)
{
    const std::array<const void*, 4> leftInputs{
        left.output, left.select, left.whenTrue, left.whenFalse};
    const std::array<const void*, 4> rightInputs{
        right.output, right.select, right.whenTrue, right.whenFalse};
    const auto contains = [](const auto& values, const void* value) {
        return std::find(values.begin(), values.end(), value) != values.end();
    };
    return contains(leftInputs, right.output) ||
           contains(rightInputs, left.output);
}

void flushCapturedCMUXBatch()
{
    if (pendingCMUX.empty()) return;
    captureTask(submitCMUXBatchAsync(pendingCMUX));
    pendingCMUX.clear();
}

std::shared_ptr<IyokanStarpuTask> submitMuxWoSEAsync(
    IyokanTRLWE& output, const IyokanTLWE& select,
    const IyokanTLWE& whenTrue, const IyokanTLWE& whenFalse)
{
#if defined(USE_CUFHEPP) && defined(USE_GPU_FFT) && defined(USE_BLOCK_BINARY)
    if (configuredCudaDevices != 0 && cudaGatePoolEnabled) {
        return unifiedCudaPool.submitMuxWoSE(
            output, select, whenTrue, whenFalse, configuredCudaDevices);
    }
#endif

    const starpu_data_handle_t outputHandle =
        persistentVariableHandleFor(&output, sizeof(output));
    const std::array<starpu_data_handle_t, 3> inputHandles{
        persistentHandleFor(const_cast<IyokanTLWE&>(select)),
        persistentHandleFor(const_cast<IyokanTLWE&>(whenTrue)),
        persistentHandleFor(const_cast<IyokanTLWE&>(whenFalse))};

    auto state = std::make_shared<IyokanStarpuTask::State>();
    initializeCriticalState(state);
    state->output = outputHandle;
    auto* callbackState =
        new std::shared_ptr<IyokanStarpuTask::State>(state);

    const int status = starpu_task_insert(
        &muxWoSEStarpuCodelet, STARPU_W, outputHandle, STARPU_R,
        inputHandles[0], STARPU_R, inputHandles[1], STARPU_R, inputHandles[2],
        STARPU_CALLBACK_WITH_ARG_NFREE, taskCompleted, callbackState, 0);
    if (status != 0) {
        delete callbackState;
        throw std::runtime_error("Tangor could not submit a StarPU RAM MUX task");
    }
    return std::shared_ptr<IyokanStarpuTask>(
        new IyokanStarpuTask(std::move(state)));
}

std::shared_ptr<IyokanStarpuTask> submitRamGateBootstrapAsync(
    IyokanTRLWE& output, const IyokanTLWE& input)
{
#ifdef USE_CUFHEPP
    if (configuredCudaDevices != 0)
        return unifiedCudaPool.submitRam(output, input, configuredCudaDevices);
#endif
    return submitVariableAsync<2>(
        ramGateBootstrapStarpuCodelet,
        {&output, const_cast<IyokanTLWE*>(&input)},
        {sizeof(IyokanTRLWE), sizeof(IyokanTLWE)}, {STARPU_W, STARPU_R});
}

void waitForTask(const std::shared_ptr<IyokanStarpuTask>& task)
{
    while (!task->isFinished())
        std::this_thread::yield();
    task->synchronizeOutput();
}

void markVariableHostWrite(void* value)
{
    if (!hasPersistentVariableHandles.load(std::memory_order_acquire))
        return;
    starpu_data_handle_t handle{};
    {
        std::lock_guard<std::mutex> lock(persistentHandlesMutex);
        const auto it = persistentVariableHandles.find(value);
        if (it == persistentVariableHandles.end())
            return;
        handle = it->second;
    }
    if (starpu_data_acquire(handle, STARPU_W) != 0)
        throw std::runtime_error("Tangor could not mark a CPU variable write");
    starpu_data_release(handle);
}

}  // namespace

void configureIyokanStarpu(unsigned cpuWorkers, unsigned cudaDevices,
                           unsigned frontendWorkers)
{
    std::lock_guard<std::mutex> lock(backendMutex);
    if (starpuRunning || starpuInitStatus != -1)
        throw std::runtime_error(
            "Tangor's StarPU worker configuration is already active");
    configuredCpuWorkers = cpuWorkers;
    configuredCudaDevices = cudaDevices;
#ifdef USE_CUFHEPP
    const unsigned minGpuFrontend =
        cudaDevices == 0 ? 0u
                         : parsePositiveEnvOrDefault("TANGOR_FRONTEND_WORKERS",
                                                     frontendWorkers);
    configuredFrontendWorkers =
        std::max({cpuWorkers, frontendWorkers, minGpuFrontend});
#else
    configuredFrontendWorkers = std::max(cpuWorkers, frontendWorkers);
#endif
#ifdef USE_CUFHEPP
    // A CUDA-capable StarPU codelet otherwise has both CPU and CUDA
    // implementations available.  Before its history model is calibrated,
    // dmdas frequently selects the much slower CPU bootstrap implementation.
    // GPU mode is an explicit request, so make the placement deterministic for
    // the level-0 gate operations whose CUDA implementations are verified.
    const unsigned where = cudaDevices == 0 ? STARPU_CPU : STARPU_CUDA;
    for (starpu_codelet* codelet : {&andCodelet, &nandCodelet, &andNotCodelet,
                                    &orCodelet, &norCodelet, &orNotCodelet,
                                    &xorCodelet, &xnorCodelet,
                                    &muxStarpuCodelet})
        codelet->where = where;
    // CUDA gate work is the default in GPU mode.  Set this variable to 0
    // only for regression comparison with the legacy StarPU CUDA-codelet
    // path; an explicit 1 is accepted for compatibility with early tests.
    const char* const useCudaGatePool = std::getenv("TANGOR_CUDA_GATE_POOL");
    cudaGatePoolEnabled = cudaDevices != 0 &&
                          !(useCudaGatePool != nullptr &&
                            useCudaGatePool[0] == '0' &&
                            useCudaGatePool[1] == '\0');
    // CUDA CMUX remains opt-in until the complete RAM/ROM integration is
    // validated. When requested, make its placement deterministic as well;
    // a mixed CPU/CUDA batch would obscure coherency failures.
    const char* const forceCudaCmux =
        std::getenv("TANGOR_EXPERIMENTAL_CUDA_CMUX");
    if (cudaDevices != 0 && forceCudaCmux != nullptr &&
        forceCudaCmux[0] == '1' && forceCudaCmux[1] == '\0') {
        for (starpu_codelet* codelet : {&cmuxFFTStarpuCodelet,
                                        &cmuxFFTInPlaceTrueStarpuCodelet,
                                        &cmuxFFTInPlaceFalseStarpuCodelet})
            codelet->where = STARPU_CUDA;
        if (cudaCMUXBatchingEnabled)
            cmuxFFTBatchStarpuCodelet.where = STARPU_CUDA;
    }
#endif
    // The codelet is scheduled by StarPU's CPU workers, but when CUDA devices
    // are configured it launches Iyokan's CUDA RAM bootstrap on a private
    // cuFHEpp stream. This avoids StarPU variable-buffer CUDA coherency for
    // a terminal RAM word while keeping the cryptographic operation on CUDA.
    ramGateBootstrapStarpuCodelet.where = STARPU_CPU;
}

unsigned iyokanStarpuFrontendWorkerCount()
{
    std::lock_guard<std::mutex> lock(backendMutex);
    return configuredFrontendWorkers == 0 ? configuredCpuWorkers
                                          : configuredFrontendWorkers;
}

unsigned iyokanStarpuCPUWorkerCount()
{
    std::lock_guard<std::mutex> lock(backendMutex);
    return configuredCpuWorkers;
}

unsigned iyokanStarpuCudaDeviceCount()
{
    std::lock_guard<std::mutex> lock(backendMutex);
    return configuredCudaDevices;
}

bool iyokanStarpuUsesCuda()
{
    std::lock_guard<std::mutex> lock(backendMutex);
    return configuredCudaDevices != 0;
}

bool iyokanRuntimeProfileEnabled()
{
    static const bool enabled = [] {
        const char* const value = std::getenv("TANGOR_RUNTIME_PROFILE");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

void recordIyokanRuntimeProfile(IyokanProfileKind kind,
                                std::uint64_t elapsedNanoseconds,
                                std::uint64_t operations)
{
    if (!iyokanRuntimeProfileEnabled()) return;
    auto& metric = profileMetrics.at(profileIndex(kind));
    metric.samples.fetch_add(1, std::memory_order_relaxed);
    metric.operations.fetch_add(operations, std::memory_order_relaxed);
    metric.totalNanoseconds.fetch_add(elapsedNanoseconds,
                                      std::memory_order_relaxed);
    updateMaximum(metric.maximumNanoseconds, elapsedNanoseconds);
}

void prepareIyokanStarpu(const TFHEpp::EvalKey& evalKey)
{
    ensureStarpu(evalKey);
}

void setIyokanCriticalProfileEnabled(bool enabled)
{
    criticalProfileEnabled.store(enabled, std::memory_order_release);
#ifdef TANGOR_HAS_CUPTI
    if (enabled && configuredCudaDevices != 0) {
        initializeCriticalCupti();
        if (cuptiFailed.load(std::memory_order_relaxed))
            throw std::runtime_error(
                "Tangor could not initialize CUPTI critical profiling");
    }
#elif defined(USE_CUFHEPP)
    if (enabled && configuredCudaDevices != 0)
        throw std::runtime_error(
            "Tangor CUDA critical profiling was built without CUPTI support");
#endif
}

bool iyokanCriticalProfileEnabled()
{
    return criticalProfileEnabled.load(std::memory_order_acquire);
}

void beginIyokanCriticalProfileCycle(std::uint64_t steadyClockStartNs)
{
    if (!iyokanCriticalProfileEnabled()) return;
#ifdef TANGOR_HAS_CUPTI
    // Reset evaluation is intentionally not dumped. Drain its activity before
    // replacing the cycle correlation maps so it cannot contaminate cycle 0.
    if (cuptiCapturing.load(std::memory_order_acquire)) {
        if (cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) !=
            CUPTI_SUCCESS)
            cuptiFailed.store(true, std::memory_order_relaxed);
        cuptiCapturing.store(false, std::memory_order_release);
    }
#endif
    {
        std::lock_guard<std::mutex> lock(criticalProfileMutex);
        criticalOperations.clear();
        if (criticalOperations.capacity() < 65536)
            criticalOperations.reserve(65536);
        criticalCycleStart = steadyClockStartNs == 0
            ? ProfileClock::now()
            : ProfileClock::time_point(
                  std::chrono::nanoseconds(steadyClockStartNs));
#ifdef TANGOR_HAS_CUPTI
        cuptiCorrelations.clear();
        rawCudaActivities.clear();
        if (rawCudaActivities.capacity() < 524288)
            rawCudaActivities.reserve(524288);
        if (cuptiCorrelations.bucket_count() < 524288)
            cuptiCorrelations.reserve(524288);
        cuptiDroppedRecords.store(0, std::memory_order_relaxed);
        cuptiFailed.store(false, std::memory_order_relaxed);
        cuptiClockUncertainty = 0;
        if (configuredCudaDevices != 0)
            sampleCuptiClock(cuptiCycleStartTimestamp,
                             hostCycleStartTimestamp);
#endif
    }
#ifdef TANGOR_HAS_CUPTI
    if (configuredCudaDevices != 0)
        cuptiCapturing.store(true, std::memory_order_release);
#endif
}

IyokanCriticalProfileSnapshot endIyokanCriticalProfileCycle()
{
    IyokanCriticalProfileSnapshot snapshot;
    if (!iyokanCriticalProfileEnabled()) return snapshot;
#ifdef TANGOR_HAS_CUPTI
    if (configuredCudaDevices != 0) {
        sampleCuptiClock(cuptiCycleEndTimestamp, hostCycleEndTimestamp);
        if (cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) !=
            CUPTI_SUCCESS)
            cuptiFailed.store(true, std::memory_order_relaxed);
        cuptiCapturing.store(false, std::memory_order_release);
    }
#endif
    std::lock_guard<std::mutex> lock(criticalProfileMutex);
    snapshot.operations = criticalOperations;
    snapshot.gateBlockBudgets = criticalGateBlockBudgets;
    snapshot.ramBlockBudgets = criticalRamBlockBudgets;
#ifdef TANGOR_HAS_CUPTI
    snapshot.droppedRecords =
        cuptiDroppedRecords.load(std::memory_order_relaxed);
    snapshot.clockCalibrationUncertaintyNs = cuptiClockUncertainty;
    snapshot.complete = !cuptiFailed.load(std::memory_order_relaxed) &&
                        snapshot.droppedRecords == 0;
    const long double scale =
        cuptiCycleEndTimestamp > cuptiCycleStartTimestamp
            ? static_cast<long double>(hostCycleEndTimestamp -
                                       hostCycleStartTimestamp) /
                  static_cast<long double>(cuptiCycleEndTimestamp -
                                           cuptiCycleStartTimestamp)
            : 1.0L;
    const auto toCycleNanoseconds = [&](std::uint64_t timestamp) {
        const long double host =
            static_cast<long double>(hostCycleStartTimestamp) +
            static_cast<long double>(timestamp - cuptiCycleStartTimestamp) *
                scale;
        const long double cycleStart =
            static_cast<long double>(steadyEpochNanoseconds(criticalCycleStart));
        return host <= cycleStart
            ? std::uint64_t{0}
            : static_cast<std::uint64_t>(host - cycleStart);
    };
    for (const auto& raw : rawCudaActivities) {
        IyokanCriticalProfileSnapshot::CudaActivity activity;
        const auto correlation = cuptiCorrelations.find(raw.correlationId);
        if (correlation == cuptiCorrelations.end()) {
            snapshot.complete = false;
        }
        else {
            activity.operationId = correlation->second;
        }
        activity.kind = raw.kind;
        activity.name = raw.name;
        activity.startNs = toCycleNanoseconds(raw.start);
        activity.endNs = toCycleNanoseconds(raw.end);
        activity.bytes = raw.bytes;
        activity.device = raw.device;
        activity.stream = raw.stream;
        activity.gridX = raw.gridX;
        activity.gridY = raw.gridY;
        activity.gridZ = raw.gridZ;
        activity.blockX = raw.blockX;
        activity.blockY = raw.blockY;
        activity.blockZ = raw.blockZ;
        snapshot.cudaActivities.push_back(std::move(activity));
    }
#endif
    return snapshot;
}

void shutdownIyokanStarpu()
{
    std::lock_guard<std::mutex> backendLock(backendMutex);
    if (!starpuRunning)
        return;

#ifdef USE_CUFHEPP
    unifiedCudaPool.shutdown();
#endif
    starpu_task_wait_for_all();
    printRuntimeProfile();
    {
        std::lock_guard<std::mutex> handlesLock(persistentHandlesMutex);
        for (const auto& [_, handle] : persistentHandles)
            starpu_data_unregister_no_coherency(handle);
        for (const auto& [_, handle] : persistentVariableHandles)
            starpu_data_unregister_no_coherency(handle);
        persistentHandles.clear();
        persistentVariableHandles.clear();
        hasPersistentHandles.store(false, std::memory_order_release);
        hasPersistentVariableHandles.store(false, std::memory_order_release);
    }
#ifdef USE_CUFHEPP
    shutdownCkksRamRuntime();
    cleanupIyokanCufhepp();
#else
    shutdownCkksRamRuntime();
#endif
    currentEvalKey = nullptr;
    starpu_shutdown();
    starpuRunning = false;
}

IyokanStarpuTask::IyokanStarpuTask(std::shared_ptr<State> state)
    : state_(std::move(state))
{
}

bool IyokanStarpuTask::isFinished() const
{
    return state_->finished.load(std::memory_order_acquire);
}

void IyokanStarpuTask::synchronizeOutput() const
{
    int error = state_->error.load(std::memory_order_acquire);
    // Experimental profiling switch. It is deliberately opt-in while the
    // scheduler learns which frontend consumers need an explicit host copy.
    const char* const deferHostSync = std::getenv("TANGOR_DEFER_CUDA_HOST_SYNC");
    if (error == 0 && state_->output != nullptr && deferHostSync != nullptr &&
        deferHostSync[0] == '1' && deferHostSync[1] == '\0')
        return;
    // CUDA RAM refresh jobs own their host output directly and deliberately
    // have no StarPU data handle. Their worker publishes finished only after
    // the D2H copy has completed.
    if (error == 0 && state_->output != nullptr) {
        error = starpu_data_acquire(state_->output, STARPU_R);
        if (error == 0)
            starpu_data_release(state_->output);
        else
            state_->error.store(error, std::memory_order_release);
    }
    if (error != 0)
        throw std::runtime_error("Tangor could not synchronize a StarPU output");
}

void beginIyokanStarpuCapture(int nodeId, const std::string& kind, int priority)
{
    if (captureActive)
        throw std::runtime_error("Tangor nested an Iyokan StarPU capture");
    if (!pendingCMUX.empty())
        throw std::runtime_error("Tangor retained a CMUX batch across captures");
    captureActive = true;
    capturedTask.reset();
    captureCriticalNodeId = nodeId;
    captureCriticalKind = kind;
    captureGatePriority = priority;
    captureProfileActive = iyokanRuntimeProfileEnabled();
    if (captureProfileActive) {
        captureProfileStart = ProfileClock::now();
        captureProfileCmuxOperations = 0;
    }
}

std::shared_ptr<IyokanStarpuTask> endIyokanStarpuCapture()
{
    if (!captureActive)
        throw std::runtime_error("Tangor ended an inactive Iyokan StarPU capture");
    flushCapturedCMUXBatch();
    if (captureProfileActive && captureProfileCmuxOperations != 0)
        recordIyokanRuntimeProfile(
            IyokanProfileKind::CpuCmuxChain,
            profileElapsed(captureProfileStart, ProfileClock::now()),
            captureProfileCmuxOperations);
    captureProfileActive = false;
    captureActive = false;
    captureCriticalNodeId = -1;
    captureCriticalKind.clear();
    captureGatePriority = 0;
    return std::move(capturedTask);
}

void synchronizeIyokanStarpuCapture()
{
    if (!captureActive)
        throw std::runtime_error(
            "Tangor synchronized an inactive Iyokan StarPU capture");
    flushCapturedCMUXBatch();
    if (capturedTask)
        waitForTask(capturedTask);
}

void synchronizeIyokanTLWE(const IyokanTLWE& value)
{
    if (!hasPersistentHandles.load(std::memory_order_acquire))
        return;
    starpu_data_handle_t handle{};
    {
        std::lock_guard<std::mutex> lock(persistentHandlesMutex);
        const auto it = persistentHandles.find(
            const_cast<IyokanTLWE&>(value).data());
        if (it == persistentHandles.end()) return;
        handle = it->second;
    }
    if (starpu_data_acquire(handle, STARPU_R) != 0)
        throw std::runtime_error("Tangor could not synchronize a CPU TLWE read");
    starpu_data_release(handle);
}

void markIyokanTLWEHostWrite(IyokanTLWE& value)
{
    if (!hasPersistentHandles.load(std::memory_order_acquire))
        return;
    starpu_data_handle_t handle{};
    {
        std::lock_guard<std::mutex> lock(persistentHandlesMutex);
        const auto it = persistentHandles.find(value.data());
        if (it == persistentHandles.end())
            return;
        handle = it->second;
    }
    if (starpu_data_acquire(handle, STARPU_W) != 0)
        throw std::runtime_error("Tangor could not mark a CPU TLWE write");
    starpu_data_release(handle);
}

void markIyokanTRLWEHostWrite(IyokanTRLWE& value)
{
    markVariableHostWrite(&value);
}

void markIyokanTRGSWFFTHostWrite(IyokanTRGSWFFT& value)
{
    markVariableHostWrite(&value);
}

void runIyokanStarpuBinaryGate(IyokanBinaryGate gate, IyokanTLWE& output,
                               const IyokanTLWE& left, const IyokanTLWE& right,
                               const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
    ensureStarpu(evalKey);
    const auto task = [&] {
#ifdef USE_CUFHEPP
        if (cudaGatePoolEnabled)
            return submitCudaGatePoolAsync(
                gate, std::array{&output, const_cast<IyokanTLWE*>(&left),
                                 const_cast<IyokanTLWE*>(&right)});
#endif
        return submitAsync(codeletFor(gate),
                           std::array{&output, const_cast<IyokanTLWE*>(&left),
                                      const_cast<IyokanTLWE*>(&right)});
    };
    if (captureActive) {
        captureTask(task());
        return;
    }
    waitForTask(task());
}

void runIyokanStarpuNot(IyokanTLWE& output, const IyokanTLWE& input)
{
    // NOT is a cheap linear negation (~0.1 us). When the direct CUDA gate pool
    // is active and no StarPU TLWE handles are registered, execute inline to
    // avoid a StarPU task round-trip on every inverted wire.
    if (captureActive) flushCapturedCMUXBatch();
#ifdef USE_CUFHEPP
    if (cudaGatePoolEnabled && !hasPersistentHandles.load(std::memory_order_acquire)) {
        for (size_t i = 0; i < output.size(); ++i)
            output[i] = -input[i];
        return;
    }
#endif
    ensureStarpuRuntime();
    if (captureActive) {
        captureTask(submitAsync(notStarpuCodelet,
                                std::array{&output,
                                           const_cast<IyokanTLWE*>(&input)}));
        return;
    }
    waitForTask(submitAsync(
        notStarpuCodelet,
        std::array{&output, const_cast<IyokanTLWE*>(&input)}));
}

void runIyokanStarpuMux(IyokanTLWE& output, const IyokanTLWE& select,
                        const IyokanTLWE& whenTrue,
                        const IyokanTLWE& whenFalse,
                        const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
    ensureStarpu(evalKey);
    const auto task = [&] {
#ifdef USE_CUFHEPP
        if (cudaGatePoolEnabled)
            return submitCudaGatePoolAsync(
                IyokanBinaryGate::MUX,
                std::array{&output, const_cast<IyokanTLWE*>(&select),
                           const_cast<IyokanTLWE*>(&whenTrue),
                           const_cast<IyokanTLWE*>(&whenFalse)});
#endif
        return submitAsync(
            muxStarpuCodelet,
            std::array{&output, const_cast<IyokanTLWE*>(&select),
                       const_cast<IyokanTLWE*>(&whenTrue),
                       const_cast<IyokanTLWE*>(&whenFalse)});
    };
    if (captureActive) {
        captureTask(task());
        return;
    }
    waitForTask(task());
}

void runIyokanStarpuCMUXFFT(IyokanTRLWE& output,
                            const IyokanTRGSWFFT& select,
                            const IyokanTRLWE& whenTrue,
                            const IyokanTRLWE& whenFalse)
{
    // Iyokan evaluates the RAM/ROM external-product tree on CPU while CUDA
    // handles the costly per-cell bootstrap.  Sending each small CMUX through
    // a StarPU CPU task adds scheduling and persistent-handle overhead without
    // adding parallelism: the enclosing Iyokan AsyncThread already runs many
    // independent CMUX chains. Preserve branch aliases exactly as the CPU
    // codelets do, then notify StarPU only that the host value changed.
    if (!cudaCMUXBatchingEnabled) {
        if (&output == &whenTrue || &output == &whenFalse) {
            const IyokanTRLWE trueCopy = whenTrue;
            const IyokanTRLWE falseCopy = whenFalse;
            TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, trueCopy,
                                               falseCopy);
        } else {
            TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, whenTrue,
                                               whenFalse);
        }
        if (captureProfileActive)
            ++captureProfileCmuxOperations;
        markIyokanTRLWEHostWrite(output);
        return;
    }

    ensureStarpuRuntime();
    if (captureActive && cudaCMUXBatchingEnabled) {
        const PendingCMUX current{&output, &select, &whenTrue, &whenFalse};
        const bool dependsOnBatch = std::any_of(
            pendingCMUX.begin(), pendingCMUX.end(),
            [&](const PendingCMUX& pending) {
                return hasCMUXDependency(pending, current);
            });
        constexpr size_t maximumBatchSize = 64;
        if (dependsOnBatch || pendingCMUX.size() == maximumBatchSize)
            flushCapturedCMUXBatch();
        pendingCMUX.push_back(current);
        return;
    }
    std::shared_ptr<IyokanStarpuTask> task;
    if (&output == &whenTrue) {
        task = submitVariableAsync<3>(
            cmuxFFTInPlaceTrueStarpuCodelet,
            {&output, const_cast<IyokanTRGSWFFT*>(&select),
             const_cast<IyokanTRLWE*>(&whenFalse)},
            {sizeof(IyokanTRLWE), sizeof(IyokanTRGSWFFT), sizeof(IyokanTRLWE)},
            {STARPU_RW, STARPU_R, STARPU_R});
    }
    else if (&output == &whenFalse) {
        task = submitVariableAsync<3>(
            cmuxFFTInPlaceFalseStarpuCodelet,
            {&output, const_cast<IyokanTRGSWFFT*>(&select),
             const_cast<IyokanTRLWE*>(&whenTrue)},
            {sizeof(IyokanTRLWE), sizeof(IyokanTRGSWFFT), sizeof(IyokanTRLWE)},
            {STARPU_RW, STARPU_R, STARPU_R});
    }
    else {
        task = submitVariableAsync<4>(
            cmuxFFTStarpuCodelet,
            {&output, const_cast<IyokanTRGSWFFT*>(&select),
             const_cast<IyokanTRLWE*>(&whenTrue),
             const_cast<IyokanTRLWE*>(&whenFalse)},
            {sizeof(IyokanTRLWE), sizeof(IyokanTRGSWFFT), sizeof(IyokanTRLWE),
             sizeof(IyokanTRLWE)},
            {STARPU_W, STARPU_R, STARPU_R, STARPU_R});
    }
    if (captureActive)
        captureTask(task);
    else
        waitForTask(task);
}

void runIyokanStarpuMuxWoSE(IyokanTRLWE& output, const IyokanTLWE& select,
                            const IyokanTLWE& whenTrue,
                            const IyokanTLWE& whenFalse,
                            const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
    ensureStarpu(evalKey);
    auto task = submitMuxWoSEAsync(output, select, whenTrue, whenFalse);
    if (captureActive)
        captureTask(task);
    else
        waitForTask(task);
}

void runIyokanStarpuRamGateBootstrap(IyokanTRLWE& output,
                                     const IyokanTLWE& input,
                                     const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
    ensureStarpu(evalKey);
    const auto task = submitRamGateBootstrapAsync(output, input);
    // The network task's dummy output has no data handle for the refreshed
    // RAM word.  Preserve its actual CUDA completion token in the enclosing
    // capture, so TaskAsync::hasFinished() waits before the next cycle can
    // consume that RAM word.
    if (captureActive)
        captureTask(task);
    else
        waitForTask(task);
}

std::shared_ptr<IyokanStarpuTask> runIyokanStarpuRamGateBootstrapBatch(
    const std::vector<IyokanTRLWE*>& outputs,
    const std::vector<IyokanTLWE>& inputs,
    const TFHEpp::EvalKey& evalKey)
{
#ifdef USE_CUFHEPP
    ensureStarpu(evalKey);
    if (configuredCudaDevices == 0)
        throw std::runtime_error(
            "Tangor RAM bootstrap batching requires a CUDA device");
    auto task = unifiedCudaPool.submitRamBatch(outputs, inputs,
                                               configuredCudaDevices);
    if (captureActive)
        captureTask(task);
    return task;
#else
    (void)outputs;
    (void)inputs;
    (void)evalKey;
    throw std::runtime_error(
        "Tangor RAM bootstrap batching requires cuFHEpp support");
#endif
}

void runIyokanStarpuCircuitBootstrapSubset(IyokanTRGSWFFT& output,
                                           const IyokanTLWE& input,
                                           const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
#ifdef USE_CUFHEPP
    if (configuredCudaDevices != 0) {
        ensureStarpu(evalKey);
        if (cufhe::IsCircuitBootstrappingInitialized()) {
            auto task = unifiedCudaPool.submitCircuitBootstrap(
                &output, nullptr, false, input, evalKey, configuredCudaDevices);
            if (captureActive) {
                captureTask(std::move(task));
                return;
            }
            waitForTask(task);
            return;
        }
    }
#endif
    TFHEpp::CircuitBootstrappingSubset<TFHEpp::lvl02param, TFHEpp::lvl21param>(
        output, input, evalKey);
}

void runIyokanStarpuCircuitBootstrapSubsetInv(IyokanTRGSWFFT& output,
                                              const IyokanTLWE& input,
                                              const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
#ifdef USE_CUFHEPP
    if (configuredCudaDevices != 0) {
        ensureStarpu(evalKey);
        if (cufhe::IsCircuitBootstrappingInitialized()) {
            auto task = unifiedCudaPool.submitCircuitBootstrap(
                &output, nullptr, true, input, evalKey, configuredCudaDevices);
            if (captureActive) {
                captureTask(std::move(task));
                return;
            }
            waitForTask(task);
            return;
        }
    }
#endif
    TFHEpp::CircuitBootstrappingSubsetInv<TFHEpp::lvl02param, TFHEpp::lvl21param>(
        output, input, evalKey);
}

void runIyokanStarpuCircuitBootstrapSubsetWithInv(
    IyokanTRGSWFFT& outputNormal, IyokanTRGSWFFT& outputInverted,
    const IyokanTLWE& input, const TFHEpp::EvalKey& evalKey)
{
    if (captureActive) flushCapturedCMUXBatch();
#ifdef USE_CUFHEPP
    if (configuredCudaDevices != 0) {
        ensureStarpu(evalKey);
        if (cufhe::IsCircuitBootstrappingInitialized()) {
            auto task = unifiedCudaPool.submitCircuitBootstrap(
                &outputNormal, &outputInverted, false, input, evalKey,
                configuredCudaDevices);
            if (captureActive) {
                captureTask(std::move(task));
                return;
            }
            waitForTask(task);
            return;
        }
    }
#endif
    TFHEpp::CircuitBootstrappingSubsetWithInv<TFHEpp::lvl02param,
                                              TFHEpp::lvl21param>(
        outputNormal, outputInverted, input, evalKey);
}

}  // namespace Tangor
