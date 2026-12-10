#include "iyokan-starpu-codelets.hpp"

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

// Batched, load-balanced multi-GPU RAM refresh pool.
// Pulls contiguous batches from a shared queue across all A100 GPUs and
// dispatches BootstrapTLWE2TRLWEBatch (cooperative 8/4-CTA for small bursts,
// 1x for medium bursts, Batch2x for large bursts).
struct RamBootstrapJob {
    IyokanTRLWE* output;
    IyokanTLWE input;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{ProfileClock::now()};
    ProfileClock::time_point launchedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
};

class RamBootstrapCudaPool {
public:
    std::shared_ptr<IyokanStarpuTask> submit(IyokanTRLWE& output,
                                              const IyokanTLWE& input,
                                              unsigned devices)
    {
        return submitBatch({&output}, {input}, devices);
    }

    std::shared_ptr<IyokanStarpuTask> submitBatch(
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
                jobs_.push_back(std::move(job));
            }
            lastArrival_ = now;
            pendingCount_.store(jobs_.size(), std::memory_order_relaxed);
            if (iyokanRuntimeProfileEnabled())
                updateMaximum(ramMaximumQueueDepth, jobs_.size());
        }
        if (outputs.size() >= 2)
            ready_.notify_all();
        else
            ready_.notify_one();
        return std::shared_ptr<IyokanStarpuTask>(
            new IyokanStarpuTask(std::move(state)));
    }

    void shutdown()
    {
        if (dispatchers_.empty()) return;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& dispatcher : dispatchers_) dispatcher.join();
        dispatchers_.clear();
        deviceLanes_.clear();
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = false;
            jobs_.clear();
            pendingCount_.store(0, std::memory_order_relaxed);
            idleDevices_ = 0;
            idleDevicesAtomic_.store(0, std::memory_order_relaxed);
        }
        devices_ = 0;
    }

private:
    static constexpr size_t l0Elems = TFHEpp::lvl0param::n + 1;
    static constexpr size_t trlweElems =
        (TFHEpp::lvl1param::k + 1) * TFHEpp::lvl1param::n;

    struct BatchSlot {
        explicit BatchSlot(int cudaDevice, unsigned capacity)
            : device(cudaDevice), capacity(capacity)
        {
            cudaSetDevice(device);
            if (cudaEventCreateWithFlags(&completion, cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&inHost),
                              capacity * l0Elems * sizeof(TFHEpp::lvl0param::T),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&outHost),
                              capacity * trlweElems * sizeof(TFHEpp::lvl1param::T),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&inDev),
                           capacity * l0Elems * sizeof(TFHEpp::lvl0param::T)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&outDev),
                           capacity * trlweElems * sizeof(TFHEpp::lvl1param::T)) != cudaSuccess) {
                cleanup();
                throw std::runtime_error("Tangor could not allocate CUDA RAM batch slot");
            }
            jobs.reserve(capacity);
        }

        ~BatchSlot() { cleanup(); }

        void cleanup()
        {
            cudaSetDevice(device);
            if (completion != nullptr) cudaEventDestroy(completion);
            if (inDev != nullptr) cudaFree(inDev);
            if (outDev != nullptr) cudaFree(outDev);
            if (inHost != nullptr) cudaFreeHost(inHost);
            if (outHost != nullptr) cudaFreeHost(outHost);
        }

        int device;
        unsigned capacity;
        cudaEvent_t completion = nullptr;
        TFHEpp::lvl0param::T* inHost = nullptr;
        TFHEpp::lvl1param::T* outHost = nullptr;
        TFHEpp::lvl0param::T* inDev = nullptr;
        TFHEpp::lvl1param::T* outDev = nullptr;
        std::vector<RamBootstrapJob> jobs;
    };

    struct DeviceLane {
        explicit DeviceLane(int cudaDevice, unsigned capacity) : device(cudaDevice)
        {
            cudaSetDevice(device);
            int leastPriority = 0;
            int greatestPriority = 0;
            cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
            if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, leastPriority) != cudaSuccess) {
                if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                    throw std::runtime_error("Tangor could not create CUDA RAM stream");
            }
            slots[0] = std::make_unique<BatchSlot>(device, capacity);
            slots[1] = std::make_unique<BatchSlot>(device, capacity);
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
        std::array<std::unique_ptr<BatchSlot>, 2> slots;
    };

    void start(unsigned devices)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!dispatchers_.empty()) {
            if (devices_ != devices)
                throw std::runtime_error(
                    "Tangor's CUDA RAM worker configuration changed at runtime");
            return;
        }

        std::vector<unsigned> budgets(devices);
        unsigned totalSm = 0;
        for (unsigned d = 0; d < devices; ++d) {
            cudaDeviceProp properties{};
            if (cudaGetDeviceProperties(&properties, static_cast<int>(d)) != cudaSuccess)
                throw std::runtime_error("Tangor could not inspect a CUDA device");
            budgets[d] = static_cast<unsigned>(properties.multiProcessorCount);
            totalSm += budgets[d];
        }
        maxBatch_ = parsePositiveEnvOrDefault("TANGOR_RAM_CUDA_BATCH_SIZE", 512);
        preQueueMin_ = std::min<unsigned>(maxBatch_, 216u);
        coalesceGapUs_ = parseNonNegativeEnvOrDefault("TANGOR_RAM_CUDA_COALESCE_US", 30);
        coalesceMaxUs_ = coalesceGapUs_ * 4;
        devices_ = devices;
        idleDevices_ = devices;
        idleDevicesAtomic_.store(devices, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> profileLock(criticalProfileMutex);
            criticalRamBlockBudgets = budgets;
        }
        deviceLanes_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            deviceLanes_.emplace_back(std::make_unique<DeviceLane>(static_cast<int>(d), maxBatch_));
        ramProfileSlots.store(totalSm, std::memory_order_relaxed);
        dispatchers_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            dispatchers_.emplace_back([this, d] {
                cudaSetDevice(static_cast<int>(d));
                run(static_cast<int>(d));
            });
    }

    void finish(DeviceLane& lane, BatchSlot& slot, cudaError_t status)
    {
        const auto finishedAt = ProfileClock::now();
        const unsigned batchSize = static_cast<unsigned>(slot.jobs.size());
        for (size_t i = 0; i < slot.jobs.size(); ++i) {
            auto& job = slot.jobs[i];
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
                const auto* src = slot.outHost + i * trlweElems;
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
        slot.jobs.clear();
    }

    bool launch(DeviceLane& lane, BatchSlot& slot)
    {
        const auto launchedAt = ProfileClock::now();
        const size_t count = slot.jobs.size();
        for (size_t i = 0; i < count; ++i) {
            auto& job = slot.jobs[i];
            job.launchedAt = launchedAt;
            if (iyokanRuntimeProfileEnabled())
                recordIyokanRuntimeProfile(
                    IyokanProfileKind::CudaRamQueue,
                    profileElapsed(job.queuedAt, launchedAt));
            std::copy(job.input.begin(), job.input.end(),
                      slot.inHost + i * l0Elems);
        }
        CriticalCuptiCorrelation correlation(
            slot.jobs.empty() ? 0 : slot.jobs.front().criticalOperationId);
        cudaMemcpyAsync(slot.inDev, slot.inHost,
                        count * l0Elems * sizeof(TFHEpp::lvl0param::T),
                        cudaMemcpyHostToDevice, lane.stream);
        cufhe::BootstrapTLWE2TRLWEBatch(
            slot.outDev, trlweElems, slot.inDev, l0Elems,
            TFHEpp::lvl1param::μ, static_cast<uint32_t>(count),
            lane.stream, lane.device);
        cudaMemcpyAsync(slot.outHost, slot.outDev,
                        count * trlweElems * sizeof(TFHEpp::lvl1param::T),
                        cudaMemcpyDeviceToHost, lane.stream);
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
                BatchSlot& doneSlot = *lane.slots[static_cast<size_t>(activeIdx)];
                cudaError_t doneStatus = cudaSuccess;
                for (unsigned spins = 0;; ++spins) {
                    doneStatus = cudaEventQuery(doneSlot.completion);
                    if (doneStatus != cudaErrorNotReady) break;
                    if (spins < 64)
                        std::this_thread::yield();
                    else
                        std::this_thread::sleep_for(std::chrono::microseconds(5));
                }

                // If another full wave is already queued, launch it immediately on the
                // alternate slot before unpacking the finished slot so CPU unpack
                // overlaps with the GPU executing the new batch.
                int nextIdx = -1;
                if (pendingCount_.load(std::memory_order_relaxed) >= preQueueMin_) {
                    const int altIdx = 1 - activeIdx;
                    BatchSlot& altSlot = *lane.slots[static_cast<size_t>(altIdx)];
                    bool gotWork = false;
                    bool moreWork = false;
                    {
                        std::lock_guard<std::mutex> lock(queueMutex_);
                        if (jobs_.size() >= preQueueMin_) {
                            const unsigned idle = std::max(1u, idleDevices_ + 1u);
                            size_t take = jobs_.size();
                            if (idle > 1 && take >= 2)
                                take = (take + idle - 1) / idle;
                            if (take > maxBatch_) take = maxBatch_;
                            for (size_t i = 0; i < take; ++i) {
                                altSlot.jobs.push_back(std::move(jobs_.front()));
                                jobs_.pop_front();
                            }
                            pendingCount_.store(jobs_.size(), std::memory_order_relaxed);
                            gotWork = true;
                            moreWork = !jobs_.empty();
                        }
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
                    idleDevicesAtomic_.store(idleDevices_, std::memory_order_relaxed);
                }
            }

            // Device is idle: wait for jobs and coalesce narrow bursts.
            BatchSlot& slot = *lane.slots[0];
            {
                std::unique_lock<std::mutex> lock(queueMutex_);
                ready_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (stopping_ && jobs_.empty()) break;

                if (coalesceGapUs_ > 0 && jobs_.size() < size_t(maxBatch_) * std::max(1u, idleDevices_)) {
                    const auto waitStart = ProfileClock::now();
                    while (!stopping_ &&
                           jobs_.size() < size_t(maxBatch_) * std::max(1u, idleDevices_)) {
                        const auto now = ProfileClock::now();
                        const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - lastArrival_).count();
                        const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - waitStart).count();
                        if (sinceLast >= coalesceGapUs_ || totalWait >= coalesceMaxUs_)
                            break;
                        const auto rem = std::min<long>(
                            coalesceGapUs_ - sinceLast, coalesceMaxUs_ - totalWait);
                        ready_.wait_for(lock, std::chrono::microseconds(std::max<long>(1, rem)));
                    }
                }
                if (jobs_.empty()) continue;

                const unsigned idle = std::max(1u, idleDevices_);
                size_t take = jobs_.size();
                if (idle > 1 && take >= 2)
                    take = (take + idle - 1) / idle;
                if (take > maxBatch_) take = maxBatch_;
                for (size_t i = 0; i < take; ++i) {
                    slot.jobs.push_back(std::move(jobs_.front()));
                    jobs_.pop_front();
                }
                pendingCount_.store(jobs_.size(), std::memory_order_relaxed);
                --idleDevices_;
                idleDevicesAtomic_.store(idleDevices_, std::memory_order_relaxed);
                const bool moreWork = !jobs_.empty();
                lock.unlock();
                if (moreWork) ready_.notify_one();
            }

            if (launch(lane, slot)) {
                activeIdx = 0;
            } else {
                std::lock_guard<std::mutex> lock(queueMutex_);
                ++idleDevices_;
                idleDevicesAtomic_.store(idleDevices_, std::memory_order_relaxed);
            }
        }
    }

    std::mutex mutex_;
    std::mutex queueMutex_;
    std::condition_variable ready_;
    std::deque<RamBootstrapJob> jobs_;
    std::atomic_size_t pendingCount_{0};
    ProfileClock::time_point lastArrival_{};
    std::vector<std::unique_ptr<DeviceLane>> deviceLanes_;
    std::vector<std::thread> dispatchers_;
    bool stopping_ = false;
    unsigned devices_ = 0;
    unsigned idleDevices_ = 0;
    std::atomic_uint idleDevicesAtomic_{0};
    unsigned maxBatch_ = 512;
    unsigned preQueueMin_ = 216;
    unsigned coalesceGapUs_ = 30;
    unsigned coalesceMaxUs_ = 120;
};

RamBootstrapCudaPool ramBootstrapCudaPool;

// Batched, load-balanced multi-GPU gate pool using cuFHEpp's MixedGateBootstrapBatch.
// Combines heterogeneous binary gates and MUX/NMUX gates into a single grid launch
// per GPU (cooperative 8/4-CTA for narrow waves, 1x for medium binary waves, and
// Batch2x 2-BR-per-CTA BSK reuse for wide waves and MUX gates), with batched StarPU
// end-dependency completion releases and low-latency polling.
struct GateBootstrapJob {
    IyokanBinaryGate gate;
    IyokanTLWE* output;
    const IyokanTLWE* first;
    const IyokanTLWE* second;
    const IyokanTLWE* third = nullptr;
    starpu_task* task;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{};
    ProfileClock::time_point launchedAt{};
    ProfileClock::time_point submittedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
};

struct GateBootstrapBatchCompletion {
    std::vector<starpu_task*> tasks;
};

void releaseGateBootstrapBatchTask(void*[], void* argument)
{
    std::unique_ptr<GateBootstrapBatchCompletion> completion(
        static_cast<GateBootstrapBatchCompletion*>(argument));
    for (starpu_task* task : completion->tasks)
        starpu_task_end_dep_release(task);
}

starpu_codelet gateBootstrapCompletionCodelet = [] {
    starpu_codelet codelet{};
    codelet.where = STARPU_CPU;
    codelet.cpu_funcs[0] = releaseGateBootstrapBatchTask;
    codelet.cpu_funcs_name[0] = "IyokanCudaGatePoolBatchCompletion";
    codelet.nbuffers = 0;
    return codelet;
}();

class GateBootstrapCudaPool {
public:
    void prepare(unsigned devices)
    {
        start(devices);
    }

    void enqueue(GateBootstrapJob job)
    {
        const auto now = ProfileClock::now();
        job.queuedAt = now;
        if (iyokanRuntimeProfileEnabled())
            gateProfileKindCounts[static_cast<size_t>(job.gate)].fetch_add(
                1, std::memory_order_relaxed);
        bool wakeAll = false;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            const size_t brCost = (job.gate == IyokanBinaryGate::MUX) ? 2 : 1;
            pending_.push_back(std::move(job));
            pendingBR_ += brCost;
            lastArrival_ = now;
            const size_t depth = pending_.size();
            pendingBRApprox_.store(pendingBR_, std::memory_order_relaxed);
            if (iyokanRuntimeProfileEnabled())
                updateMaximum(gateMaximumQueueDepth, depth);
            wakeAll = (idleDevices_ > 1 && depth >= 2);
        }
        if (wakeAll)
            ready_.notify_all();
        else
            ready_.notify_one();
    }

    void shutdown()
    {
        if (dispatchers_.empty()) return;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& dispatcher : dispatchers_) dispatcher.join();
        dispatchers_.clear();
        deviceLanes_.clear();
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = false;
            pending_.clear();
            pendingBR_ = 0;
            pendingBRApprox_.store(0, std::memory_order_relaxed);
            idleDevices_ = 0;
            idleDevicesAtomic_.store(0, std::memory_order_relaxed);
        }
        devices_ = 0;
    }

private:
    static constexpr size_t tlweElems = P::n + 1;

    struct MixedBatchSlot {
        explicit MixedBatchSlot(int cudaDevice, unsigned maxOps)
            : device(cudaDevice), maxOps(maxOps), maxInputs(3 * maxOps)
        {
            cudaSetDevice(device);
            const size_t inBytes = maxInputs * tlweElems * sizeof(P::T);
            const size_t outBytes = maxOps * tlweElems * sizeof(P::T);
            const size_t opsBytes = maxOps * sizeof(cufhe::IndexedGateOp);
            if (cudaEventCreateWithFlags(&completion, cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&inHost), inBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&outHost), outBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&opsHost), opsBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&inDev), inBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&outDev), outBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&opsDev), opsBytes) != cudaSuccess) {
                cleanup();
                throw std::runtime_error("Tangor could not allocate CUDA mixed gate batch slot");
            }
            jobs.reserve(maxOps);
        }

        ~MixedBatchSlot() { cleanup(); }

        void cleanup()
        {
            cudaSetDevice(device);
            if (completion != nullptr) cudaEventDestroy(completion);
            if (inDev != nullptr) cudaFree(inDev);
            if (outDev != nullptr) cudaFree(outDev);
            if (opsDev != nullptr) cudaFree(opsDev);
            if (inHost != nullptr) cudaFreeHost(inHost);
            if (outHost != nullptr) cudaFreeHost(outHost);
            if (opsHost != nullptr) cudaFreeHost(opsHost);
        }

        int device;
        unsigned maxOps;
        unsigned maxInputs;
        cudaEvent_t completion = nullptr;
        P::T* inHost = nullptr;
        P::T* outHost = nullptr;
        cufhe::IndexedGateOp* opsHost = nullptr;
        P::T* inDev = nullptr;
        P::T* outDev = nullptr;
        cufhe::IndexedGateOp* opsDev = nullptr;
        std::vector<GateBootstrapJob> jobs;
        uint32_t numBinary = 0;
        uint32_t numMux = 0;
    };

    struct DeviceLane {
        explicit DeviceLane(int cudaDevice, unsigned maxOps) : device(cudaDevice)
        {
            cudaSetDevice(device);
            int leastPriority = 0;
            int greatestPriority = 0;
            cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
            if (cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatestPriority) != cudaSuccess) {
                if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                    throw std::runtime_error("Tangor could not create CUDA gate stream");
            }
            slots[0] = std::make_unique<MixedBatchSlot>(device, maxOps);
            slots[1] = std::make_unique<MixedBatchSlot>(device, maxOps);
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
        std::array<std::unique_ptr<MixedBatchSlot>, 2> slots;
    };

    void start(unsigned devices)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!dispatchers_.empty()) {
            if (devices_ != devices)
                throw std::runtime_error(
                    "Tangor's CUDA gate worker configuration changed at runtime");
            return;
        }

        std::vector<unsigned> budgets(devices);
        unsigned totalBudget = 0;
        for (unsigned d = 0; d < devices; ++d) {
            cudaDeviceProp properties{};
            if (cudaGetDeviceProperties(&properties, static_cast<int>(d)) != cudaSuccess)
                throw std::runtime_error("Tangor could not inspect a CUDA device");
            budgets[d] = 2u * static_cast<unsigned>(properties.multiProcessorCount);
            totalBudget += budgets[d];
        }
        maxBatchBR_ = parsePositiveEnvOrDefault("TANGOR_CUDA_BATCH_MAX_BR", 432);
        preQueueMinBR_ = std::min<unsigned>(maxBatchBR_, 216u);
        coalesceGapUs_ = parseNonNegativeEnvOrDefault("TANGOR_CUDA_BATCH_COALESCE_US", 40);
        coalesceMaxUs_ = parseNonNegativeEnvOrDefault(
            "TANGOR_CUDA_BATCH_COALESCE_MAX_US",
            std::max(coalesceGapUs_ * 4, 160u));

        devices_ = devices;
        idleDevices_ = devices;
        idleDevicesAtomic_.store(devices, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> profileLock(criticalProfileMutex);
            criticalGateBlockBudgets = budgets;
        }
        deviceLanes_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            deviceLanes_.emplace_back(std::make_unique<DeviceLane>(static_cast<int>(d), maxBatchBR_));
        gateProfileSlots.store(totalBudget, std::memory_order_relaxed);
        dispatchers_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            dispatchers_.emplace_back([this, d] {
                cudaSetDevice(static_cast<int>(d));
                run(static_cast<int>(d));
            });
    }

    static void releaseBatch(std::vector<starpu_task*>& tasks,
                             std::vector<GateBootstrapJob>& jobs)
    {
        if (tasks.empty()) return;
        auto* completion = new GateBootstrapBatchCompletion{std::move(tasks)};
        const int releaseStatus = starpu_task_insert(
            &gateBootstrapCompletionCodelet, STARPU_CL_ARGS_NFREE, completion,
            sizeof(*completion), 0);
        if (releaseStatus != 0) {
            delete completion;
            for (auto& job : jobs)
                job.state->error.store(releaseStatus, std::memory_order_release);
        }
    }

    void finish(DeviceLane& lane, MixedBatchSlot& slot, cudaError_t status)
    {
        const auto finishedAt = ProfileClock::now();
        const unsigned batchSize = static_cast<unsigned>(slot.jobs.size());
        std::vector<starpu_task*> tasks;
        tasks.reserve(batchSize);
        for (size_t i = 0; i < slot.jobs.size(); ++i) {
            auto& job = slot.jobs[i];
            if (iyokanRuntimeProfileEnabled()) {
                const std::uint64_t serviceNanoseconds =
                    profileElapsed(job.launchedAt, finishedAt);
                recordIyokanRuntimeProfile(
                    IyokanProfileKind::CudaGateService, serviceNanoseconds);
                gateProfileKindServiceNanoseconds[static_cast<size_t>(job.gate)]
                    .fetch_add(serviceNanoseconds, std::memory_order_relaxed);
            }
            appendCriticalOperation(
                job.criticalOperationId, job.criticalNodeId, "cuda_gate",
                gateProfileName(job.gate), job.queuedAt, job.launchedAt,
                finishedAt, lane.device,
                reinterpret_cast<std::uintptr_t>(lane.stream),
                batchSize, job.submittedAt);
            if (status == cudaSuccess) {
                std::copy_n(slot.outHost + i * tlweElems, tlweElems,
                            job.output->begin());
            } else {
                job.state->error.store(static_cast<int>(status),
                                       std::memory_order_release);
            }
            tasks.push_back(job.task);
        }
        releaseBatch(tasks, slot.jobs);
        slot.jobs.clear();
        slot.numBinary = 0;
        slot.numMux = 0;
    }

    bool launch(DeviceLane& lane, MixedBatchSlot& slot)
    {
        const auto launchedAt = ProfileClock::now();
        const uint32_t totalOps = slot.numBinary + slot.numMux;
        uint32_t inCount = 0;
        for (uint32_t i = 0; i < totalOps; ++i) {
            auto& job = slot.jobs[i];
            job.launchedAt = launchedAt;
            if (iyokanRuntimeProfileEnabled())
                recordIyokanRuntimeProfile(
                    IyokanProfileKind::CudaGateQueue,
                    profileElapsed(job.queuedAt, launchedAt));

            const uint32_t idx0 = inCount++;
            std::copy(job.first->begin(), job.first->end(),
                      slot.inHost + size_t(idx0) * tlweElems);
            const uint32_t idx1 = inCount++;
            std::copy(job.second->begin(), job.second->end(),
                      slot.inHost + size_t(idx1) * tlweElems);
            uint32_t idx2 = 0;
            if (job.third != nullptr) {
                idx2 = inCount++;
                std::copy(job.third->begin(), job.third->end(),
                          slot.inHost + size_t(idx2) * tlweElems);
            }
            slot.opsHost[i] = {
                i, idx0, idx1, idx2,
                static_cast<uint8_t>(toCufheGateKind(job.gate)), {0, 0, 0}};
        }

        CriticalCuptiCorrelation correlation(
            slot.jobs.empty() ? 0 : slot.jobs.front().criticalOperationId);
        cudaMemcpyAsync(slot.inDev, slot.inHost,
                        size_t(inCount) * tlweElems * sizeof(P::T),
                        cudaMemcpyHostToDevice, lane.stream);
        cudaMemcpyAsync(slot.opsDev, slot.opsHost,
                        size_t(totalOps) * sizeof(cufhe::IndexedGateOp),
                        cudaMemcpyHostToDevice, lane.stream);
        cufhe::MixedGateBootstrapBatch<TFHEpp::lvl01param,
                                       TFHEpp::lvl1param::μ,
                                       TFHEpp::lvl10param>(
            slot.outDev, tlweElems, slot.inDev, tlweElems,
            slot.opsDev, slot.numBinary, slot.numMux,
            lane.stream, lane.device);
        cudaMemcpyAsync(slot.outHost, slot.outDev,
                        size_t(totalOps) * tlweElems * sizeof(P::T),
                        cudaMemcpyDeviceToHost, lane.stream);
        const cudaError_t status = cudaEventRecord(slot.completion, lane.stream);
        if (status != cudaSuccess) {
            finish(lane, slot, status);
            return false;
        }
        return true;
    }

    // Pull in strict FIFO order (preserving Iyokan's ranku critical-path priority),
    // then partition the pulled batch into [binary..., mux...] for MixedGateBootstrapBatch.
    // Must be called with queueMutex_ held and non-empty pending_.
    void pullBatchLocked(MixedBatchSlot& slot, unsigned idle)
    {
        const size_t totalBR = pendingBR_;
        size_t budgetBR = maxBatchBR_;
        if (idle > 1 && totalBR >= 2) {
            const size_t fairShare = (totalBR + idle - 1) / idle;
            budgetBR = std::min<size_t>(budgetBR, fairShare);
        }

        size_t usedBR = 0;
        uint32_t takenBin = 0;
        uint32_t takenMux = 0;
        while (!pending_.empty()) {
            const bool isMux = (pending_.front().gate == IyokanBinaryGate::MUX);
            const size_t cost = isMux ? 2 : 1;
            if (usedBR + cost > budgetBR && (takenBin + takenMux) > 0)
                break;
            slot.jobs.push_back(std::move(pending_.front()));
            pending_.pop_front();
            pendingBR_ -= cost;
            usedBR += cost;
            if (isMux) ++takenMux;
            else ++takenBin;
        }
        if (takenBin > 0 && takenMux > 0) {
            std::stable_partition(
                slot.jobs.begin(), slot.jobs.end(),
                [](const GateBootstrapJob& j) {
                    return j.gate != IyokanBinaryGate::MUX;
                });
        }
        slot.numBinary = takenBin;
        slot.numMux = takenMux;
        pendingBRApprox_.store(pendingBR_, std::memory_order_relaxed);
    }

    void run(int device)
    {
        DeviceLane& lane = *deviceLanes_[static_cast<unsigned>(device)];
        int activeIdx = -1;

        for (;;) {
            if (activeIdx >= 0) {
                MixedBatchSlot& doneSlot = *lane.slots[static_cast<size_t>(activeIdx)];
                cudaError_t doneStatus = cudaSuccess;
                for (unsigned spins = 0;; ++spins) {
                    doneStatus = cudaEventQuery(doneSlot.completion);
                    if (doneStatus != cudaErrorNotReady) break;
                    if (spins < 64)
                        std::this_thread::yield();
                    else
                        std::this_thread::sleep_for(std::chrono::microseconds(5));
                }

                // If a full wave is already waiting in the queue, launch it on the
                // alternate slot BEFORE unpacking & releasing doneSlot so the GPU
                // starts the next wave immediately while CPU unpacks in parallel.
                // On narrow/tail waves (< preQueueMinBR_), unpack & release first
                // so dependent downstream gates unlock with minimum latency.
                int nextIdx = -1;
                if (pendingBRApprox_.load(std::memory_order_relaxed) >= preQueueMinBR_) {
                    const int altIdx = 1 - activeIdx;
                    MixedBatchSlot& altSlot = *lane.slots[static_cast<size_t>(altIdx)];
                    bool gotWork = false;
                    bool moreWork = false;
                    {
                        std::lock_guard<std::mutex> lock(queueMutex_);
                        if (pendingBR_ >= preQueueMinBR_) {
                            pullBatchLocked(altSlot, idleDevices_ + 1u);
                            gotWork = !altSlot.jobs.empty();
                            moreWork = !pending_.empty();
                        }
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
                    idleDevicesAtomic_.store(idleDevices_, std::memory_order_relaxed);
                }
            }

            // Device is idle: wait for work and adaptively coalesce narrow waves.
            MixedBatchSlot& slot = *lane.slots[0];
            {
                std::unique_lock<std::mutex> lock(queueMutex_);
                ready_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                if (stopping_ && pending_.empty()) break;

                if (coalesceGapUs_ > 0 &&
                    pendingBR_ < size_t(maxBatchBR_) * std::max(1u, idleDevices_)) {
                    const auto waitStart = ProfileClock::now();
                    while (!stopping_ &&
                           pendingBR_ < size_t(maxBatchBR_) * std::max(1u, idleDevices_)) {
                        const auto now = ProfileClock::now();
                        const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - lastArrival_).count();
                        const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                            now - waitStart).count();
                        if (sinceLast >= coalesceGapUs_ || totalWait >= coalesceMaxUs_)
                            break;
                        const auto rem = std::min<long>(
                            coalesceGapUs_ - sinceLast, coalesceMaxUs_ - totalWait);
                        ready_.wait_for(lock, std::chrono::microseconds(std::max<long>(1, rem)));
                    }
                }

                if (pending_.empty()) continue;

                const unsigned idle = std::max(1u, idleDevices_);
                pullBatchLocked(slot, idle);
                --idleDevices_;
                idleDevicesAtomic_.store(idleDevices_, std::memory_order_relaxed);
                const bool moreWork = !pending_.empty();
                lock.unlock();
                if (moreWork) ready_.notify_one();
            }

            if (launch(lane, slot)) {
                activeIdx = 0;
            } else {
                std::lock_guard<std::mutex> lock(queueMutex_);
                ++idleDevices_;
                idleDevicesAtomic_.store(idleDevices_, std::memory_order_relaxed);
            }
        }
    }

    std::mutex mutex_;
    std::mutex queueMutex_;
    std::condition_variable ready_;
    std::deque<GateBootstrapJob> pending_;
    size_t pendingBR_ = 0;
    std::atomic_size_t pendingBRApprox_{0};
    ProfileClock::time_point lastArrival_{};
    std::vector<std::unique_ptr<DeviceLane>> deviceLanes_;
    std::vector<std::thread> dispatchers_;
    bool stopping_ = false;
    unsigned devices_ = 0;
    unsigned idleDevices_ = 0;
    std::atomic_uint idleDevicesAtomic_{0};
    unsigned maxBatchBR_ = 432;
    unsigned preQueueMinBR_ = 216;
    unsigned coalesceGapUs_ = 40;
    unsigned coalesceMaxUs_ = 160;
};

GateBootstrapCudaPool gateBootstrapCudaPool;

// Batched multi-GPU HomMUXwoSE pool (replaces 78-211ms CPU HomMUXwoSE with ~2.5ms GPU!).
struct MuxWoSEJob {
    IyokanTRLWE* output;
    const IyokanTLWE* select;
    const IyokanTLWE* whenTrue;
    const IyokanTLWE* whenFalse;
    starpu_task* task;
    std::shared_ptr<IyokanStarpuTask::State> state;
    ProfileClock::time_point queuedAt{};
    ProfileClock::time_point launchedAt{};
    ProfileClock::time_point submittedAt{};
    std::uint64_t criticalOperationId = 0;
    int criticalNodeId = -1;
    std::string criticalKind;
};

class MuxWoSECudaPool {
public:
    void prepare(unsigned devices) { start(devices); }

    void enqueue(MuxWoSEJob job)
    {
        const auto now = ProfileClock::now();
        job.queuedAt = now;
        bool wakeAll = false;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            jobs_.push_back(std::move(job));
            lastArrival_ = now;
            wakeAll = (idleDevices_ > 1 && jobs_.size() >= 2);
        }
        if (wakeAll)
            ready_.notify_all();
        else
            ready_.notify_one();
    }

    void shutdown()
    {
        if (dispatchers_.empty()) return;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& d : dispatchers_) d.join();
        dispatchers_.clear();
        lanes_.clear();
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopping_ = false;
            jobs_.clear();
            idleDevices_ = 0;
        }
        devices_ = 0;
    }

private:
    static constexpr size_t l0Elems = TFHEpp::lvl0param::n + 1;
    static constexpr size_t trlweElems =
        (TFHEpp::lvl1param::k + 1) * TFHEpp::lvl1param::n;

    struct Lane {
        explicit Lane(int cudaDevice, unsigned cap)
            : device(cudaDevice), capacity(cap)
        {
            cudaSetDevice(device);
            const size_t inBytes = cap * l0Elems * sizeof(TFHEpp::lvl0param::T);
            const size_t outBytes = cap * trlweElems * sizeof(TFHEpp::lvl1param::T);
            int leastPriority = 0;
            int greatestPriority = 0;
            cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
            const cudaError_t streamStatus =
                cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatestPriority);
            if ((streamStatus != cudaSuccess &&
                 cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) ||
                cudaEventCreateWithFlags(&completion, cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&selHost), inBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&tHost), inBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&fHost), inBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&outHost), outBytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&selDev), inBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&tDev), inBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&fDev), inBytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&outDev), outBytes) != cudaSuccess) {
                cleanup();
                throw std::runtime_error("Tangor could not allocate CUDA MuxWoSE lane");
            }
            jobs.reserve(cap);
        }

        ~Lane() { cleanup(); }

        void cleanup()
        {
            cudaSetDevice(device);
            if (completion != nullptr) cudaEventDestroy(completion);
            if (selDev != nullptr) cudaFree(selDev);
            if (tDev != nullptr) cudaFree(tDev);
            if (fDev != nullptr) cudaFree(fDev);
            if (outDev != nullptr) cudaFree(outDev);
            if (selHost != nullptr) cudaFreeHost(selHost);
            if (tHost != nullptr) cudaFreeHost(tHost);
            if (fHost != nullptr) cudaFreeHost(fHost);
            if (outHost != nullptr) cudaFreeHost(outHost);
            if (stream != nullptr) cudaStreamDestroy(stream);
        }

        int device;
        unsigned capacity;
        cudaStream_t stream = nullptr;
        cudaEvent_t completion = nullptr;
        TFHEpp::lvl0param::T* selHost = nullptr;
        TFHEpp::lvl0param::T* tHost = nullptr;
        TFHEpp::lvl0param::T* fHost = nullptr;
        TFHEpp::lvl1param::T* outHost = nullptr;
        TFHEpp::lvl0param::T* selDev = nullptr;
        TFHEpp::lvl0param::T* tDev = nullptr;
        TFHEpp::lvl0param::T* fDev = nullptr;
        TFHEpp::lvl1param::T* outDev = nullptr;
        std::vector<MuxWoSEJob> jobs;
    };

    void start(unsigned devices)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!dispatchers_.empty()) return;
        devices_ = devices;
        idleDevices_ = devices;
        lanes_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            lanes_.emplace_back(std::make_unique<Lane>(static_cast<int>(d), maxBatch_));
        dispatchers_.reserve(devices);
        for (unsigned d = 0; d < devices; ++d)
            dispatchers_.emplace_back([this, d] {
                cudaSetDevice(static_cast<int>(d));
                run(static_cast<int>(d));
            });
    }

    void finish(Lane& lane, cudaError_t status)
    {
        const auto finishedAt = ProfileClock::now();
        const unsigned batchSize = static_cast<unsigned>(lane.jobs.size());
        std::vector<starpu_task*> tasks;
        tasks.reserve(batchSize);
        for (size_t i = 0; i < lane.jobs.size(); ++i) {
            auto& job = lane.jobs[i];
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
                const auto* src = lane.outHost + i * trlweElems;
                std::copy_n(src, TFHEpp::lvl1param::n, (*job.output)[0].begin());
                std::copy_n(src + TFHEpp::lvl1param::n, TFHEpp::lvl1param::n,
                            (*job.output)[1].begin());
            } else {
                job.state->error.store(static_cast<int>(status),
                                       std::memory_order_release);
            }
            tasks.push_back(job.task);
        }
        auto* completion = new GateBootstrapBatchCompletion{std::move(tasks)};
        const int releaseStatus = starpu_task_insert(
            &gateBootstrapCompletionCodelet, STARPU_CL_ARGS_NFREE, completion,
            sizeof(*completion), 0);
        if (releaseStatus != 0) {
            delete completion;
            for (auto& job : lane.jobs)
                job.state->error.store(releaseStatus, std::memory_order_release);
        }
        lane.jobs.clear();
    }

    void launch(Lane& lane)
    {
        const auto launchedAt = ProfileClock::now();
        const size_t count = lane.jobs.size();
        for (size_t i = 0; i < count; ++i) {
            auto& job = lane.jobs[i];
            job.launchedAt = launchedAt;
            std::copy(job.select->begin(), job.select->end(), lane.selHost + i * l0Elems);
            std::copy(job.whenTrue->begin(), job.whenTrue->end(), lane.tHost + i * l0Elems);
            std::copy(job.whenFalse->begin(), job.whenFalse->end(), lane.fHost + i * l0Elems);
        }
        CriticalCuptiCorrelation correlation(
            lane.jobs.empty() ? 0 : lane.jobs.front().criticalOperationId);
        const size_t inBytes = count * l0Elems * sizeof(TFHEpp::lvl0param::T);
        cudaMemcpyAsync(lane.selDev, lane.selHost, inBytes, cudaMemcpyHostToDevice, lane.stream);
        cudaMemcpyAsync(lane.tDev, lane.tHost, inBytes, cudaMemcpyHostToDevice, lane.stream);
        cudaMemcpyAsync(lane.fDev, lane.fHost, inBytes, cudaMemcpyHostToDevice, lane.stream);
        cufhe::MuxWoSEBootstrapBatch(
            lane.outDev, trlweElems, lane.selDev, l0Elems,
            lane.tDev, l0Elems, lane.fDev, l0Elems,
            static_cast<uint32_t>(count), lane.stream, lane.device);
        cudaMemcpyAsync(lane.outHost, lane.outDev,
                        count * trlweElems * sizeof(TFHEpp::lvl1param::T),
                        cudaMemcpyDeviceToHost, lane.stream);
        const cudaError_t status = cudaEventRecord(lane.completion, lane.stream);
        if (status != cudaSuccess)
            finish(lane, status);
    }

    void run(int device)
    {
        Lane& lane = *lanes_[static_cast<unsigned>(device)];
        for (;;) {
            if (!lane.jobs.empty()) {
                for (unsigned spins = 0;; ++spins) {
                    const cudaError_t status = cudaEventQuery(lane.completion);
                    if (status != cudaErrorNotReady) {
                        finish(lane, status);
                        break;
                    }
                    if (spins < 64)
                        std::this_thread::yield();
                    else
                        std::this_thread::sleep_for(std::chrono::microseconds(5));
                }
                {
                    std::lock_guard<std::mutex> lock(queueMutex_);
                    ++idleDevices_;
                }
            }

            {
                std::unique_lock<std::mutex> lock(queueMutex_);
                ready_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (stopping_ && jobs_.empty()) break;

                const auto waitStart = ProfileClock::now();
                while (!stopping_ && jobs_.size() < size_t(maxBatch_)) {
                    const auto now = ProfileClock::now();
                    const auto sinceLast = std::chrono::duration_cast<std::chrono::microseconds>(
                        now - lastArrival_).count();
                    const auto totalWait = std::chrono::duration_cast<std::chrono::microseconds>(
                        now - waitStart).count();
                    if (sinceLast >= 30 || totalWait >= 120) break;
                    ready_.wait_for(lock, std::chrono::microseconds(10));
                }
                if (jobs_.empty()) continue;

                const unsigned idle = std::max(1u, idleDevices_);
                size_t take = jobs_.size();
                if (idle > 1 && take >= 2)
                    take = (take + idle - 1) / idle;
                if (take > maxBatch_) take = maxBatch_;
                for (size_t i = 0; i < take; ++i) {
                    lane.jobs.push_back(std::move(jobs_.front()));
                    jobs_.pop_front();
                }
                --idleDevices_;
                const bool moreWork = !jobs_.empty();
                lock.unlock();
                if (moreWork) ready_.notify_one();
            }

            launch(lane);
        }
    }

    std::mutex mutex_;
    std::mutex queueMutex_;
    std::condition_variable ready_;
    std::deque<MuxWoSEJob> jobs_;
    ProfileClock::time_point lastArrival_{};
    std::vector<std::unique_ptr<Lane>> lanes_;
    std::vector<std::thread> dispatchers_;
    bool stopping_ = false;
    unsigned devices_ = 0;
    unsigned idleDevices_ = 0;
    static constexpr unsigned maxBatch_ = 128;
};

MuxWoSECudaPool muxWoSECudaPool;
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
        if (configuredCpuWorkers > 0)
            config.ncpus = static_cast<int>(configuredCpuWorkers);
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
        const IyokanTRLWE whenTrue = *reinterpret_cast<const IyokanTRLWE*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.whenTrue]));
        const IyokanTRLWE whenFalse = *reinterpret_cast<const IyokanTRLWE*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.whenFalse]));
        TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, whenTrue, whenFalse);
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
void cudaGatePoolSubmissionCodelet(void*[], void* argument)
{
    // The job remains live in the CUDA dispatcher until its event signals;
    // releasing the task end-dependency there is what exposes the output to
    // StarPU's dependent tasks.
    std::unique_ptr<GateBootstrapJob> job(
        static_cast<GateBootstrapJob*>(argument));
    gateBootstrapCudaPool.enqueue(std::move(*job));
}

starpu_codelet cudaGatePoolBinaryCodelet = makeCodelet(
    cudaGatePoolSubmissionCodelet, "IyokanCudaGatePoolBinary",
    {STARPU_W, STARPU_R, STARPU_R});
starpu_codelet cudaGatePoolMuxCodelet = makeCodelet(
    cudaGatePoolSubmissionCodelet, "IyokanCudaGatePoolMux",
    {STARPU_W, STARPU_R, STARPU_R, STARPU_R});

void cudaMuxWoSEPoolSubmissionCodelet(void*[], void* argument)
{
    std::unique_ptr<MuxWoSEJob> job(static_cast<MuxWoSEJob*>(argument));
    muxWoSECudaPool.enqueue(std::move(*job));
}

starpu_codelet cudaMuxWoSEPoolCodelet = makeCodelet(
    cudaMuxWoSEPoolSubmissionCodelet, "IyokanCudaMuxWoSEPool",
    {STARPU_W, STARPU_R, STARPU_R, STARPU_R});
#endif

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
    std::array<starpu_data_handle_t, Count> handles{};
    for (size_t i = 0; i < Count; ++i)
        handles[i] = persistentHandleFor(*values[i]);

    gateBootstrapCudaPool.prepare(configuredCudaDevices);
    auto state = std::make_shared<IyokanStarpuTask::State>();
    initializeCriticalState(state);
    state->output = handles[0];
    auto* callbackState =
        new std::shared_ptr<IyokanStarpuTask::State>(state);
    auto* job = new GateBootstrapJob{
        gate, values[0], values[1], values[2],
        Count == 4 ? values[3] : nullptr, nullptr, state,
        {}, {}, {}, 0, -1, {}};
    job->criticalOperationId = state->criticalOperationId;
    job->criticalNodeId = state->criticalNodeId;
    job->criticalKind = state->criticalKind;
    job->submittedAt = state->criticalQueuedAt;

    starpu_task* const task = starpu_task_create();
    task->cl = Count == 3 ? &cudaGatePoolBinaryCodelet : &cudaGatePoolMuxCodelet;
    for (size_t i = 0; i < Count; ++i)
        task->handles[i] = handles[i];
    task->cl_arg = job;
    task->callback_func = taskCompleted;
    task->callback_arg = callbackState;
    job->task = task;
    // The CPU codelet only enqueues work.  Keep StarPU's W/R dependency open
    // until the CUDA dispatcher copies the result back and releases it.
    starpu_task_end_dep_add(task, 1);
    const int status = starpu_task_submit(task);
    if (status != 0) {
        delete callbackState;
        delete job;
        starpu_task_destroy(task);
        throw std::runtime_error("Tangor could not submit a CUDA pool gate");
    }
    return std::shared_ptr<IyokanStarpuTask>(
        new IyokanStarpuTask(std::move(state)));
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

#if defined(USE_CUFHEPP) && defined(USE_GPU_FFT) && defined(USE_BLOCK_BINARY)
    if (configuredCudaDevices != 0) {
        muxWoSECudaPool.prepare(configuredCudaDevices);
        auto* job = new MuxWoSEJob{
            &output, &select, &whenTrue, &whenFalse,
            nullptr, state, {}, {}, {}, 0, -1, {}};
        job->criticalOperationId = state->criticalOperationId;
        job->criticalNodeId = state->criticalNodeId;
        job->criticalKind = state->criticalKind;
        job->submittedAt = state->criticalQueuedAt;

        starpu_task* const task = starpu_task_create();
        task->cl = &cudaMuxWoSEPoolCodelet;
        task->handles[0] = outputHandle;
        task->handles[1] = inputHandles[0];
        task->handles[2] = inputHandles[1];
        task->handles[3] = inputHandles[2];
        task->cl_arg = job;
        task->callback_func = taskCompleted;
        task->callback_arg = callbackState;
        job->task = task;
        starpu_task_end_dep_add(task, 1);
        const int status = starpu_task_submit(task);
        if (status != 0) {
            delete callbackState;
            delete job;
            starpu_task_destroy(task);
            throw std::runtime_error("Tangor could not submit a CUDA MuxWoSE task");
        }
        return std::shared_ptr<IyokanStarpuTask>(
            new IyokanStarpuTask(std::move(state)));
    }
#endif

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
        return ramBootstrapCudaPool.submit(output, input, configuredCudaDevices);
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
    configuredFrontendWorkers = std::max(cpuWorkers, frontendWorkers);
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
    ramBootstrapCudaPool.shutdown();
    gateBootstrapCudaPool.shutdown();
    muxWoSECudaPool.shutdown();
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
    }
#ifdef USE_CUFHEPP
    cleanupIyokanCufhepp();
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

void beginIyokanStarpuCapture(int nodeId, const std::string& kind)
{
    if (captureActive)
        throw std::runtime_error("Tangor nested an Iyokan StarPU capture");
    if (!pendingCMUX.empty())
        throw std::runtime_error("Tangor retained a CMUX batch across captures");
    captureActive = true;
    capturedTask.reset();
    captureCriticalNodeId = nodeId;
    captureCriticalKind = kind;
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
    // NOT is linear and does not need an evaluation key, but it still uses the
    // same StarPU lifetime as the bootstrapped gates.
    if (captureActive) flushCapturedCMUXBatch();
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
        const IyokanTRLWE trueCopy = whenTrue;
        const IyokanTRLWE falseCopy = whenFalse;
        TFHEpp::CMUXFFT<TFHEpp::lvl1param>(output, select, trueCopy,
                                           falseCopy);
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
    auto task = ramBootstrapCudaPool.submitBatch(outputs, inputs,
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


}  // namespace Tangor
