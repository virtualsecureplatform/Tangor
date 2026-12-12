#pragma once

#include <memory>
#include <cstdint>
#include <string>
#include <vector>

#include "tangor_tfhe.hpp"

namespace Tangor {

// Configure the StarPU runtime before the first gate is submitted. The CPU
// count is the compute-worker budget; CUDA devices are enabled only when the
// Tangor evaluator was built with cuFHEpp support.
// `frontendWorkers` is the number of logical Iyokan graph workers.  It is
// deliberately independent of the physical StarPU CPU-worker count: CUDA
// tasks return after an asynchronous launch, so a deep logical queue is
// required to keep the GPU busy without creating that many host threads.
void configureIyokanStarpu(unsigned cpuWorkers, unsigned cudaDevices,
                           unsigned frontendWorkers = 0);
unsigned iyokanStarpuCPUWorkerCount();
unsigned iyokanStarpuFrontendWorkerCount();
unsigned iyokanStarpuCudaDeviceCount();
bool iyokanStarpuUsesCuda();
enum class IyokanProfileKind {
    CpuCmuxChain,
    MuxWoSE,
    SampleExtractIdentityKeySwitch,
    CircuitBootstrap,
    CudaGateQueue,
    CudaGateService,
    CudaRamQueue,
    CudaRamService,
};
bool iyokanRuntimeProfileEnabled();
void recordIyokanRuntimeProfile(IyokanProfileKind kind,
                                std::uint64_t elapsedNanoseconds,
                                std::uint64_t operations = 1);
void prepareIyokanStarpu(const TFHEpp::EvalKey& evalKey);
void shutdownIyokanStarpu();

struct IyokanCriticalOperation {
    std::uint64_t id = 0;
    int nodeId = -1;
    std::string resource;
    std::string kind;
    std::uint64_t submittedNs = 0;
    std::uint64_t queuedNs = 0;
    std::uint64_t startedNs = 0;
    std::uint64_t finishedNs = 0;
    std::uint64_t threadCpuNs = 0;
    int device = -1;
    std::uint64_t stream = 0;
    unsigned batch = 1;
};

struct IyokanCriticalProfileSnapshot {
    std::vector<IyokanCriticalOperation> operations;
    struct CudaActivity {
        std::uint64_t operationId = 0;
        std::string kind;
        std::string name;
        std::uint64_t startNs = 0;
        std::uint64_t endNs = 0;
        std::uint64_t bytes = 0;
        int device = -1;
        std::uint64_t stream = 0;
        int gridX = 0, gridY = 0, gridZ = 0;
        int blockX = 0, blockY = 0, blockZ = 0;
    };
    std::vector<CudaActivity> cudaActivities;
    std::vector<unsigned> gateBlockBudgets;
    std::vector<unsigned> ramBlockBudgets;
    bool complete = true;
    std::uint64_t droppedRecords = 0;
    std::uint64_t clockCalibrationUncertaintyNs = 0;
};

// The critical profiler is entirely opt-in. These calls delimit one Iyokan
// graph cycle and correlate Tangor's asynchronous work with the graph node
// that submitted it.
void setIyokanCriticalProfileEnabled(bool enabled);
bool iyokanCriticalProfileEnabled();
void beginIyokanCriticalProfileCycle(std::uint64_t steadyClockStartNs = 0);
IyokanCriticalProfileSnapshot endIyokanCriticalProfileCycle();

// The KVSP/Iyokan frontend represents every ordinary circuit wire as a
// level-0 TLWE. Tangor's original experiment instead used level-1 wires, so
// keep this API separate from the legacy codelets.
using IyokanTLWE = TFHEpp::TLWE<TFHEpp::lvl0param>;
using IyokanTRLWE = TFHEpp::TRLWE<TFHEpp::lvl1param>;
using IyokanTRGSWFFT = TFHEpp::TRGSWFFT<TFHEpp::lvl1param>;

enum class IyokanBinaryGate {
    AND,
    NAND,
    ANDNOT,
    OR,
    NOR,
    ORNOT,
    XOR,
    XNOR,
    MUX,
};

// A non-blocking StarPU submission used by the KVSP task frontend.  The
// frontend polls this object before propagating a circuit value, at which
// point synchronizeOutput() makes the result available to ordinary CPU-only
// RAM/ROM tasks as well.
class IyokanStarpuTask {
public:
    struct State;

    explicit IyokanStarpuTask(std::shared_ptr<State> state);
    bool isFinished() const;
    void synchronizeOutput() const;

private:
    std::shared_ptr<State> state_;

    friend void beginIyokanStarpuCapture(int, const std::string&, int);
    friend std::shared_ptr<IyokanStarpuTask> endIyokanStarpuCapture();
    friend void runIyokanStarpuBinaryGate(IyokanBinaryGate, IyokanTLWE&,
                                          const IyokanTLWE&,
                                          const IyokanTLWE&,
                                          const TFHEpp::EvalKey&);
    friend void runIyokanStarpuNot(IyokanTLWE&, const IyokanTLWE&);
    friend void runIyokanStarpuMux(IyokanTLWE&, const IyokanTLWE&,
                                   const IyokanTLWE&, const IyokanTLWE&,
                                   const TFHEpp::EvalKey&);
    friend void runIyokanStarpuRamGateBootstrap(IyokanTRLWE&,
                                                const IyokanTLWE&,
                                                const TFHEpp::EvalKey&);
};

// These delimit the synchronous Iyokan task body.  When active, ordinary
// gate calls enqueue one StarPU task and return immediately; outside this
// scope the public gate API retains its synchronous behaviour.
void beginIyokanStarpuCapture(int nodeId = -1,
                              const std::string& kind = std::string(),
                              int priority = 0);
std::shared_ptr<IyokanStarpuTask> endIyokanStarpuCapture();
void synchronizeIyokanStarpuCapture();

// Tell the persistent-handle registry that a CPU-only Iyokan task has
// overwritten a value.
void synchronizeIyokanTLWE(const IyokanTLWE& value);
void markIyokanTLWEHostWrite(IyokanTLWE& value);
void markIyokanTRLWEHostWrite(IyokanTRLWE& value);
void markIyokanTRGSWFFTHostWrite(IyokanTRGSWFFT& value);

#ifdef USE_CUFHEPP
// cuFHEpp support for the level-0 gate representation used by Iyokan/KVSP.
// These are separate from Tangor's legacy level-1 CUDA wrappers.
bool initializeIyokanCufhepp(const TFHEpp::EvalKey& evalKey);
void cleanupIyokanCufhepp();

void iyokanCufheppHomAND(void* buffers[], void* clArg);
void iyokanCufheppHomNAND(void* buffers[], void* clArg);
void iyokanCufheppHomANDNOT(void* buffers[], void* clArg);
void iyokanCufheppHomOR(void* buffers[], void* clArg);
void iyokanCufheppHomNOR(void* buffers[], void* clArg);
void iyokanCufheppHomORNOT(void* buffers[], void* clArg);
void iyokanCufheppHomXOR(void* buffers[], void* clArg);
void iyokanCufheppHomXNOR(void* buffers[], void* clArg);
void iyokanCufheppHomMUX(void* buffers[], void* clArg);
void iyokanCufheppCMUXFFT(void* buffers[], void* clArg);
void iyokanCufheppCMUXFFTInPlaceTrue(void* buffers[], void* clArg);
void iyokanCufheppCMUXFFTInPlaceFalse(void* buffers[], void* clArg);
void iyokanCufheppCMUXFFTBatch(void* buffers[], void* clArg);
#endif

void runIyokanStarpuBinaryGate(IyokanBinaryGate gate, IyokanTLWE& output,
                               const IyokanTLWE& left,
                               const IyokanTLWE& right,
                               const TFHEpp::EvalKey& evalKey);
void runIyokanStarpuNot(IyokanTLWE& output, const IyokanTLWE& input);
void runIyokanStarpuMux(IyokanTLWE& output, const IyokanTLWE& select,
                        const IyokanTLWE& whenTrue,
                        const IyokanTLWE& whenFalse,
                        const TFHEpp::EvalKey& evalKey);

// RAM and ROM networks select packed TRLWE words with CMUXFFT.  These are
// separate from the level-0 gate path above because their operands live at
// TFHEpp level 1.
void runIyokanStarpuCMUXFFT(IyokanTRLWE& output,
                            const IyokanTRGSWFFT& select,
                            const IyokanTRLWE& whenTrue,
                            const IyokanTRLWE& whenFalse);
void runIyokanStarpuMuxWoSE(IyokanTRLWE& output, const IyokanTLWE& select,
                            const IyokanTLWE& whenTrue,
                            const IyokanTLWE& whenFalse,
                            const TFHEpp::EvalKey& evalKey);
// A RAM/ROM write refreshes every selected encrypted word through this
// bootstrap.  GPU Tangor execution makes it CUDA-only; the CPU implementation
// is retained solely for CPU-only evaluator runs.
void runIyokanStarpuRamGateBootstrap(IyokanTRLWE& output,
                                     const IyokanTLWE& input,
                                     const TFHEpp::EvalKey& evalKey);
std::shared_ptr<IyokanStarpuTask> runIyokanStarpuRamGateBootstrapBatch(
    const std::vector<IyokanTRLWE*>& outputs,
    const std::vector<IyokanTLWE>& inputs,
    const TFHEpp::EvalKey& evalKey);
void runIyokanStarpuCircuitBootstrapSubset(IyokanTRGSWFFT& output,
                                           const IyokanTLWE& input,
                                           const TFHEpp::EvalKey& evalKey);
void runIyokanStarpuCircuitBootstrapSubsetInv(IyokanTRGSWFFT& output,
                                              const IyokanTLWE& input,
                                              const TFHEpp::EvalKey& evalKey);
void runIyokanStarpuCircuitBootstrapSubsetWithInv(
    IyokanTRGSWFFT& outputNormal, IyokanTRGSWFFT& outputInverted,
    const IyokanTLWE& input, const TFHEpp::EvalKey& evalKey);

}  // namespace Tangor
