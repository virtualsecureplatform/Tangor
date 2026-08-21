#include "int128_make_signed_fix.hpp"
#include "iyokan-starpu-codelets.hpp"

#include <cuda_runtime.h>
#include <starpu.h>
#include <starpu_cuda.h>

#include <include/cufhe_gpu.cuh>

#include <cstdlib>
#include <iostream>
#include <vector>

namespace Tangor {
namespace {

using IksP = TFHEpp::lvl10param;
using BrP = TFHEpp::lvl01param;
using GateP = TFHEpp::lvl0param;

bool cufheppInitialized = false;

int currentCudaDevice()
{
    // StarPU enters a CUDA codelet with its worker device current.  cuFHEpp
    // indexes its per-device key material by CUDA ordinal, so use that
    // authoritative ordinal rather than StarPU's topology/device label.
    int deviceId = 0;
    if (cudaGetDevice(&deviceId) != cudaSuccess)
        return 0;
    return deviceId;
}

GateP::T* gatePointer(void* buffer)
{
    return reinterpret_cast<GateP::T*>(STARPU_VECTOR_GET_PTR(buffer));
}

struct CMUXBatchArguments {
    unsigned count;
    struct Operation {
        unsigned output;
        unsigned select;
        unsigned whenTrue;
        unsigned whenFalse;
    } operations[1];
};

struct DevicePointerStorage {
    size_t capacity = 0;
    TFHEpp::lvl1param::T** outputs = nullptr;
    const double** selectors = nullptr;
    TFHEpp::lvl1param::T** whenTrue = nullptr;
    TFHEpp::lvl1param::T** whenFalse = nullptr;
};

thread_local DevicePointerStorage cmuxPointerStorage;

void ensureCMUXPointerStorage(size_t count)
{
    if (cmuxPointerStorage.capacity >= count) return;
    cudaFree(cmuxPointerStorage.outputs);
    cudaFree(cmuxPointerStorage.selectors);
    cudaFree(cmuxPointerStorage.whenTrue);
    cudaFree(cmuxPointerStorage.whenFalse);
    cudaMalloc(&cmuxPointerStorage.outputs, count * sizeof(*cmuxPointerStorage.outputs));
    cudaMalloc(&cmuxPointerStorage.selectors, count * sizeof(*cmuxPointerStorage.selectors));
    cudaMalloc(&cmuxPointerStorage.whenTrue, count * sizeof(*cmuxPointerStorage.whenTrue));
    cudaMalloc(&cmuxPointerStorage.whenFalse, count * sizeof(*cmuxPointerStorage.whenFalse));
    cmuxPointerStorage.capacity = count;
}

void synchronizeExperimentalCMUX(cudaStream_t stream)
{
    const char* const synchronous =
        std::getenv("TANGOR_EXPERIMENTAL_CUDA_CMUX_SYNCHRONOUS");
    if (synchronous == nullptr || synchronous[0] != '1' ||
        synchronous[1] != '\0')
        return;
    const cudaError_t status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) {
        std::cerr << "Tangor CUDA CMUX synchronization failed: "
                  << cudaGetErrorString(status) << std::endl;
        std::abort();
    }
}

template <auto Bootstrap>
void runBinaryBootstrap(void* buffers[], void*)
{
    Bootstrap(gatePointer(buffers[0]), gatePointer(buffers[1]),
              gatePointer(buffers[2]), starpu_cuda_get_local_stream(),
              currentCudaDevice());
}

}  // namespace

bool initializeIyokanCufhepp(const TFHEpp::EvalKey& evalKey)
{
    if (cufheppInitialized) return true;

    const unsigned cudaWorkers = starpu_cuda_worker_get_count();
    if (cudaWorkers == 0) return false;

    int deviceCount = 0;
    const cudaError_t status = cudaGetDeviceCount(&deviceCount);
    if (status != cudaSuccess || deviceCount == 0) {
        std::cerr << "Tangor KVSP CUDA offload disabled: no CUDA device is "
                     "available"
                  << std::endl;
        return false;
    }

    cufhe::SetGPUNum(deviceCount);
    cufhe::Initialize(evalKey);
    cufheppInitialized = true;
    std::atexit(cleanupIyokanCufhepp);
    return true;
}

void cleanupIyokanCufhepp()
{
    if (!cufheppInitialized) return;
    cufhe::CleanUp();
    cufheppInitialized = false;
}

void iyokanCufheppHomAND(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::AndBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomNAND(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::NandBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomANDNOT(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::AndYNBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomOR(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::OrBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomNOR(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::NorBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomORNOT(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::OrYNBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomXOR(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::XorBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomXNOR(void* buffers[], void* clArg)
{
    runBinaryBootstrap<
        cufhe::XnorBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>>(buffers, clArg);
}

void iyokanCufheppHomMUX(void* buffers[], void*)
{
    cufhe::MuxBootstrap<BrP, TFHEpp::lvl1param::μ, IksP>(
        gatePointer(buffers[0]), gatePointer(buffers[1]),
        gatePointer(buffers[2]), gatePointer(buffers[3]),
        starpu_cuda_get_local_stream(), currentCudaDevice());
}

void iyokanCufheppCMUXFFT(void* buffers[], void*)
{
    auto* output = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto* select = reinterpret_cast<const double*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    auto* whenTrue = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    auto* whenFalse = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[3]));
    cufhe::CMUXTFHEppFFTkernel(
        output, select, whenTrue, whenFalse, starpu_cuda_get_local_stream(),
        currentCudaDevice());
    synchronizeExperimentalCMUX(starpu_cuda_get_local_stream());
}

void iyokanCufheppCMUXFFTInPlaceTrue(void* buffers[], void*)
{
    auto* output = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto* select = reinterpret_cast<const double*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    auto* whenFalse = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    cufhe::CMUXTFHEppFFTkernel(
        output, select, output, whenFalse, starpu_cuda_get_local_stream(),
        currentCudaDevice());
    synchronizeExperimentalCMUX(starpu_cuda_get_local_stream());
}

void iyokanCufheppCMUXFFTInPlaceFalse(void* buffers[], void*)
{
    auto* output = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[0]));
    const auto* select = reinterpret_cast<const double*>(
        STARPU_VARIABLE_GET_PTR(buffers[1]));
    auto* whenTrue = reinterpret_cast<TFHEpp::lvl1param::T*>(
        STARPU_VARIABLE_GET_PTR(buffers[2]));
    cufhe::CMUXTFHEppFFTkernel(
        output, select, whenTrue, output, starpu_cuda_get_local_stream(),
        currentCudaDevice());
    synchronizeExperimentalCMUX(starpu_cuda_get_local_stream());
}

void iyokanCufheppCMUXFFTBatch(void* buffers[], void* clArg)
{
    const auto& args = *static_cast<const CMUXBatchArguments*>(clArg);
    std::vector<TFHEpp::lvl1param::T*> outputs(args.count);
    std::vector<const double*> selectors(args.count);
    std::vector<TFHEpp::lvl1param::T*> whenTrue(args.count);
    std::vector<TFHEpp::lvl1param::T*> whenFalse(args.count);
    for (unsigned i = 0; i < args.count; ++i) {
        const auto& op = args.operations[i];
        outputs[i] = reinterpret_cast<TFHEpp::lvl1param::T*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.output]));
        selectors[i] = reinterpret_cast<const double*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.select]));
        whenTrue[i] = reinterpret_cast<TFHEpp::lvl1param::T*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.whenTrue]));
        whenFalse[i] = reinterpret_cast<TFHEpp::lvl1param::T*>(
            STARPU_VARIABLE_GET_PTR(buffers[op.whenFalse]));
    }
    ensureCMUXPointerStorage(args.count);
    const cudaStream_t stream = starpu_cuda_get_local_stream();
    cudaMemcpyAsync(cmuxPointerStorage.outputs, outputs.data(),
                    args.count * sizeof(*cmuxPointerStorage.outputs),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(cmuxPointerStorage.selectors, selectors.data(),
                    args.count * sizeof(*cmuxPointerStorage.selectors),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(cmuxPointerStorage.whenTrue, whenTrue.data(),
                    args.count * sizeof(*cmuxPointerStorage.whenTrue),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(cmuxPointerStorage.whenFalse, whenFalse.data(),
                    args.count * sizeof(*cmuxPointerStorage.whenFalse),
                    cudaMemcpyHostToDevice, stream);
    cufhe::CMUXTFHEppFFTBatchKernel(
        cmuxPointerStorage.outputs, cmuxPointerStorage.selectors,
        cmuxPointerStorage.whenTrue, cmuxPointerStorage.whenFalse, args.count,
        stream, currentCudaDevice());
    synchronizeExperimentalCMUX(stream);
}

}  // namespace Tangor
