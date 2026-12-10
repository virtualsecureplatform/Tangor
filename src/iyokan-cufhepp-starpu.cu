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
    cufhe::InitializeCircuitBootstrapping(evalKey, deviceCount);
    cufheppInitialized = true;
    std::atexit(cleanupIyokanCufhepp);
    return true;
}

void cleanupIyokanCufhepp()
{
    if (!cufheppInitialized) return;
    cufhe::CleanUpCircuitBootstrapping();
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

void iyokanCufheppCMUXFFT(void*[], void*)
{
    std::cerr << "Tangor experimental CUDA CMUX FFT is unavailable with this "
                 "cuFHEpp revision; use the default CPU CMUX path."
              << std::endl;
    std::abort();
}

void iyokanCufheppCMUXFFTInPlaceTrue(void*[], void*)
{
    std::cerr << "Tangor experimental CUDA CMUX FFT is unavailable with this "
                 "cuFHEpp revision; use the default CPU CMUX path."
              << std::endl;
    std::abort();
}

void iyokanCufheppCMUXFFTInPlaceFalse(void*[], void*)
{
    std::cerr << "Tangor experimental CUDA CMUX FFT is unavailable with this "
                 "cuFHEpp revision; use the default CPU CMUX path."
              << std::endl;
    std::abort();
}

void iyokanCufheppCMUXFFTBatch(void*[], void*)
{
    std::cerr << "Tangor experimental CUDA CMUX FFT batch is unavailable with "
                 "this cuFHEpp revision; use the default CPU CMUX path."
              << std::endl;
    std::abort();
}

}  // namespace Tangor
