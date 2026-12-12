// Standalone verification and A100 benchmark for Tangor's CKKS-based
// multi-bit homomorphic RAM (Tangor::CkksHomomorphicRam + RNS32 & TUTTI).
//
// Usage:
//   test_tangor_ckks_ram [num_gpus: 1|2] [include_cpu: 0|1]
#include "tangor_ckks_ram.hpp"

#include <cereal/archives/portable_binary.hpp>

#ifdef USE_CUFHEPP
#include <cuda_runtime.h>
#include <include/bootstrap_gpu.cuh>
#include <include/cufhe_gpu.cuh>
#include <include/tfhepp_keygen.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using L0 = TFHEpp::lvl0param;
using L1 = TFHEpp::lvl1param;

double since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct MultiBitRequest {
    std::uint32_t addr;
    std::uint32_t wrenMask;
    std::uint32_t wdata;
};

TFHEpp::TLWE<L0> encLvl0(bool bit, const TFHEpp::SecretKey& sk)
{
    TFHEpp::TLWE<L0> ct{};
    TFHEpp::tlweSymEncrypt<L0>(ct, bit ? L0::μ : -L0::μ,
                               sk.key.getSubset<L0>());
    return ct;
}

bool decLvl0(const TFHEpp::TLWE<L0>& ct, const TFHEpp::SecretKey& sk)
{
    return TFHEpp::tlweSymDecrypt<L0>(ct, sk.key.getSubset<L0>());
}

bool decCell(const TFHEpp::TRLWE<L1>& cell, const TFHEpp::SecretKey& sk)
{
    return TFHEpp::trlweSymDecrypt<L1>(cell, sk.key.getSubset<L1>())[0] != 0;
}

int runCase(const std::string& label, std::size_t addrBits,
            std::size_t dataWidth, std::size_t wrenWidth,
            Tangor::CkksRamBackend backend, unsigned cudaDevices,
            const TFHEpp::SecretKey& sk, const TFHEpp::EvalKey& ek,
            Tangor::CkksRamBackend expectedBackend =
                Tangor::CkksRamBackend::Auto)
{
    const std::size_t cells = std::size_t{1} << addrBits;
    const std::size_t totalCells = dataWidth * cells;
    const std::size_t laneWidth = dataWidth / wrenWidth;
    const std::uint32_t dataMask =
        (dataWidth == 32) ? 0xffffffffu : ((1u << dataWidth) - 1u);

    std::vector<std::uint32_t> expected(cells);
    std::vector<TFHEpp::TRLWE<L1>> initMem(totalCells);
    for (std::size_t a = 0; a < cells; ++a) {
        const std::uint32_t val =
            static_cast<std::uint32_t>((a * 0x9e3779b1u + 0x1234567u)) &
            dataMask;
        expected[a] = val;
        for (std::size_t w = 0; w < dataWidth; ++w) {
            TFHEpp::Polynomial<L1> pmu{};
            pmu[0] = ((val >> w) & 1u) ? L1::μ : -L1::μ;
            TFHEpp::trlweSymEncrypt<L1>(initMem[w * cells + a], pmu,
                                        sk.key.getSubset<L1>());
        }
    }

    const std::uint32_t lastAddr = static_cast<std::uint32_t>(cells - 1);
    const std::uint32_t midAddr = static_cast<std::uint32_t>(cells / 2);
    const std::uint32_t fullWren = (1u << wrenWidth) - 1u;
    const std::uint32_t partialWren = (wrenWidth >= 2) ? 0x5u & fullWren : 1u;
    std::vector<MultiBitRequest> requests{
        {0, fullWren, 0xa5a55a5au & dataMask},
        {lastAddr, partialWren, 0xdeadbeefu & dataMask},
        {0, 0u, 0xffffffffu & dataMask},          // read-only (wren=0)
        {lastAddr, 0u, 0x00000000u},              // verify partial byte-enable
        {midAddr, fullWren, 0x13579bdfu & dataMask},
        {midAddr, 0u, 0x00000000u},               // read back midAddr
    };

    Tangor::CkksHomomorphicRam ram(addrBits, dataWidth, wrenWidth, backend,
                                   cudaDevices);
    if (expectedBackend != Tangor::CkksRamBackend::Auto &&
        ram.activeBackend() != expectedBackend) {
        std::cerr << "FAIL [" << label << "]: expected backend "
                  << Tangor::ckksRamBackendName(expectedBackend) << ", got "
                  << Tangor::ckksRamBackendName(ram.activeBackend()) << "\n";
        return 1;
    }
    ram.uploadAll(initMem.data());

    std::vector<TFHEpp::TRLWE<L1>> checkMem(totalCells);
    Tangor::CkksRamTimings sumTimings;
    double sumWall = 0.0;
    const std::size_t measured = requests.size() - 1;  // skip step 0 warmup

    for (std::size_t step = 0; step < requests.size(); ++step) {
        const auto& req = requests[step];
        std::vector<TFHEpp::TLWE<L0>> addrEnc(addrBits);
        for (std::size_t i = 0; i < addrBits; ++i)
            addrEnc[i] = encLvl0(((req.addr >> i) & 1u) != 0, sk);
        std::vector<TFHEpp::TLWE<L0>> wrenEnc(wrenWidth);
        for (std::size_t i = 0; i < wrenWidth; ++i)
            wrenEnc[i] = encLvl0(((req.wrenMask >> i) & 1u) != 0, sk);
        std::vector<TFHEpp::TLWE<L0>> wdataEnc(dataWidth);
        for (std::size_t w = 0; w < dataWidth; ++w)
            wdataEnc[w] = encLvl0(((req.wdata >> w) & 1u) != 0, sk);
        std::vector<TFHEpp::TLWE<L0>> rdataEnc(dataWidth);

        Tangor::CkksRamTimings stepTimings;
        const auto t0 = Clock::now();
        ram.read(addrEnc.data(), rdataEnc.data(), ek, &stepTimings);
        ram.writeAndRefresh(wrenEnc.data(), wdataEnc.data(), ek, &stepTimings);
        const double wallSec = since(t0);

        std::uint32_t gotRead = 0;
        for (std::size_t w = 0; w < dataWidth; ++w) {
            if (decLvl0(rdataEnc[w], sk)) gotRead |= (1u << w);
        }
        if (gotRead != expected[req.addr]) {
            std::cerr << "FAIL [" << label << "] step " << step
                      << ": read mismatch at addr " << req.addr << " expected=0x"
                      << std::hex << expected[req.addr] << " got=0x" << gotRead
                      << std::dec << "\n";
            return 1;
        }

        // Update expected word according to wren lanes
        std::uint32_t nextWord = expected[req.addr];
        for (std::size_t w = 0; w < dataWidth; ++w) {
            const std::size_t lane = w / laneWidth;
            if ((req.wrenMask >> lane) & 1u) {
                nextWord = (nextWord & ~(1u << w)) | (req.wdata & (1u << w));
            }
        }
        expected[req.addr] = nextWord;

        ram.downloadAll(checkMem.data());
        for (std::size_t a = 0; a < cells; ++a) {
            std::uint32_t cellWord = 0;
            for (std::size_t w = 0; w < dataWidth; ++w) {
                if (decCell(checkMem[w * cells + a], sk))
                    cellWord |= (1u << w);
            }
            if (cellWord != expected[a]) {
                std::cerr << "FAIL [" << label << "] step " << step
                          << ": memory mismatch at addr " << a << " expected=0x"
                          << std::hex << expected[a] << " got=0x" << cellWord
                          << std::dec << "\n";
                return 1;
            }
        }

        if (step > 0) {
            sumWall += wallSec;
            sumTimings.addressSeconds += stepTimings.addressSeconds;
            sumTimings.readSeconds += stepTimings.readSeconds;
            sumTimings.writeSeconds += stepTimings.writeSeconds;
            sumTimings.refreshSeconds += stepTimings.refreshSeconds;
        }
    }

    const double n = static_cast<double>(measured);
    std::cout << std::fixed << std::setprecision(2) << "  PASS [" << label
              << "] " << cells << "x" << dataWidth << " (wren=" << wrenWidth
              << ", backend=" << Tangor::ckksRamBackendName(ram.activeBackend())
              << "): mean " << (sumWall / n) * 1e3 << " ms"
              << " (addr " << (sumTimings.addressSeconds / n) * 1e3
              << ", read " << (sumTimings.readSeconds / n) * 1e3
              << ", write " << (sumTimings.writeSeconds / n) * 1e3
              << ", refresh " << (sumTimings.refreshSeconds / n) * 1e3
              << " ms)\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    unsigned numGpus = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 1;
    const bool includeCpu = argc > 2 ? (std::atoi(argv[2]) != 0) : false;

#ifdef USE_CUFHEPP
    int availGpus = 0;
    if (cudaGetDeviceCount(&availGpus) != cudaSuccess || availGpus <= 0) {
        numGpus = 0;
    }
    else {
        numGpus = std::min<unsigned>(numGpus, static_cast<unsigned>(availGpus));
    }
#else
    numGpus = 0;
#endif

    auto t0 = Clock::now();
    auto sk = std::make_unique<TFHEpp::SecretKey>();
    auto ek = std::make_unique<TFHEpp::EvalKey>();
#ifdef USE_CUFHEPP
    cufhe::EmplaceGateKeySwitchingKey<TFHEpp::lvl10param>(*ek, *sk);
#else
    ek->emplacesubiksk<TFHEpp::lvl10param>(*sk);
#endif
    ek->emplacebk<TFHEpp::lvl01param>(*sk);
    ek->emplacebkfft<TFHEpp::lvl01param>(*sk);
    ek->emplacebkfft<TFHEpp::lvl02param>(*sk);
    ek->emplacesubiksk<TFHEpp::lvl21param>(*sk);
    ek->emplacesubprivksk4cb<TFHEpp::lvl21param>(*sk);
    std::cout << "TFHE keygen: " << std::fixed << std::setprecision(2)
              << since(t0) << " s\n";

#ifdef USE_CUFHEPP
    if (numGpus > 0) {
        t0 = Clock::now();
        cufhe::SetGPUNum(static_cast<int>(numGpus));
        cufhe::Initialize(*ek);
        if (!cufhe::InitializeCircuitBootstrapping(*ek,
                                                   static_cast<int>(numGpus))) {
            std::cerr << "FAIL: InitializeCircuitBootstrapping failed\n";
            return 1;
        }
        std::cout << "GPU TFHE + CB init (" << numGpus
                  << " GPU): " << since(t0) << " s\n";
    }
#endif

    // Test TUTTI key generation + save + reload round-trip
    t0 = Clock::now();
    auto genKey = Tangor::generateTuttiRefreshKey(*sk, /*prepareCpu=*/false);
    const double keygenSec = since(t0);

    const std::string keyFile =
        (std::filesystem::temp_directory_path() / "tangor_test_tutti.key")
            .string();
    t0 = Clock::now();
    Tangor::saveTuttiRefreshKey(keyFile, genKey);
    const double saveSec = since(t0);
    const double sizeMiB =
        static_cast<double>(std::filesystem::file_size(keyFile)) /
        (1024.0 * 1024.0);

    t0 = Clock::now();
    auto loadedKey =
        Tangor::loadTuttiRefreshKey(keyFile, /*prepareCpu=*/false);
    const double loadSec = since(t0);
    std::filesystem::remove(keyFile);

    std::cout << "TUTTI keygen: " << keygenSec << " s, save: " << saveSec
              << " s (" << sizeMiB << " MiB), load: " << loadSec << " s\n";

    t0 = Clock::now();
    Tangor::initializeCkksRamTuttiKey(loadedKey, numGpus);
    std::cout << "TUTTI runtime upload (" << numGpus
              << " GPU): " << since(t0) << " s\n\n";

    int rc = 0;

#ifdef USE_CUFHEPP
    if (numGpus > 0) {
        // Test RNS32 secret key file loading + Auto backend selection
        const std::string skFile =
            (std::filesystem::temp_directory_path() / "tangor_test_rns32.sk")
                .string();
        {
            std::ofstream ofs(skFile, std::ios::binary | std::ios::trunc);
            cereal::PortableBinaryOutputArchive ar(ofs);
            ar(*sk);
        }
        t0 = Clock::now();
        if (!Tangor::initializeCkksRamRns32KeyFromFile(skFile, numGpus)) {
            std::cerr << "FAIL: initializeCkksRamRns32KeyFromFile returned false\n";
            std::filesystem::remove(skFile);
            return 1;
        }
        std::filesystem::remove(skFile);
        std::cout << "RNS32 key registered from file: " << since(t0) << " s\n\n";

        // Edge cases (A=0, A=1)
        rc |= runCase("GPU-RNS32 edge A=0", 0, 4, 1,
                      Tangor::CkksRamBackend::GpuRns32, numGpus, *sk, *ek);
        rc |= runCase("GPU-RNS32 edge A=1", 1, 4, 2,
                      Tangor::CkksRamBackend::GpuRns32, numGpus, *sk, *ek);
        rc |= runCase("GPU-TUTTI edge A=0", 0, 4, 1,
                      Tangor::CkksRamBackend::GpuTutti, numGpus, *sk, *ek);
        rc |= runCase("GPU-TUTTI edge A=1", 1, 4, 2,
                      Tangor::CkksRamBackend::GpuTutti, numGpus, *sk, *ek);

        // Smoke RAM (256 x 8 = 2048 cells)
        rc |= runCase("GPU-RNS32 256x8 (Auto)", 8, 8, 1,
                      Tangor::CkksRamBackend::Auto, numGpus, *sk, *ek,
                      Tangor::CkksRamBackend::GpuRns32);
        rc |= runCase("GPU-TUTTI 256x8", 8, 8, 1,
                      Tangor::CkksRamBackend::GpuTutti, numGpus, *sk, *ek);
        rc |= runCase("GPU-TFHE  256x8", 8, 8, 1,
                      Tangor::CkksRamBackend::GpuTfhe, numGpus, *sk, *ek);

        // Alexandrite / Chrysoberyl RAM (256 x 32, 4 byte-enable lanes = 8192 cells)
        rc |= runCase("GPU-RNS32 256x32 (Alexandrite)", 8, 32, 4,
                      Tangor::CkksRamBackend::GpuRns32, numGpus, *sk, *ek);
        rc |= runCase("GPU-TUTTI 256x32 (Alexandrite)", 8, 32, 4,
                      Tangor::CkksRamBackend::GpuTutti, numGpus, *sk, *ek);
        rc |= runCase("GPU-TFHE  256x32 (Alexandrite)", 8, 32, 4,
                      Tangor::CkksRamBackend::GpuTfhe, numGpus, *sk, *ek);

        // CAHP-Ruby / CAHP-Pearl RAM (512 x 16, 1 wren = 8192 cells)
        rc |= runCase("GPU-RNS32 512x16 (CAHP-Ruby)", 9, 16, 1,
                      Tangor::CkksRamBackend::GpuRns32, numGpus, *sk, *ek);
        rc |= runCase("GPU-TUTTI 512x16 (CAHP-Ruby)", 9, 16, 1,
                      Tangor::CkksRamBackend::GpuTutti, numGpus, *sk, *ek);
        rc |= runCase("GPU-TFHE  512x16 (CAHP-Ruby)", 9, 16, 1,
                      Tangor::CkksRamBackend::GpuTfhe, numGpus, *sk, *ek);

        // Large 16,384-cell RAM (512 x 32, 4 wren lanes -> 1 RNS32 pass on 1 GPU or 2x8192 on 2 GPUs)
        rc |= runCase("GPU-RNS32 512x32 (16384 cells)", 9, 32, 4,
                      Tangor::CkksRamBackend::GpuRns32, numGpus, *sk, *ek);

        // Multi-chunk + partial-tail RNS32 test (256 x 12 = 3072 cells with explicit 1024-slot batch)
        Tangor::initializeCkksRamRns32Key(*sk, numGpus, /*maxSlots=*/1024);
        rc |= runCase("GPU-RNS32 256x12 (multi-chunk 1024)", 8, 12, 3,
                      Tangor::CkksRamBackend::GpuRns32, numGpus, *sk, *ek);
    }
#endif

    if (includeCpu || numGpus == 0) {
        rc |= runCase("CPU-TUTTI 16x4", 4, 4, 2,
                      Tangor::CkksRamBackend::CpuTutti, 0, *sk, *ek);
        rc |= runCase("CPU-TFHE  16x4", 4, 4, 2,
                      Tangor::CkksRamBackend::CpuTfhe, 0, *sk, *ek);
    }

    Tangor::shutdownCkksRamRuntime();
#ifdef USE_CUFHEPP
    if (numGpus > 0) {
        cufhe::CleanUpCircuitBootstrapping();
        cufhe::CleanUp();
    }
#endif

    if (rc == 0) std::cout << "\nALL TANGOR CKKS RAM TESTS PASSED!\n";
    return rc;
}
