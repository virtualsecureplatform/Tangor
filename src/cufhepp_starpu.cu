#include <cuda_runtime.h>
#include <starpu.h>
#include <starpu_cuda.h>

#include <include/bootstrap_gpu.cuh>
#include <include/cufhe_gpu.cuh>
#include <tfhe/gate.hpp>
#include "yosys-json-parser.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace Tangor {
namespace {

using IksP = TFHEpp::lvl10param;
using BrP = TFHEpp::lvl01param;
using P = TFHEpp::lvl1param;

bool cufhepp_initialized = false;
int cufhepp_device_count = 0;
int cufhepp_sm_count = 108;
std::vector<std::vector<bool>> cufhepp_can_peer;

int current_cuda_device()
{
    const int worker_id = starpu_worker_get_id();
    const int device_id = starpu_worker_get_devid(worker_id);
    return device_id < 0 ? 0 : device_id;
}

typename P::T *tlwe_ptr(void *buffer)
{
    return reinterpret_cast<typename P::T *>(STARPU_VECTOR_GET_PTR(buffer));
}

const typename P::T *const_tlwe_ptr(void *buffer)
{
    return reinterpret_cast<const typename P::T *>(STARPU_VECTOR_GET_PTR(buffer));
}

template <typename Bootstrap>
void hom2_wrap(void *buffers[], void *cl_arg, Bootstrap bootstrap)
{
    (void)cl_arg;
    bootstrap(tlwe_ptr(buffers[0]), const_tlwe_ptr(buffers[1]),
              const_tlwe_ptr(buffers[2]), starpu_cuda_get_local_stream(),
              current_cuda_device());
}

__global__ void gatherTlweKernel(
    typename P::T* dst, const typename P::T* src,
    const uint32_t* indices, uint32_t count, size_t stride)
{
    const uint32_t idx = blockIdx.x;
    if (idx >= count) return;
    const uint32_t wire = indices[idx];
    typename P::T* out = dst + size_t(idx) * stride;
    const typename P::T* in = src + size_t(wire) * stride;
    for (uint32_t i = threadIdx.x; i < stride; i += blockDim.x)
        out[i] = in[i];
}

__global__ void scatterTlweKernel(
    typename P::T* dst, const typename P::T* src,
    const uint32_t* indices, uint32_t count, size_t stride)
{
    const uint32_t idx = blockIdx.x;
    if (idx >= count) return;
    const uint32_t wire = indices[idx];
    typename P::T* out = dst + size_t(wire) * stride;
    const typename P::T* in = src + size_t(idx) * stride;
    for (uint32_t i = threadIdx.x; i < stride; i += blockDim.x)
        out[i] = in[i];
}

bool parseGateKind(const std::string& name, cufhe::GateOpKind& kind)
{
    if (name == "AND") { kind = cufhe::GateOpKind::AND; return true; }
    if (name == "NAND") { kind = cufhe::GateOpKind::NAND; return true; }
    if (name == "ANDYN") { kind = cufhe::GateOpKind::ANDYN; return true; }
    if (name == "ANDNY") { kind = cufhe::GateOpKind::ANDNY; return true; }
    if (name == "OR") { kind = cufhe::GateOpKind::OR; return true; }
    if (name == "NOR") { kind = cufhe::GateOpKind::NOR; return true; }
    if (name == "ORYN") { kind = cufhe::GateOpKind::ORYN; return true; }
    if (name == "ORNY") { kind = cufhe::GateOpKind::ORNY; return true; }
    if (name == "XOR") { kind = cufhe::GateOpKind::XOR; return true; }
    if (name == "XNOR") { kind = cufhe::GateOpKind::XNOR; return true; }
    if (name == "MUX") { kind = cufhe::GateOpKind::MUX; return true; }
    if (name == "NMUX") { kind = cufhe::GateOpKind::NMUX; return true; }
    return false;
}

// Fold input inversions (NOT gates) directly into binary GateOpKind at zero cost.
cufhe::GateOpKind foldBinaryNot(cufhe::GateOpKind kind, bool inv0, bool inv1)
{
    using K = cufhe::GateOpKind;
    if (!inv0 && !inv1) return kind;
    switch (kind) {
    case K::AND:   return inv0 ? (inv1 ? K::NOR   : K::ANDNY) : K::ANDYN;
    case K::NAND:  return inv0 ? (inv1 ? K::OR    : K::ORYN)  : K::ORNY;
    case K::ANDYN: return inv0 ? (inv1 ? K::ANDNY : K::NOR)   : K::AND;
    case K::ANDNY: return inv0 ? (inv1 ? K::ANDYN : K::AND)   : K::NOR;
    case K::OR:    return inv0 ? (inv1 ? K::NAND  : K::ORNY)  : K::ORYN;
    case K::NOR:   return inv0 ? (inv1 ? K::AND   : K::ANDYN) : K::ANDNY;
    case K::ORYN:  return inv0 ? (inv1 ? K::ORNY  : K::NAND)  : K::OR;
    case K::ORNY:  return inv0 ? (inv1 ? K::ORYN  : K::OR)    : K::NAND;
    case K::XOR:   return (inv0 != inv1) ? K::XNOR : K::XOR;
    case K::XNOR:  return (inv0 != inv1) ? K::XOR  : K::XNOR;
    default:       return kind;
    }
}

}  // namespace

bool CufheppInitialize(const TFHEpp::EvalKey& ek)
{
    const unsigned cuda_workers = starpu_cuda_worker_get_count();
    if (cuda_workers == 0) return false;

    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count == 0) {
        std::cerr << "cuFHEpp disabled: no CUDA device is available"
                  << std::endl;
        return false;
    }

    cufhe::SetGPUNum(device_count);
    cufhe::Initialize(ek);
    cufhepp_device_count = device_count;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.multiProcessorCount > 0)
        cufhepp_sm_count = prop.multiProcessorCount;
    cufhepp_can_peer.assign(device_count, std::vector<bool>(device_count, false));
    for (int g = 0; g < device_count; ++g) {
        cudaSetDevice(g);
        for (int p = 0; p < device_count; ++p) {
            if (p == g) continue;
            int access = 0;
            if (cudaDeviceCanAccessPeer(&access, g, p) == cudaSuccess && access) {
                cudaError_t err = cudaDeviceEnablePeerAccess(p, 0);
                if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                    cufhepp_can_peer[g][p] = true;
                }
            }
        }
    }
    cudaSetDevice(0);
    cufhepp_initialized = true;
    return true;
}

void CufheppCleanUp()
{
    if (!cufhepp_initialized) return;
    cufhe::CleanUp();
    cufhepp_can_peer.clear();
    cufhepp_device_count = 0;
    cufhepp_initialized = false;
}

void CufheppEvaluateCircuit(const YosysJSONparser::ParsedBC& netlist,
                            std::vector<TFHEpp::TLWE<P>>& cipherin,
                            std::vector<TFHEpp::TLWE<P>>& cipherout)
{
    using T = typename P::T;
    constexpr size_t stride = P::k * P::n + 1;
    const int availGpus = std::max(1, cufhepp_device_count);
    // Split a wave across multiple A100 GPUs only when it exceeds one 8-CTA
    // cooperative wave on GPU 0 (13 blind rotations on 108-SM A100).
    const size_t splitThresholdBR = static_cast<size_t>(std::max(1, cufhepp_sm_count / 8));

    // 1. Assign dense wire indices to every unique bit ID in the netlist.
    std::unordered_map<uint, uint32_t> bitToWire;
    auto getWire = [&](uint bit) -> uint32_t {
        auto [it, inserted] = bitToWire.emplace(bit, static_cast<uint32_t>(bitToWire.size()));
        return it->second;
    };

    std::vector<uint32_t> inputWires(netlist.input_vector.size());
    for (size_t i = 0; i < netlist.input_vector.size(); ++i)
        inputWires[i] = getWire(netlist.input_vector[i]);

    std::vector<uint32_t> dffQWires(netlist.DFF_Q_vector.size());
    for (size_t i = 0; i < netlist.DFF_Q_vector.size(); ++i)
        dffQWires[i] = getWire(netlist.DFF_Q_vector[i]);
    for (uint bit : netlist.DFF_D_vector) getWire(bit);
    for (uint bit : netlist.wire_vector) getWire(bit);

    std::vector<uint32_t> outputWires(netlist.output_vector.size());
    for (size_t i = 0; i < netlist.output_vector.size(); ++i)
        outputWires[i] = getWire(netlist.output_vector[i]);

    struct ParsedGate {
        bool isNot = false;
        cufhe::GateOpKind kind = cufhe::GateOpKind::NAND;
        uint32_t out = 0;
        uint32_t in0 = 0;
        uint32_t in1 = 0;
        uint32_t in2 = 0;
        uint32_t numIn = 0;
    };

    const size_t numGates = netlist.gate_vector.size();
    std::vector<ParsedGate> gates(numGates);
    for (size_t i = 0; i < numGates; ++i) {
        const auto& g = netlist.gate_vector[i];
        ParsedGate pg;
        pg.out = getWire(g.out[0]);
        if (g.name == "NOT") {
            pg.isNot = true;
            pg.in0 = getWire(g.in[0]);
            pg.numIn = 1;
        } else {
            if (!parseGateKind(g.name, pg.kind))
                throw std::runtime_error("Unsupported Tangor GPU gate: " + g.name);
            if (pg.kind == cufhe::GateOpKind::MUX || pg.kind == cufhe::GateOpKind::NMUX) {
                // Yosys MUX: in[0]=A (whenFalse), in[1]=B (whenTrue), in[2]=S (select).
                pg.in0 = getWire(g.in[2]);
                pg.in1 = getWire(g.in[1]);
                pg.in2 = getWire(g.in[0]);
                pg.numIn = 3;
            } else {
                pg.in0 = getWire(g.in[0]);
                pg.in1 = getWire(g.in[1]);
                pg.numIn = 2;
            }
        }
        gates[i] = pg;
    }
    const uint32_t numWires = static_cast<uint32_t>(bitToWire.size());
    cipherout.resize(netlist.output_vector.size());

    // 1b. Collapse NOT chains and fold NOTs directly into consumer gate kinds.
    std::vector<int> rawProducer(numWires, -1);
    for (size_t i = 0; i < numGates; ++i)
        rawProducer[gates[i].out] = static_cast<int>(i);

    std::vector<uint32_t> wireRoot(numWires);
    std::vector<uint8_t> wireInv(numWires, 0);
    std::vector<uint8_t> wireResolved(numWires, 0);
    std::function<void(uint32_t)> resolveNot = [&](uint32_t w) {
        if (wireResolved[w]) return;
        wireResolved[w] = 1;
        const int prod = rawProducer[w];
        if (prod >= 0 && gates[prod].isNot) {
            const uint32_t src = gates[prod].in0;
            resolveNot(src);
            wireRoot[w] = wireRoot[src];
            wireInv[w] = wireInv[src] ^ 1u;
        } else {
            wireRoot[w] = w;
            wireInv[w] = 0;
        }
    };
    for (uint32_t w = 0; w < numWires; ++w) resolveNot(w);

    std::vector<uint8_t> keepNotWire(numWires, 0);
    for (uint32_t& w : outputWires) {
        if (wireInv[w])
            keepNotWire[w] = 1;
        else
            w = wireRoot[w];
    }

    std::vector<ParsedGate> optGates;
    optGates.reserve(numGates);
    for (size_t i = 0; i < numGates; ++i) {
        ParsedGate pg = gates[i];
        if (pg.isNot) continue;
        if (pg.kind == cufhe::GateOpKind::MUX || pg.kind == cufhe::GateOpKind::NMUX) {
            uint32_t s = pg.in0, t = pg.in1, f = pg.in2;
            const bool invS = wireInv[s] != 0;
            pg.in0 = wireRoot[s];
            if (invS) std::swap(t, f);
            const bool invT = wireInv[t] != 0;
            const bool invF = wireInv[f] != 0;
            if (invT && invF) {
                pg.kind = (pg.kind == cufhe::GateOpKind::MUX)
                    ? cufhe::GateOpKind::NMUX : cufhe::GateOpKind::MUX;
                pg.in1 = wireRoot[t];
                pg.in2 = wireRoot[f];
            } else {
                if (invT) { keepNotWire[t] = 1; pg.in1 = t; } else { pg.in1 = wireRoot[t]; }
                if (invF) { keepNotWire[f] = 1; pg.in2 = f; } else { pg.in2 = wireRoot[f]; }
            }
        } else {
            const bool inv0 = wireInv[pg.in0] != 0;
            const bool inv1 = wireInv[pg.in1] != 0;
            pg.kind = foldBinaryNot(pg.kind, inv0, inv1);
            pg.in0 = wireRoot[pg.in0];
            pg.in1 = wireRoot[pg.in1];
        }
        optGates.push_back(pg);
    }
    // Materialize only the remaining NOTs directly from their collapsed root wire.
    for (uint32_t w = 0; w < numWires; ++w) {
        if (!keepNotWire[w]) continue;
        ParsedGate notGate;
        notGate.isNot = true;
        notGate.out = w;
        notGate.in0 = wireRoot[w];
        notGate.numIn = 1;
        optGates.push_back(notGate);
    }
    gates.swap(optGates);
    const size_t optNumGates = gates.size();

    // 2. Topological bootstrapping-depth levelization (NOT has 0 BR depth).
    std::vector<int> wireProducer(numWires, -1);
    for (size_t i = 0; i < optNumGates; ++i)
        wireProducer[gates[i].out] = static_cast<int>(i);

    std::vector<int> gateBootLevel(optNumGates, -1);
    std::vector<int> gateNotDepth(optNumGates, 0);
    std::vector<uint8_t> visited(optNumGates, 0);

    std::function<void(size_t)> computeLevel = [&](size_t gi) {
        if (visited[gi] == 2) return;
        visited[gi] = 1;
        const auto& pg = gates[gi];
        int maxBoot = 0;
        int maxNot = 0;
        const uint32_t ins[3] = {pg.in0, pg.in1, pg.in2};
        for (uint32_t k = 0; k < pg.numIn; ++k) {
            const int prod = wireProducer[ins[k]];
            if (prod < 0) continue;
            if (visited[prod] == 0) computeLevel(static_cast<size_t>(prod));
            const int pBoot = gateBootLevel[prod] + (gates[prod].isNot ? 0 : 1);
            if (pBoot > maxBoot) {
                maxBoot = pBoot;
                maxNot = gates[prod].isNot ? (gateNotDepth[prod] + 1) : 0;
            } else if (pBoot == maxBoot && gates[prod].isNot) {
                maxNot = std::max(maxNot, gateNotDepth[prod] + 1);
            }
        }
        gateBootLevel[gi] = maxBoot;
        gateNotDepth[gi] = pg.isNot ? maxNot : 0;
        visited[gi] = 2;
    };
    for (size_t i = 0; i < optNumGates; ++i)
        if (visited[i] == 0) computeLevel(i);

    int maxLevel = 0;
    for (size_t i = 0; i < optNumGates; ++i) {
        const int lv = gateBootLevel[i] + (gates[i].isNot ? 0 : 1);
        if (lv > maxLevel) maxLevel = lv;
    }

    // Group NOT sub-waves and bootstrapped waves per bootstrapping level.
    std::vector<std::vector<std::vector<cufhe::IndexedNotOp>>> notSubWaves(maxLevel + 1);
    std::vector<std::vector<cufhe::IndexedGateOp>> bootBinaryWaves(maxLevel);
    std::vector<std::vector<cufhe::IndexedGateOp>> bootMuxWaves(maxLevel);

    bool hasWideWave = false;
    for (size_t i = 0; i < optNumGates; ++i) {
        const auto& pg = gates[i];
        const int lv = gateBootLevel[i];
        if (pg.isNot) {
            auto& subs = notSubWaves[lv];
            if (static_cast<int>(subs.size()) <= gateNotDepth[i])
                subs.resize(gateNotDepth[i] + 1);
            subs[gateNotDepth[i]].push_back({pg.out, pg.in0});
        } else {
            cufhe::IndexedGateOp op{
                pg.out, pg.in0, pg.in1, pg.in2,
                static_cast<uint8_t>(pg.kind), {0, 0, 0}};
            if (pg.kind == cufhe::GateOpKind::MUX || pg.kind == cufhe::GateOpKind::NMUX)
                bootMuxWaves[lv].push_back(op);
            else
                bootBinaryWaves[lv].push_back(op);
        }
    }
    for (int lv = 0; lv < maxLevel; ++lv) {
        const size_t totalBR = bootBinaryWaves[lv].size() + 2 * bootMuxWaves[lv].size();
        if (totalBR > splitThresholdBR) {
            hasWideWave = true;
            break;
        }
    }
    const int ngpus = (availGpus >= 2 && hasWideWave) ? availGpus : 1;

    // 3. Build static flattened GPU execution plan (pre-uploaded once before execution).
    struct Slice {
        size_t offset = 0;
        uint32_t count = 0;
    };
    struct GateSlice {
        size_t offset = 0;
        uint32_t numBin = 0;
        uint32_t numMux = 0;
    };
    struct PeerSyncStep {
        int src = 0;
        uint32_t count = 0;
        size_t srcIdxOffset = 0;
        std::vector<size_t> dstIdxOffset;  // indexed by dst GPU
    };
    struct LevelPlan {
        bool wide = false;
        std::vector<PeerSyncStep> preSync;  // flush GPU-0 dirty wires before a wide level
        std::vector<std::vector<Slice>> notSlices;  // [sub][gpu]
        std::vector<GateSlice> gateSlices;          // [gpu]
        std::vector<PeerSyncStep> postSync;         // cross-GPU sync after a wide level
    };

    std::vector<std::vector<cufhe::IndexedGateOp>> flatOps(ngpus);
    std::vector<std::vector<cufhe::IndexedNotOp>> flatNotOps(ngpus);
    std::vector<std::vector<uint32_t>> flatIdx(ngpus);
    std::vector<size_t> maxXferCount(ngpus, 0);

    std::vector<uint8_t> gpu0DirtyMark(numWires, 0);
    std::vector<uint32_t> gpu0DirtyWires;
    std::vector<LevelPlan> plan(maxLevel + 1);

    auto appendIdx = [&](int g, const std::vector<uint32_t>& wires) -> size_t {
        const size_t off = flatIdx[g].size();
        flatIdx[g].insert(flatIdx[g].end(), wires.begin(), wires.end());
        if (wires.size() > maxXferCount[g]) maxXferCount[g] = wires.size();
        return off;
    };

    // Precompute which GPUs ever read each wire (enables selective P2P sync).
    std::vector<uint32_t> wireReadMask(numWires, 0u);
    for (uint32_t w : outputWires) wireReadMask[w] |= 1u;
    for (int lv = 0; lv <= maxLevel; ++lv) {
        const bool hasGates = lv < maxLevel &&
            (!bootBinaryWaves[lv].empty() || !bootMuxWaves[lv].empty());
        const size_t totalBR = hasGates
            ? (bootBinaryWaves[lv].size() + 2 * bootMuxWaves[lv].size())
            : 0;
        const bool wide = (ngpus >= 2 && totalBR > splitThresholdBR);
        const uint32_t notMask = wide ? ((1u << ngpus) - 1u) : 1u;
        for (const auto& sub : notSubWaves[lv])
            for (const auto& op : sub) wireReadMask[op.in_idx] |= notMask;
        if (!hasGates) continue;
        const auto& bins = bootBinaryWaves[lv];
        const auto& muxs = bootMuxWaves[lv];
        const int activeGpus = wide ? ngpus : 1;
        for (int g = 0; g < activeGpus; ++g) {
            const uint32_t bit = 1u << g;
            const size_t bStart = (bins.size() * g) / activeGpus;
            const size_t bEnd = (bins.size() * (g + 1)) / activeGpus;
            const size_t mStart = (muxs.size() * g) / activeGpus;
            const size_t mEnd = (muxs.size() * (g + 1)) / activeGpus;
            for (size_t i = bStart; i < bEnd; ++i) {
                wireReadMask[bins[i].in0_idx] |= bit;
                wireReadMask[bins[i].in1_idx] |= bit;
            }
            for (size_t i = mStart; i < mEnd; ++i) {
                wireReadMask[muxs[i].in0_idx] |= bit;
                wireReadMask[muxs[i].in1_idx] |= bit;
                wireReadMask[muxs[i].in2_idx] |= bit;
            }
        }
    }

    for (int lv = 0; lv <= maxLevel; ++lv) {
        auto& lp = plan[lv];
        const bool hasGates = lv < maxLevel &&
            (!bootBinaryWaves[lv].empty() || !bootMuxWaves[lv].empty());
        const size_t totalBR = hasGates
            ? (bootBinaryWaves[lv].size() + 2 * bootMuxWaves[lv].size())
            : 0;
        lp.wide = (ngpus >= 2 && totalBR > splitThresholdBR);

        // Before entering a wide level, flush only GPU-0 dirty wires actually read by peers.
        if (lp.wide && !gpu0DirtyWires.empty()) {
            std::vector<uint32_t> needed;
            needed.reserve(gpu0DirtyWires.size());
            for (uint32_t w : gpu0DirtyWires) {
                if ((wireReadMask[w] & ~1u) != 0u) needed.push_back(w);
                gpu0DirtyMark[w] = 0;
            }
            gpu0DirtyWires.clear();
            if (!needed.empty()) {
                PeerSyncStep step;
                step.src = 0;
                step.count = static_cast<uint32_t>(needed.size());
                step.srcIdxOffset = appendIdx(0, needed);
                step.dstIdxOffset.assign(ngpus, 0);
                for (int dst = 1; dst < ngpus; ++dst)
                    step.dstIdxOffset[dst] = appendIdx(dst, needed);
                lp.preSync.push_back(std::move(step));
            }
        }

        // NOT sub-waves: run on all GPUs if wide (keeps all GPUs identical), else GPU 0 only.
        const int notGpus = lp.wide ? ngpus : 1;
        lp.notSlices.resize(notSubWaves[lv].size());
        for (size_t s = 0; s < notSubWaves[lv].size(); ++s) {
            const auto& sub = notSubWaves[lv][s];
            lp.notSlices[s].resize(ngpus);
            if (sub.empty()) continue;
            for (int g = 0; g < notGpus; ++g) {
                const size_t off = flatNotOps[g].size();
                flatNotOps[g].insert(flatNotOps[g].end(), sub.begin(), sub.end());
                lp.notSlices[s][g] = {off, static_cast<uint32_t>(sub.size())};
            }
            if (!lp.wide && ngpus >= 2) {
                for (const auto& op : sub) {
                    if (!gpu0DirtyMark[op.out_idx]) {
                        gpu0DirtyMark[op.out_idx] = 1;
                        gpu0DirtyWires.push_back(op.out_idx);
                    }
                }
            }
        }

        if (!hasGates) continue;
        const auto& bins = bootBinaryWaves[lv];
        const auto& muxs = bootMuxWaves[lv];
        const int activeGpus = lp.wide ? ngpus : 1;
        lp.gateSlices.resize(ngpus);

        for (int g = 0; g < activeGpus; ++g) {
            const size_t bStart = (bins.size() * g) / activeGpus;
            const size_t bEnd = (bins.size() * (g + 1)) / activeGpus;
            const size_t mStart = (muxs.size() * g) / activeGpus;
            const size_t mEnd = (muxs.size() * (g + 1)) / activeGpus;
            const uint32_t nb = static_cast<uint32_t>(bEnd - bStart);
            const uint32_t nm = static_cast<uint32_t>(mEnd - mStart);
            const size_t off = flatOps[g].size();
            for (size_t i = bStart; i < bEnd; ++i) flatOps[g].push_back(bins[i]);
            for (size_t i = mStart; i < mEnd; ++i) flatOps[g].push_back(muxs[i]);
            lp.gateSlices[g] = {off, nb, nm};

            if (lp.wide) {
                const uint32_t peerMask = ~(1u << g);
                std::vector<uint32_t> outs;
                outs.reserve(nb + nm);
                for (size_t i = bStart; i < bEnd; ++i)
                    if ((wireReadMask[bins[i].out_idx] & peerMask) != 0u)
                        outs.push_back(bins[i].out_idx);
                for (size_t i = mStart; i < mEnd; ++i)
                    if ((wireReadMask[muxs[i].out_idx] & peerMask) != 0u)
                        outs.push_back(muxs[i].out_idx);
                if (!outs.empty()) {
                    PeerSyncStep step;
                    step.src = g;
                    step.count = static_cast<uint32_t>(outs.size());
                    step.srcIdxOffset = appendIdx(g, outs);
                    step.dstIdxOffset.assign(ngpus, 0);
                    for (int dst = 0; dst < ngpus; ++dst) {
                        if (dst == g) continue;
                        step.dstIdxOffset[dst] = appendIdx(dst, outs);
                    }
                    lp.postSync.push_back(std::move(step));
                }
            } else if (ngpus >= 2) {
                for (size_t i = bStart; i < bEnd; ++i) {
                    const uint32_t w = bins[i].out_idx;
                    if (!gpu0DirtyMark[w]) { gpu0DirtyMark[w] = 1; gpu0DirtyWires.push_back(w); }
                }
                for (size_t i = mStart; i < mEnd; ++i) {
                    const uint32_t w = muxs[i].out_idx;
                    if (!gpu0DirtyMark[w]) { gpu0DirtyMark[w] = 1; gpu0DirtyWires.push_back(w); }
                }
            }
        }
    }

    // Reserve initial-input scatter index slice on all active GPUs, and output gather slice on GPU 0.
    std::vector<uint32_t> initWires;
    initWires.reserve(std::min(inputWires.size(), cipherin.size()) + dffQWires.size());
    for (size_t i = 0; i < inputWires.size() && i < cipherin.size(); ++i)
        initWires.push_back(inputWires[i]);
    for (uint32_t w : dffQWires)
        initWires.push_back(w);
    std::vector<size_t> initIdxOffset(ngpus, 0);
    if (!initWires.empty()) {
        for (int g = 0; g < ngpus; ++g)
            initIdxOffset[g] = appendIdx(g, initWires);
    }
    const size_t outputIdxOffset = outputWires.empty() ? 0 : appendIdx(0, outputWires);

    // 4. Allocate GPU-resident buffers and upload plan + initial wires once.
    struct GpuState {
        cudaStream_t stream = nullptr;
        cudaEvent_t gatherDone = nullptr;
        std::vector<cudaEvent_t> peerReadDone;
        T* dWires = nullptr;
        cufhe::IndexedGateOp* dOps = nullptr;
        cufhe::IndexedNotOp* dNotOps = nullptr;
        uint32_t* dIdx = nullptr;
        T* dXferSend = nullptr;
        T* dXferRecv = nullptr;
        bool hasPeerReadPending = false;
    };

    std::vector<GpuState> gpus(ngpus);
    for (int g = 0; g < ngpus; ++g) {
        cudaSetDevice(g);
        int leastPrio = 0, greatestPrio = 0;
        cudaDeviceGetStreamPriorityRange(&leastPrio, &greatestPrio);
        if (cudaStreamCreateWithPriority(&gpus[g].stream, cudaStreamNonBlocking, greatestPrio) != cudaSuccess)
            cudaStreamCreateWithFlags(&gpus[g].stream, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&gpus[g].gatherDone, cudaEventDisableTiming);
        // peerReadDone[src] is created on device g (the recorder) and waited on by src.
        gpus[g].peerReadDone.resize(ngpus, nullptr);
        for (int src = 0; src < ngpus; ++src)
            cudaEventCreateWithFlags(&gpus[g].peerReadDone[src], cudaEventDisableTiming);
        cudaMalloc(&gpus[g].dWires, size_t(numWires) * stride * sizeof(T));
        if (!flatOps[g].empty()) {
            cudaMalloc(&gpus[g].dOps, flatOps[g].size() * sizeof(cufhe::IndexedGateOp));
            cudaMemcpyAsync(gpus[g].dOps, flatOps[g].data(),
                            flatOps[g].size() * sizeof(cufhe::IndexedGateOp),
                            cudaMemcpyHostToDevice, gpus[g].stream);
        }
        if (!flatNotOps[g].empty()) {
            cudaMalloc(&gpus[g].dNotOps, flatNotOps[g].size() * sizeof(cufhe::IndexedNotOp));
            cudaMemcpyAsync(gpus[g].dNotOps, flatNotOps[g].data(),
                            flatNotOps[g].size() * sizeof(cufhe::IndexedNotOp),
                            cudaMemcpyHostToDevice, gpus[g].stream);
        }
        if (!flatIdx[g].empty()) {
            cudaMalloc(&gpus[g].dIdx, flatIdx[g].size() * sizeof(uint32_t));
            cudaMemcpyAsync(gpus[g].dIdx, flatIdx[g].data(),
                            flatIdx[g].size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, gpus[g].stream);
        }
        if (maxXferCount[g] > 0) {
            cudaMalloc(&gpus[g].dXferSend, maxXferCount[g] * stride * sizeof(T));
            if (ngpus >= 2)
                cudaMalloc(&gpus[g].dXferRecv, maxXferCount[g] * stride * sizeof(T));
        }
    }

    // Upload ONLY initialized primary inputs + DFF_Q wires (avoiding one-shot
    // cudaHostAlloc page-pinning overhead on small transfers).
    std::vector<T> initHost;
    if (!initWires.empty()) {
        initHost.resize(initWires.size() * stride);
        const size_t initBytes = initHost.size() * sizeof(T);
        size_t pos = 0;
        for (size_t i = 0; i < inputWires.size() && i < cipherin.size(); ++i, ++pos)
            std::copy(cipherin[i].begin(), cipherin[i].end(),
                      initHost.data() + pos * stride);
        TFHEpp::TLWE<P> zeroCt{};
        TFHEpp::HomCONSTANTZERO<P>(zeroCt);
        for (size_t i = 0; i < dffQWires.size(); ++i, ++pos)
            std::copy(zeroCt.begin(), zeroCt.end(),
                      initHost.data() + pos * stride);
        for (int g = 0; g < ngpus; ++g) {
            cudaSetDevice(g);
            cudaMemcpyAsync(gpus[g].dXferSend, initHost.data(), initBytes,
                            cudaMemcpyHostToDevice, gpus[g].stream);
            scatterTlweKernel<<<static_cast<uint32_t>(initWires.size()), 256, 0, gpus[g].stream>>>(
                gpus[g].dWires, gpus[g].dXferSend, gpus[g].dIdx + initIdxOffset[g],
                static_cast<uint32_t>(initWires.size()), stride);
        }
    }

    std::vector<T> hostPeerStage;
    auto runPeerSync = [&](const std::vector<PeerSyncStep>& steps) {
        if (steps.empty() || ngpus < 2) return;
        // Phase 1: each source GPU gathers its produced wires into dXferSend and signals gatherDone.
        for (const auto& step : steps) {
            const int src = step.src;
            cudaSetDevice(src);
            if (gpus[src].hasPeerReadPending) {
                for (int dst = 0; dst < ngpus; ++dst) {
                    if (dst == src) continue;
                    cudaStreamWaitEvent(gpus[src].stream, gpus[dst].peerReadDone[src], 0);
                }
                gpus[src].hasPeerReadPending = false;
            }
            gatherTlweKernel<<<step.count, 256, 0, gpus[src].stream>>>(
                gpus[src].dXferSend, gpus[src].dWires,
                gpus[src].dIdx + step.srcIdxOffset, step.count, stride);
            cudaEventRecord(gpus[src].gatherDone, gpus[src].stream);
        }
        // Phase 2: each destination GPU waits on gatherDone asynchronously, copies via P2P, and scatters.
        for (const auto& step : steps) {
            const int src = step.src;
            const size_t bytes = size_t(step.count) * stride * sizeof(T);
            for (int dst = 0; dst < ngpus; ++dst) {
                if (dst == src) continue;
                const bool peer = (dst < static_cast<int>(cufhepp_can_peer.size()) &&
                                   src < static_cast<int>(cufhepp_can_peer[dst].size()) &&
                                   cufhepp_can_peer[dst][src]);
                if (peer) {
                    cudaSetDevice(dst);
                    cudaStreamWaitEvent(gpus[dst].stream, gpus[src].gatherDone, 0);
                    cudaMemcpyPeerAsync(gpus[dst].dXferRecv, dst,
                                        gpus[src].dXferSend, src,
                                        bytes, gpus[dst].stream);
                    cudaEventRecord(gpus[dst].peerReadDone[src], gpus[dst].stream);
                    gpus[src].hasPeerReadPending = true;
                    scatterTlweKernel<<<step.count, 256, 0, gpus[dst].stream>>>(
                        gpus[dst].dWires, gpus[dst].dXferRecv,
                        gpus[dst].dIdx + step.dstIdxOffset[dst], step.count, stride);
                } else {
                    hostPeerStage.resize(size_t(step.count) * stride);
                    cudaSetDevice(src);
                    cudaStreamSynchronize(gpus[src].stream);
                    cudaMemcpy(hostPeerStage.data(), gpus[src].dXferSend,
                               bytes, cudaMemcpyDeviceToHost);
                    cudaSetDevice(dst);
                    cudaMemcpyAsync(gpus[dst].dXferRecv, hostPeerStage.data(),
                                    bytes, cudaMemcpyHostToDevice, gpus[dst].stream);
                    scatterTlweKernel<<<step.count, 256, 0, gpus[dst].stream>>>(
                        gpus[dst].dWires, gpus[dst].dXferRecv,
                        gpus[dst].dIdx + step.dstIdxOffset[dst], step.count, stride);
                    cudaStreamSynchronize(gpus[dst].stream);
                }
            }
        }
    };

    // 5. Execute wave-by-wave asynchronously across GPUs (zero host sync between levels!).
    for (int lv = 0; lv <= maxLevel; ++lv) {
        const auto& lp = plan[lv];
        runPeerSync(lp.preSync);

        for (const auto& subSlices : lp.notSlices) {
            for (int g = 0; g < ngpus; ++g) {
                if (subSlices[g].count == 0) continue;
                cudaSetDevice(g);
                cufhe::NotBootstrapBatch<P>(
                    gpus[g].dWires, stride, gpus[g].dWires, stride,
                    gpus[g].dNotOps + subSlices[g].offset, subSlices[g].count,
                    gpus[g].stream, g);
            }
        }

        if (!lp.gateSlices.empty()) {
            for (int g = 0; g < ngpus; ++g) {
                const auto& gs = lp.gateSlices[g];
                if (gs.numBin == 0 && gs.numMux == 0) continue;
                cudaSetDevice(g);
                cufhe::MixedGateBootstrapBatch<IksP, BrP, P::μ>(
                    gpus[g].dWires, stride, gpus[g].dWires, stride,
                    gpus[g].dOps + gs.offset, gs.numBin, gs.numMux,
                    gpus[g].stream, g);
            }
            runPeerSync(lp.postSync);
        }
    }

    // 6. Gather primary outputs on GPU 0 and copy back to host once.
    cudaSetDevice(0);
    if (!outputWires.empty()) {
        gatherTlweKernel<<<static_cast<uint32_t>(outputWires.size()), 256, 0, gpus[0].stream>>>(
            gpus[0].dXferSend, gpus[0].dWires, gpus[0].dIdx + outputIdxOffset,
            static_cast<uint32_t>(outputWires.size()), stride);
        std::vector<T> outFlat(outputWires.size() * stride);
        cudaMemcpyAsync(outFlat.data(), gpus[0].dXferSend,
                        outFlat.size() * sizeof(T),
                        cudaMemcpyDeviceToHost, gpus[0].stream);
        cudaStreamSynchronize(gpus[0].stream);
        for (size_t i = 0; i < outputWires.size(); ++i)
            std::copy_n(outFlat.data() + i * stride, stride, cipherout[i].begin());
    } else {
        cudaStreamSynchronize(gpus[0].stream);
    }

    for (int g = 0; g < ngpus; ++g) {
        cudaSetDevice(g);
        cudaStreamSynchronize(gpus[g].stream);
        cudaFree(gpus[g].dWires);
        cudaFree(gpus[g].dOps);
        cudaFree(gpus[g].dNotOps);
        cudaFree(gpus[g].dIdx);
        cudaFree(gpus[g].dXferSend);
        cudaFree(gpus[g].dXferRecv);
        cudaEventDestroy(gpus[g].gatherDone);
        for (cudaEvent_t ev : gpus[g].peerReadDone) cudaEventDestroy(ev);
        cudaStreamDestroy(gpus[g].stream);
    }
    cudaSetDevice(0);
}

void CufheppHomNANDWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::NandBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomNORWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::NorBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomXNORWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::XnorBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomANDWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::AndBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomORWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::OrBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomXORWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::XorBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomANDNYWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::AndNYBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomANDYNWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::AndYNBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomORNYWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::OrNYBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomORYNWrap(void *buffers[], void *cl_arg)
{
    hom2_wrap(buffers, cl_arg, cufhe::OrYNBootstrap<IksP, BrP, P::μ>);
}

void CufheppHomNOTWrap(void *buffers[], void *cl_arg)
{
    (void)cl_arg;
    cufhe::NotBootstrap<P>(tlwe_ptr(buffers[0]), const_tlwe_ptr(buffers[1]),
                           starpu_cuda_get_local_stream(),
                           current_cuda_device());
}

void CufheppHomMUXWrap(void *buffers[], void *cl_arg)
{
    (void)cl_arg;
    cufhe::MuxBootstrap<IksP, BrP, P::μ>(
        tlwe_ptr(buffers[0]), const_tlwe_ptr(buffers[1]),
        const_tlwe_ptr(buffers[2]), const_tlwe_ptr(buffers[3]),
        starpu_cuda_get_local_stream(), current_cuda_device());
}

void CufheppHomNMUXWrap(void *buffers[], void *cl_arg)
{
    (void)cl_arg;
    cufhe::NMuxBootstrap<IksP, BrP, P::μ>(
        tlwe_ptr(buffers[0]), const_tlwe_ptr(buffers[1]),
        const_tlwe_ptr(buffers[2]), const_tlwe_ptr(buffers[3]),
        starpu_cuda_get_local_stream(), current_cuda_device());
}

}  // namespace Tangor
