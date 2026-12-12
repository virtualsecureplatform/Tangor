# Tangor
PoC of StarPU based Iyokan

## CPU build

Tangor builds the CPU path by default. The HOGE/FPGA path remains opt-in via
`-DUSE_HOGE=ON`.

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Tangor uses `thirdparties/cuFHEpp` for the TFHEpp checkout at
`thirdparties/cuFHEpp/thirdparties/TFHEpp`. It does not build cuFHEpp's CUDA
library for the CPU path.

The default TFHE configuration is Block Binary keys with Subset Keys
(`USE_BLOCK_BINARY=ON`, `USE_SUBSET_KEY=ON`) and interleaved SPQLIOS FFT
(`USE_SPQLIOS_INTL=ON`, matching `cuFHEpp`/`TFHEpp` and required for CKKS TUTTI
bootstrapping). Regenerate secret/evaluation keys, encrypted packets, and
snapshots after upgrading, since artifacts made with the former defaults
(including split-Fourier `-DUSE_SPQLIOS_INTL=OFF` builds) are not compatible.

## KVSP compatibility

With the default `-DTANGOR_BUILD_KVSP_COMPAT=ON`, the build produces
`build/bin/iyokan` and `build/bin/iyokan-packet` in addition to Tangor's
native executable. They implement the CLI and cereal packet/archive format
expected by KVSP, including `plain`, `tfhe`, snapshots, key generation, and
packet conversion. Point KVSP at them without changing the KVSP command line:

```sh
KVSP_IYOKAN_PATH="$PWD/build/bin/iyokan" \
KVSP_IYOKAN_PACKET_PATH="$PWD/build/bin/iyokan-packet" \
  /path/to/kvsp
```

The compatibility targets share the checked-out Iyokan frontend sources while
linking to Tangor's selected TFHEpp build. This keeps packets, evaluation keys,
and snapshots byte-compatible during the scheduler migration. Set
`-DTANGOR_BUILD_KVSP_COMPAT=OFF` for a standalone Tangor-only build.
If that checkout is not adjacent to Tangor, CMake fetches the pinned Iyokan
frontend (including its submodules) by default; use
`-DTANGOR_FETCH_IYOKAN_COMPAT=OFF` plus
`TANGOR_IYOKAN_COMPAT_SOURCE_DIR` and
`TANGOR_IYOKAN_COMPAT_THIRDPARTY_DIR` for an offline source mirror.

### StarPU CPU/GPU execution

Tangor schedules the KVSP gate dependency graph with StarPU. In CUDA mode,
StarPU owns each gate's read/write dependency while an event-driven cuFHEpp
stream pool evaluates the bootstrap and releases the dependent task only after
the result is back on the host. This provides SM-scale CUDA concurrency without
one host thread per CUDA stream. By default, built-in `ram` modules use
Tangor's CKKS (RNS32 / TUTTI) / GPU-resident homomorphic RAM engine (see below), while
`TANGOR_RAM_BACKEND=legacy` selects the original Iyokan CPU-CMUX + StarPU
RAM-refresh path. ROM evaluation remains on the proven TFHEpp CPU CMUX path.
No TFHE parameters are changed for runtime compatibility. CPU and CUDA builds
both use the same Fourier archive layout (`USE_SPQLIOS_INTL=ON` by default),
so keys and encrypted ROM/RAM packets are portable across Tangor, Iyokan, and
KVSP builds configured with matching `USE_SPQLIOS_INTL`.

Tangor accepts KVSP's Iyokan CMake cache variables, so KVSP can use Tangor as
its source directory without renaming build flags:

```sh
git submodule update --init --recursive
cmake -S /path/to/Tangor -B build/Iyokan-avx2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DIYOKAN_ENABLE_CUDA=ON \
  -DIYOKAN_MARCH=x86-64-v3 \
  -DUSE_AVX512=OFF
cmake --build build/Iyokan-avx2 --target iyokan iyokan-packet
```

To have KVSP build that compatibility target in its normal location:

```sh
make -C /path/to/kvsp ENABLE_CUDA=1 IYOKAN_SOURCE=/path/to/Tangor iyokan-avx2
```

Run with both CPU and GPU resources. For example, this uses 64 CPU workers and
two GPUs:

```sh
/path/to/kvsp/build/bin/iyokan-avx2 tfhe --enable-gpu --cpu 64 --num-gpu 2 \
  --evalkey eval.key -c 224 -o result.enc --snapshot result.snapshot \
  --blueprint /path/to/kvsp/build/share/kvsp/alexandrite.toml -i fib.enc
```

`--cpu` selects the physical StarPU CPU-worker budget, `--num-gpu` selects
CUDA devices, and `--enable-gpu` enables the CUDA path. Tangor defaults to the
physical CPU-core count for CPU-only execution and to all logical CPUs in CUDA
mode, where those threads feed independent RAM/ROM preparation and launches.
CUDA mode uses StarPU's `eager` scheduler by default; CPU-only mode uses
`dmdas`. `STARPU_SCHED` remains an override. The CUDA pools default to two gate
streams per SM (`TANGOR_GATE_CUDA_WORKERS_PER_GPU`) and one RAM-refresh stream
per SM (`TANGOR_RAM_CUDA_WORKERS_PER_GPU`). `STARPU_NWORKER_PER_CUDA` is left
at one worker per device by default because it is a host thread, not a CUDA
stream. Each CUDA device has its own event dispatcher, avoiding device-context
switches in the hot polling and copy paths. CPU-only execution uses the same
graph without CUDA workers.

CUDA MUX gates can use contiguous, asynchronous batches by setting
`TANGOR_MUX_CUDA_BATCH_SIZE` to a positive integer. The default is `1`, which
selects the legacy single-MUX launch path; on the tested two-A100 system, larger
batches improved Chrysoberyl by less than the required 5% default-change
threshold. A partial batch launches immediately—the dispatcher does not delay
ready work merely to fill it. Binary and MUX launches share the same
two-blocks-per-SM device budget.

RAM-write CMUX chunking is available for performance experiments with
`TANGOR_RAM_BACKEND=legacy` through `IYOKAN_RAM_CMUX_CHUNK_SIZE`. A positive
value groups that many contiguous RAM words into one CPU task and submits their
GPU refreshes as one aggregate task; `0` selects the original one-task-per-word
graph and is the default. The RAM read reduction tree is unchanged.

## CKKS Homomorphic RAM (RNS32 Discrete-CKKS & TUTTI)

Tangor integrates `cuFHEpp`'s CKKS-based homomorphic RAM bootstrapping engines
for both standalone library consumers (`include/tangor_ckks_ram.hpp`, target
`tangor_ckks_ram`) and the KVSP-compatible `iyokan` evaluator:

- **Native 32-bit RNS Discrete-CKKS (`gpu_rns32`)**: `cufhe::CKKSRns32BooleanGpu`
  refreshes up to **16,384** Boolean cells in a single CUDA Graph pass at
  $N = 16384$ (128-bit MATZOV security, $\le 2^{-40}$ failure probability).
- **TUTTI CKKS (`gpu_tutti` / `cpu_tutti`)**: `cufhe::CKKSTuttiBooleanGpuLL13`
  on CUDA and `TFHEpp::CKKSTuttiBooleanRefresh` on CPU refresh up to 4,096
  Boolean cells per batch using a serializable evaluation-side refresh key.

On CUDA GPUs, Tangor keeps all multi-bit RAM `TRLWE` cells resident in device
memory, evaluates multi-bit read/write CMUX and demux trees with exact 2-prime
NTTs across all data bit-planes in parallel (sharing a single address
`CircuitBootstrappingSubsetBatch`), and refreshes all cells in RNS32 (up to
16,384 cells/batch) or TUTTI (4,096 cells/batch) CKKS batches, parallelized
across multiple GPUs when multiple batches are active.

### Using the RNS32 Discrete-CKKS backend

`cuFHEpp`'s current `CKKSRns32BooleanGpu` API builds its GPU packing,
bootstrapping, and subring-switch keys directly from the TFHEpp `lvl1param`
secret key (no separate serialized RNS32 evaluation-key archive is exposed yet).
In standalone code, call `Tangor::initializeCkksRamRns32Key(sk, numGpus)`. For
`iyokan`, opt in explicitly by pointing `TANGOR_RNS32_SECRET_KEY` at the TFHEpp
secret key archive (Tangor never auto-discovers secret keys silently):

```sh
TANGOR_RAM_BACKEND=rns32 TANGOR_RNS32_SECRET_KEY=secret.key \
  ./build/bin/iyokan tfhe --enable-gpu --num-gpu 2 --evalkey eval.key ...
```

Optional RNS32 tuning environment variables:

- `TANGOR_RNS32_SLOTS`: force a power-of-2 batch size in `[1, 16384]` (default
  auto-sizes to a single pass up to 16,384 cells clamped to `[1024, 16384]`,
  avoiding PCIe peer-transfer overhead and fanning out across GPUs when total
  cells exceed the batch size).
- `TANGOR_RNS32_CUDA_GRAPH`: `1` (default) captures the full pack + bootstrap +
  subring-switch + extract pipeline into a CUDA Graph; set `0` to run eager
  kernels.

### Generating a TUTTI refresh key

When the evaluator must not hold the secret key, generate a companion TUTTI
refresh key from an existing TFHEpp secret key using `tangor-tutti-keygen`:

```sh
./build/bin/tangor-tutti-keygen -i secret.key -o eval.key.tutti
```

When `iyokan tfhe --evalkey eval.key ...` runs, Tangor automatically looks for:

1. `TANGOR_RNS32_SECRET_KEY` (if explicitly set in the environment, for `gpu_rns32`),
2. `TANGOR_TUTTI_KEY` (if set in the environment, for `gpu_tutti` / `cpu_tutti`), or
3. the sidecar file `<evalkey>.tutti` (e.g., `eval.key.tutti`).

If none are configured, `iyokan` automatically falls back to GPU-resident TFHE
bootstrapping (`gpu_tfhe` when `--enable-gpu` is set) or CPU TFHE (`cpu_tfhe`)
without requiring any CLI changes.

### Selecting the RAM backend

Override backend selection with `TANGOR_RAM_BACKEND`:

- `auto` (default): `gpu_rns32` (GPU + RNS32 key) → `gpu_tutti` (GPU + TUTTI key) → `gpu_tfhe` (GPU fallback) → `cpu_tutti` (CPU + TUTTI key) → `cpu_tfhe` (CPU fallback).
- `rns32` / `gpu_rns32` / `rns32_ckks` / `gpu_rns32_ckks`: require native 32-bit RNS Discrete-CKKS GPU bootstrapping (`CKKSRns32BooleanGpu`).
- `ckks` / `gpu_ckks`: require CKKS GPU bootstrapping (prefers `gpu_rns32` when configured, otherwise `gpu_tutti`; `ckks` falls back to `cpu_tutti` on CPU-only runs).
- `tutti` / `gpu_tutti`: require CKKS TUTTI GPU bootstrapping (`tutti` falls back to `cpu_tutti` on CPU-only runs).
- `gpu_tfhe`: GPU-resident NTT CMUX/demux trees with TFHE `BlindRotate` refresh (no CKKS key required).
- `cpu_tutti`: CPU demux + `TFHEpp::CKKSTuttiBooleanRefresh`.
- `cpu_tfhe`: CPU demux + OpenMP TFHE `BlindRotate` refresh.
- `legacy`: original Iyokan CPU-CMUX + StarPU per-word RAM network.

### Standalone verification and benchmark

Build and run `test_tangor_ckks_ram [num_gpus] [run_cpu_tests]` to verify RNS32
and TUTTI key loading/serialization, edge cases, multi-bit multi-lane RAM
correctness (including 16,384-cell and multi-chunk RAMs), and GPU/CPU timings:

```sh
# 1 GPU + CPU TUTTI/TFHE tests
./build/bin/test_tangor_ckks_ram 1 1

# 2 GPUs (GPU-only)
./build/bin/test_tangor_ckks_ram 2 0

# CPU-only build
./build/bin/test_tangor_ckks_ram 0 1
```

### StarPU diagnostics

Profiling is off by default. Build with `-DTANGOR_STARPU_PROFILE=ON` to enable
worker/per-task reports and FxT tracing by default. This requires the `fxt`
development package; environment variables still override the defaults, so
reports can be redirected or disabled without rebuilding.

Set `TANGOR_RUNTIME_PROFILE=1` on any build to report the work performed
outside native StarPU codelets: CPU CMUX chains, circuit bootstrapping,
sample-extract/key-switch work, and queue/service latency for the custom CUDA
gate and RAM-refresh pools. It can be combined with `STARPU_PROFILING=1` and
`STARPU_WORKER_STATS=1` for a complete host-side report. Profiling adds timing
and atomic-counter overhead and is therefore disabled by default.

Use `--critical-profile-prefix PATH` when the dependency path and resource
pressure must be correlated for each emulated cycle. The evaluator writes
`PATH-<cycle>.json` and prints compact `CPROF:` lines. The JSON contains the
causal Iyokan graph (late DFF feedback is marked noncausal), the observed
releasing-dependency chain, CPU time, StarPU operations, CUDA gate/RAM queue
latency, and per-device CUPTI kernel and copy activity. Nodes are attributed to
`core:<name>`, `ram:<name>`, `rom:<name>`, or `bridge` domains so total work can
be compared with critical-path work directly. Profiles with dropped or
uncorrelated runtime records are marked incomplete and do not make a tuning
recommendation.

CUPTI support is built by default in CUDA configurations and can be disabled
with `-DTANGOR_ENABLE_CUPTI_PROFILE=OFF`. A GPU run that requests critical
profiling fails early if its binary lacks CUPTI support; CPU-only critical
profiling remains available.

The evaluator cannot inspect encrypted termination itself. For KVSP's bundled
`fib(5)` input, a plaintext emulator establishes that 224 cycles are required.
Decrypt the resulting packet to confirm `f0 = true` and `x10 = 5`:

```sh
/path/to/kvsp/build/bin/kvsp dec --cpu alexandrite -k secret.key -i result.enc
```

StarPU gate scheduling is enabled by default. It can be stated explicitly for
reproducible builds:

```sh
cmake -S /path/to/Tangor -B build/starpu \
  -DIYOKAN_ENABLE_CUDA=ON -DTANGOR_KVSP_STARPU_GATE_OFFLOAD=ON
build/starpu/bin/iyokan tfhe --enable-gpu --cpu 64 --num-gpu 2 ...
```

To use a different cuFHEpp checkout:

```sh
cmake -S . -B build -DTANGOR_CUFHEPP_SOURCE_DIR=/path/to/cuFHEpp
```

To override only TFHEpp:

```sh
cmake -S . -B build -DTANGOR_TFHEPP_SOURCE_DIR=/path/to/TFHEpp
```
