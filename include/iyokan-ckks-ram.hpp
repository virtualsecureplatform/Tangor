#pragma once

#include "iyokan_tfhepp.hpp"
#include "tangor_ckks_ram.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

class TangorCkksRamSharedState {
private:
    size_t addressWidth_ = 0;
    size_t dataWidth_ = 0;
    size_t wrenWidth_ = 1;
    std::vector<std::shared_ptr<TaskTFHEppRAMUX>> banks_;

    // Transient runtime state (recreated lazily on first cycle / after resume).
    std::unique_ptr<Tangor::CkksHomomorphicRam> ram_;
    std::vector<TRLWELvl1> staging_;
    bool uploaded_ = false;
    std::uint64_t lastHostHash_ = 0;

    // Dedicated single background thread for this RAM instance so long-running
    // GPU/CPU RAM refreshes never block Iyokan's 1-thread AsyncThread submitter.
    std::mutex workerMutex_;
    std::condition_variable workerCv_;
    std::deque<std::function<void()>> workerQueue_;
    std::thread workerThread_;
    bool workerStopping_ = false;

    void startWorkerLocked()
    {
        if (workerThread_.joinable()) return;
        workerStopping_ = false;
        workerThread_ = std::thread([this]() {
            for (;;) {
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> lock(workerMutex_);
                    workerCv_.wait(lock, [&]() {
                        return workerStopping_ || !workerQueue_.empty();
                    });
                    if (workerStopping_ && workerQueue_.empty()) break;
                    fn = std::move(workerQueue_.front());
                    workerQueue_.pop_front();
                }
                fn();
            }
        });
    }

    std::uint64_t computeHostHash() const
    {
        const size_t cells = size_t{1} << addressWidth_;
        std::uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](std::uint32_t v) {
            h ^= static_cast<std::uint64_t>(v);
            h *= 1099511628211ULL;
        };
        for (size_t w = 0; w < dataWidth_; ++w) {
            const auto& bank = *banks_.at(w);
            for (size_t i = 0; i < cells; ++i) {
                const auto& cell = *bank.get(i);
                mix(cell[0][0]);
                mix(cell[0][1]);
                mix(cell[1][0]);
                mix(cell[1][1]);
            }
        }
        return h;
    }

public:
    TangorCkksRamSharedState() = default;

    TangorCkksRamSharedState(
        size_t addressWidth, size_t dataWidth, size_t wrenWidth,
        std::vector<std::shared_ptr<TaskTFHEppRAMUX>> banks)
        : addressWidth_(addressWidth),
          dataWidth_(dataWidth),
          wrenWidth_(wrenWidth),
          banks_(std::move(banks))
    {
    }

    ~TangorCkksRamSharedState()
    {
        {
            std::lock_guard<std::mutex> lock(workerMutex_);
            workerStopping_ = true;
        }
        workerCv_.notify_all();
        if (workerThread_.joinable()) workerThread_.join();
    }

    size_t addressWidth() const { return addressWidth_; }
    size_t dataWidth() const { return dataWidth_; }
    size_t wrenWidth() const { return wrenWidth_; }

    void enqueue(std::function<void()> fn)
    {
        {
            std::lock_guard<std::mutex> lock(workerMutex_);
            startWorkerLocked();
            workerQueue_.push_back(std::move(fn));
        }
        workerCv_.notify_one();
    }

    void ensureInitializedAndSyncedFromHost(const TFHEpp::EvalKey& ek)
    {
#ifdef TANGOR_KVSP_STARPU_ASYNC
        Tangor::prepareIyokanStarpu(ek);
        const unsigned cudaDevices = Tangor::iyokanStarpuCudaDeviceCount();
#else
        (void)ek;
        const unsigned cudaDevices = 0;
#endif
        const size_t cells = size_t{1} << addressWidth_;
        const size_t total = dataWidth_ * cells;
        if (!ram_) {
            const auto requested = Tangor::configuredCkksRamBackend();
            ram_ = std::make_unique<Tangor::CkksHomomorphicRam>(
                addressWidth_, dataWidth_, wrenWidth_, requested, cudaDevices);
            staging_.resize(total);
            spdlog::info(
                "Tangor CKKS RAM ({}x{} bit, {} wren lanes) active backend: {}",
                cells, dataWidth_, wrenWidth_,
                Tangor::ckksRamBackendName(ram_->activeBackend()));
        }

        const std::uint64_t hostHash = computeHostHash();
        if (!uploaded_ || hostHash != lastHostHash_) {
            for (size_t w = 0; w < dataWidth_; ++w) {
                const auto& bank = *banks_.at(w);
                for (size_t i = 0; i < cells; ++i) {
                    staging_[w * cells + i] = *bank.get(i);
                }
            }
            ram_->uploadAll(staging_.data());
            uploaded_ = true;
            lastHostHash_ = hostHash;
        }
    }

    void syncToHost()
    {
        const size_t cells = size_t{1} << addressWidth_;
        ram_->downloadAll(staging_.data());
#pragma omp parallel for schedule(static) if (dataWidth_ * cells >= 1024)
        for (size_t idx = 0; idx < dataWidth_ * cells; ++idx) {
            const size_t w = idx / cells;
            const size_t i = idx % cells;
            *banks_[w]->get(i) = staging_[idx];
        }
        lastHostHash_ = computeHostHash();
    }

    Tangor::CkksHomomorphicRam& ram()
    {
        assert(ram_);
        return *ram_;
    }

    template <class Archive>
    void serialize(Archive& ar)
    {
        ar(addressWidth_, dataWidth_, wrenWidth_, banks_);
    }
};

class TaskTangorCkksRamRead : public TaskBase<TFHEppWorkerInfo> {
private:
    size_t numReadyInputs_ = 0;
    std::shared_ptr<TangorCkksRamSharedState> state_;
    std::vector<std::weak_ptr<const TLWELvl0>> inputAddrs_;
    std::shared_ptr<std::vector<TLWELvl0>> output_;

    std::atomic_bool finished_{true};
    std::exception_ptr error_;

public:
    TaskTangorCkksRamRead() = default;

    TaskTangorCkksRamRead(std::shared_ptr<TangorCkksRamSharedState> state)
        : numReadyInputs_(0),
          state_(std::move(state)),
          inputAddrs_(state_->addressWidth()),
          output_(std::make_shared<std::vector<TLWELvl0>>(state_->dataWidth()))
    {
    }

    size_t getInputSize() const override { return inputAddrs_.size(); }

    void checkValid(error::Stack& err) override
    {
        assert(this->depnode());
        const NodeLabel& label = this->depnode()->label();
        if (!state_ ||
            !std::all_of(inputAddrs_.begin(), inputAddrs_.end(),
                         [](auto&& in) { return in.use_count() != 0; }))
            err.add("Not enough inputs: ", label.str());
    }

    void tick() override
    {
        numReadyInputs_ = 0;
        error_ = nullptr;
    }

    void notifyOneInputReady() override
    {
        numReadyInputs_++;
        assert(numReadyInputs_ <= inputAddrs_.size());
    }

    bool areInputsReady() const override
    {
        return numReadyInputs_ == inputAddrs_.size();
    }

    bool hasFinished() const override
    {
        return finished_.load(std::memory_order_acquire);
    }

    void onBeforePropagate() override
    {
        if (error_) {
            std::exception_ptr ex = error_;
            error_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    void addInputPtr(const std::shared_ptr<const TLWELvl0>& input)
    {
        auto it = std::find_if(inputAddrs_.begin(), inputAddrs_.end(),
                               [](auto&& in) { return in.use_count() == 0; });
        assert(it != inputAddrs_.end());
        *it = input;
    }

    std::shared_ptr<const std::vector<TLWELvl0>> getOutputPtr() const
    {
        return output_;
    }

    void startAsync(TFHEppWorkerInfo wi, ProgressGraphMaker* graph) override
    {
        if (graph) graph->startNode(this->depnode()->label());
        std::vector<TLWELvl0> addrCopy(inputAddrs_.size());
        for (size_t i = 0; i < inputAddrs_.size(); ++i) {
            auto in = inputAddrs_[i].lock();
            assert(in);
#ifdef TANGOR_KVSP_STARPU_ASYNC
            Tangor::synchronizeIyokanTLWE(*in);
#endif
            addrCopy[i] = *in;
        }
        error_ = nullptr;
        finished_.store(false, std::memory_order_release);
        state_->enqueue(
            [this, wi = std::move(wi), addrCopy = std::move(addrCopy)]() {
                try {
                    state_->ensureInitializedAndSyncedFromHost(*wi.ek);
                    state_->ram().read(addrCopy.data(), output_->data(),
                                       *wi.ek);
                }
                catch (...) {
                    error_ = std::current_exception();
                }
                finished_.store(true, std::memory_order_release);
            });
    }

    template <class Archive>
    void serialize(Archive& ar)
    {
        ar(cereal::base_class<TaskBase<TFHEppWorkerInfo>>(this),
           numReadyInputs_, state_, inputAddrs_, output_);
    }
};
CEREAL_REGISTER_TYPE(TaskTangorCkksRamRead);

class TaskTangorCkksRamReadBit : public TaskBase<TFHEppWorkerInfo> {
private:
    size_t numReadyInputs_ = 0;
    size_t bitIndex_ = 0;
    std::weak_ptr<const std::vector<TLWELvl0>> input_;
    std::shared_ptr<TLWELvl0> output_;

public:
    TaskTangorCkksRamReadBit() = default;

    explicit TaskTangorCkksRamReadBit(size_t bitIndex)
        : numReadyInputs_(0),
          bitIndex_(bitIndex),
          output_(std::make_shared<TLWELvl0>())
    {
    }

    size_t getInputSize() const override { return 1; }

    void checkValid(error::Stack& err) override
    {
        assert(this->depnode());
        if (input_.use_count() == 0)
            err.add("Not enough inputs: ", this->depnode()->label().str());
    }

    void tick() override { numReadyInputs_ = 0; }

    void notifyOneInputReady() override
    {
        numReadyInputs_++;
        assert(numReadyInputs_ <= 1);
    }

    bool areInputsReady() const override { return numReadyInputs_ == 1; }

    bool hasFinished() const override { return true; }

    void addInputPtr(const std::shared_ptr<const std::vector<TLWELvl0>>& input)
    {
        assert(input_.use_count() == 0);
        input_ = input;
    }

    std::shared_ptr<const TLWELvl0> getOutputPtr() const { return output_; }

    void startAsync(TFHEppWorkerInfo, ProgressGraphMaker* graph) override
    {
        if (graph) graph->startNode(this->depnode()->label());
        auto in = input_.lock();
        assert(in);
        *output_ = in->at(bitIndex_);
#ifdef TANGOR_KVSP_STARPU_ASYNC
        Tangor::markIyokanTLWEHostWrite(*output_);
#endif
    }

    template <class Archive>
    void serialize(Archive& ar)
    {
        ar(cereal::base_class<TaskBase<TFHEppWorkerInfo>>(this),
           numReadyInputs_, bitIndex_, input_, output_);
    }
};
CEREAL_REGISTER_TYPE(TaskTangorCkksRamReadBit);

class TaskTangorCkksRamWrite : public TaskBase<TFHEppWorkerInfo> {
private:
    size_t numReadyInputs_ = 0;
    std::shared_ptr<TangorCkksRamSharedState> state_;
    std::weak_ptr<const std::vector<TLWELvl0>> inputReadToken_;
    // Layout: [wren[0..wrenWidth-1], wdata[0..dataWidth-1]]
    std::vector<std::weak_ptr<const TLWELvl0>> inputWires_;

    std::atomic_bool finished_{true};
    std::exception_ptr error_;

public:
    TaskTangorCkksRamWrite() = default;

    TaskTangorCkksRamWrite(std::shared_ptr<TangorCkksRamSharedState> state)
        : numReadyInputs_(0),
          state_(std::move(state)),
          inputWires_(state_->wrenWidth() + state_->dataWidth())
    {
    }

    size_t getInputSize() const override { return 1 + inputWires_.size(); }

    void checkValid(error::Stack& err) override
    {
        assert(this->depnode());
        const NodeLabel& label = this->depnode()->label();
        if (!state_ || inputReadToken_.use_count() == 0 ||
            !std::all_of(inputWires_.begin(), inputWires_.end(),
                         [](auto&& in) { return in.use_count() != 0; }))
            err.add("Not enough inputs: ", label.str());
    }

    void tick() override
    {
        numReadyInputs_ = 0;
        error_ = nullptr;
    }

    void notifyOneInputReady() override
    {
        numReadyInputs_++;
        assert(numReadyInputs_ <= getInputSize());
    }

    bool areInputsReady() const override
    {
        return numReadyInputs_ == getInputSize();
    }

    bool hasFinished() const override
    {
        return finished_.load(std::memory_order_acquire);
    }

    void onBeforePropagate() override
    {
        if (error_) {
            std::exception_ptr ex = error_;
            error_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    void addInputPtr(const std::shared_ptr<const std::vector<TLWELvl0>>& token)
    {
        assert(inputReadToken_.use_count() == 0);
        inputReadToken_ = token;
    }

    void addInputPtr(const std::shared_ptr<const TLWELvl0>& wire)
    {
        auto it = std::find_if(inputWires_.begin(), inputWires_.end(),
                               [](auto&& in) { return in.use_count() == 0; });
        assert(it != inputWires_.end());
        *it = wire;
    }

    void startAsync(TFHEppWorkerInfo wi, ProgressGraphMaker* graph) override
    {
        if (graph) graph->startNode(this->depnode()->label());
        const size_t wrenWidth = state_->wrenWidth();
        const size_t dataWidth = state_->dataWidth();
        std::vector<TLWELvl0> wrenCopy(wrenWidth);
        std::vector<TLWELvl0> wdataCopy(dataWidth);
        for (size_t i = 0; i < wrenWidth; ++i) {
            auto in = inputWires_[i].lock();
            assert(in);
#ifdef TANGOR_KVSP_STARPU_ASYNC
            Tangor::synchronizeIyokanTLWE(*in);
#endif
            wrenCopy[i] = *in;
        }
        for (size_t i = 0; i < dataWidth; ++i) {
            auto in = inputWires_[wrenWidth + i].lock();
            assert(in);
#ifdef TANGOR_KVSP_STARPU_ASYNC
            Tangor::synchronizeIyokanTLWE(*in);
#endif
            wdataCopy[i] = *in;
        }

        error_ = nullptr;
        finished_.store(false, std::memory_order_release);
        state_->enqueue([this, wi = std::move(wi),
                         wrenCopy = std::move(wrenCopy),
                         wdataCopy = std::move(wdataCopy)]() {
            try {
                state_->ram().writeAndRefresh(wrenCopy.data(), wdataCopy.data(),
                                              *wi.ek);
                state_->syncToHost();
            }
            catch (...) {
                error_ = std::current_exception();
            }
            finished_.store(true, std::memory_order_release);
        });
    }

    template <class Archive>
    void serialize(Archive& ar)
    {
        ar(cereal::base_class<TaskBase<TFHEppWorkerInfo>>(this),
           numReadyInputs_, state_, inputReadToken_, inputWires_);
    }
};
CEREAL_REGISTER_TYPE(TaskTangorCkksRamWrite);

namespace Tangor {

inline TaskNetwork<TFHEppWorkerInfo> makeTangorRAMNetwork(
    size_t addressWidth, size_t dataWidth, const std::string& ramPortName,
    size_t wrenWidth = 1)
{
    if (configuredCkksRamBackend() == CkksRamBackend::Legacy) {
        return ::makeTFHEppRAMNetwork(addressWidth, dataWidth, ramPortName,
                                      wrenWidth);
    }

    assert(wrenWidth > 0);
    assert(dataWidth > 0);
    assert(dataWidth % wrenWidth == 0);

    NetworkBuilderBase<TFHEppWorkerInfo> builder;

    // Register TaskTFHEppRAMUX storage banks in namedMems_ (without adding
    // them to id2node_) so setInitialRAM(), makeResPacket(), and snapshots
    // keep the exact Iyokan/KVSP storage interface.
    std::vector<std::shared_ptr<TaskTFHEppRAMUX>> banks;
    banks.reserve(dataWidth);
    for (size_t bit = 0; bit < dataWidth; ++bit) {
        auto bank = std::make_shared<TaskTFHEppRAMUX>(addressWidth);
        builder.registerTask("ram", ramPortName, static_cast<int>(bit), bank);
        banks.push_back(std::move(bank));
    }

    auto sharedState = std::make_shared<TangorCkksRamSharedState>(
        addressWidth, dataWidth, wrenWidth, std::move(banks));

    auto taskRead = std::make_shared<TaskTangorCkksRamRead>(sharedState);
    builder.addTask(NodeLabel{"RAMUX", "ckks"}, taskRead);

    auto taskWrite = std::make_shared<TaskTangorCkksRamWrite>(sharedState);
    builder.addTask(NodeLabel{"GB", "ckks_write"}, taskWrite);
    connectTasks(taskRead, taskWrite);

    for (size_t i = 0; i < addressWidth; ++i) {
        auto taskAddr =
            builder.addINPUT<TaskTFHEppGateWIRE>("addr", static_cast<int>(i),
                                                 false);
        connectTasks(taskAddr, taskRead);
    }
    for (size_t i = 0; i < wrenWidth; ++i) {
        auto taskWren =
            builder.addINPUT<TaskTFHEppGateWIRE>("wren", static_cast<int>(i),
                                                 false);
        connectTasks(taskWren, taskWrite);
    }
    for (size_t bit = 0; bit < dataWidth; ++bit) {
        auto taskWdata =
            builder.addINPUT<TaskTFHEppGateWIRE>("wdata", static_cast<int>(bit),
                                                 false);
        connectTasks(taskWdata, taskWrite);

        auto taskBit = std::make_shared<TaskTangorCkksRamReadBit>(bit);
        builder.addTask(
            NodeLabel{"WIRE", utility::fok("ckks_rdata[", bit, "]")}, taskBit);
        connectTasks(taskRead, taskBit);

        auto taskRdata = builder.addOUTPUT<TaskTFHEppGateWIRE>(
            "rdata", static_cast<int>(bit), true);
        connectTasks(taskBit, taskRdata);
    }

    return TaskNetwork<TFHEppWorkerInfo>(std::move(builder));
}

}  // namespace Tangor
