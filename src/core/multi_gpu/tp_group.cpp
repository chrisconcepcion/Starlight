#include "core/multi_gpu/tp_group.h"

#include <array>
#include <cstdlib>

namespace {
bool TPG_DEBUG() {
    static const bool on = std::getenv("TPGROUP_DEBUG") != nullptr;
    return on;
}
}

#include <nccl.h>

#include "core/multi_gpu/argmax_routing.h"
#include "core/multi_gpu/argmax_r1.h"
#include "core/multi_gpu/gather_capacity.h"
#include "core/multi_gpu/r1_argmax.h"
#include "core/multi_gpu/rank_index.h"
#include "core/multi_gpu/one_shot_allreduce.h"
#include "core/multi_gpu/one_shot_argmax.h"
#include "core/multi_gpu/tp_kernel.h"

#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace starlight::multi_gpu {
namespace {

void nccl_check(ncclResult_t res, const char* expr, const char* file, int line) {
    if (res != ncclSuccess) {
        throw std::runtime_error(std::string("NCCL error at ") + file + ":" + std::to_string(line) +
                                 " (" + expr + "): " + ncclGetErrorString(res));
    }
}
#define NCCL_CHECK(expr) ::starlight::multi_gpu::nccl_check((expr), #expr, __FILE__, __LINE__)

enum class TaskType { None, Init, AllReduceBf16, AllReduceF32, Send, Recv, Sync, Shutdown };

struct Task {
    TaskType type      = TaskType::None;
    void* ptr          = nullptr;
    std::size_t count  = 0;
    int peer           = 0;
};

}

struct TpGroup::Impl {
    int n = 0;
    ncclUniqueId id;
    std::unique_ptr<OneShotAllReduce> one_shot;
    std::unique_ptr<OneShotArgmax> one_shot_argmax;
    std::vector<std::unique_ptr<DeviceArena>> arenas;

    struct Rank {
        DeviceContext ctx;
        ncclComm_t comm       = nullptr;
        std::unique_ptr<std::thread> worker;
        cudaStream_t comm_stream = nullptr;
        std::array<cudaEvent_t, TpGroup::kAsyncEventRing> async_events{};
        std::array<cudaEvent_t, TpGroup::kAsyncEventRing> async_ready{};
        int async_next = 0;
        std::mutex m;
        std::condition_variable cv_task;
        std::condition_variable cv_done;
        Task task;
        bool has_task         = false;
        bool task_done        = false;
        int in_flight         = 0;
        bool stop             = false;
    };
    std::vector<std::unique_ptr<Rank>> ranks;

    std::array<R1RankBuffers, kR1MaxWorld> r1{};
    std::array<std::uint64_t, kR1MaxWorld> r1_step{};
    bool r1_staged = false;

    void dispatch_all(const std::function<void(Rank&, int)>& fill) {
        for (int r = 0; r < n; ++r) {
            Rank& k = *ranks[static_cast<std::size_t>(r)];
            std::lock_guard<std::mutex> lk(k.m);
            if (k.in_flight != 0) {
                throw std::runtime_error("TpGroup::dispatch_all: rank has a pending task; call synchronize_all() first");
            }
            fill(k, r);
            k.has_task  = true;
            k.task_done = false;
            k.in_flight = 1;
            k.cv_task.notify_one();
        }
    }
    void post(int rank, Task t) {
        Rank& k = *ranks[starlight::multi_gpu::checked_rank_index(rank, ranks.size())];
        {
            std::lock_guard<std::mutex> lk(k.m);
            k.task      = t;
            k.has_task  = true;
            k.task_done = false;
            k.in_flight = 1;
            k.cv_task.notify_one();
        }
    }
    void wait_all() {
        for (int r = 0; r < n; ++r) {
            Rank& k = *ranks[static_cast<std::size_t>(r)];
            std::unique_lock<std::mutex> lk(k.m);
            k.cv_done.wait(lk, [&] { return k.task_done; });
        }
    }
};

TpGroup::TpGroup(TpGroupOptions options) : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    I.n     = static_cast<int>(options.devices.size());
    if (I.n < 2) {
        throw std::runtime_error("TpGroup requires >=2 devices");
    }
    if (I.n > kR1MaxWorld) {
        throw std::runtime_error("TpGroup: world=" + std::to_string(I.n) + " exceeds the fixed R1"
                                 " wire bound kR1MaxWorld=" + std::to_string(kR1MaxWorld) +
                                 " — widen the wire constant (with its cell arms) before asking"
                                 " for more ranks");
    }
    if (I.n == 2) {
        I.one_shot = std::make_unique<OneShotAllReduce>();
        I.one_shot_argmax = std::make_unique<OneShotArgmax>();
    }
    NCCL_CHECK(ncclGetUniqueId(&I.id));
    I.ranks.reserve(static_cast<std::size_t>(I.n));
    I.arenas.resize(static_cast<std::size_t>(I.n));

    for (int r = 0; r < I.n; ++r) {
        auto k = std::make_unique<Impl::Rank>();
        k->ctx = DeviceContext(options.devices[static_cast<std::size_t>(r)]);
        Impl::Rank* kp = k.get();
        I.ranks.push_back(std::move(k));

        kp->worker = std::make_unique<std::thread>([this, kp, r]() {
            cudaSetDevice(kp->ctx.device);
            std::unique_lock<std::mutex> lk(kp->m);
            while (true) {
                kp->cv_task.wait(lk, [&] { return kp->has_task || kp->stop; });
                if (kp->stop && !kp->has_task) {
                    return;
                }
                Task t = kp->task;
                kp->has_task   = false;
                kp->task_done  = false;
                lk.unlock();
                if (TPG_DEBUG()) std::fprintf(stderr, "[dbg] rank %d picked task %d\n", r, (int) t.type);

                bool op_ok = true;
                auto on_nccl = [&](ncclResult_t rc, const char* what) {
                    if (rc != ncclSuccess) {
                        op_ok = false;
                        NCCL_CHECK(rc);
                    }
                    (void) what;
                };

                switch (t.type) {
                    case TaskType::Init:
                        NCCL_CHECK(ncclCommInitRank(&kp->comm, this->size(), this->impl_->id, r));
                        break;
                    case TaskType::AllReduceBf16:
                        on_nccl(ncclAllReduce(t.ptr, t.ptr, t.count, ncclBfloat16, ncclSum, kp->comm,
                                              kp->ctx.stream), "ar_bf16");
                        break;
                    case TaskType::AllReduceF32:
                        on_nccl(ncclAllReduce(t.ptr, t.ptr, t.count, ncclFloat, ncclSum, kp->comm,
                                              kp->ctx.stream), "ar_f32");
                        break;
                    case TaskType::Send:
                        on_nccl(ncclSend(t.ptr, t.count, ncclBfloat16, t.peer, kp->comm, kp->ctx.stream),
                                "send");
                        break;
                    case TaskType::Recv:
                        on_nccl(ncclRecv(t.ptr, t.count, ncclBfloat16, t.peer, kp->comm, kp->ctx.stream),
                                "recv");
                        break;
                    case TaskType::Sync:
                        cudaStreamSynchronize(kp->ctx.stream);
                        break;
                    default:
                        break;
                }
                if (TPG_DEBUG()) std::fprintf(stderr, "[dbg] rank %d done task %d ok=%d\n", r, (int) t.type,
                                             op_ok ? 1 : 0);
                lk.lock();
                kp->task_done = true;
                kp->in_flight--;
                kp->cv_done.notify_all();
            }
        });
    }
    I.dispatch_all([](Impl::Rank& k, int) { k.task = Task{TaskType::Init, nullptr, 0, 0}; });
    I.wait_all();

    {
        std::vector<void*> warm(static_cast<std::size_t>(I.n), nullptr);
        std::vector<std::unique_ptr<DeviceArena>> temps;
        for (int r = 0; r < I.n; ++r) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(device_of(r));
            temps.push_back(std::make_unique<DeviceArena>(256));
            warm[static_cast<std::size_t>(r)] = temps.back()->alloc(DType::BF16, {8}).data;
            cudaMemsetAsync(warm[static_cast<std::size_t>(r)], 0, 8 * 2 ,
                            I.ranks[static_cast<std::size_t>(r)]->ctx.stream);
            cudaSetDevice(prev);
        }
        this->allreduce_bf16(warm, 8);
        temps.clear();
    }

    if (I.n > 2) {
        bool ok = true;
        for (int r = 0; r < I.n && ok; ++r) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(device_of(r));
            R1RankBuffers& b = I.r1[static_cast<std::size_t>(r)];
            ok = cudaMalloc(&b.send, r1_send_bytes(kR1MaxTokens)) == cudaSuccess &&
                 cudaMalloc(&b.recv, r1_recv_bytes(kR1MaxTokens, kR1MaxWorld)) == cudaSuccess &&
                 cudaHostAlloc(&b.conf_host, kR1ConfSlots * sizeof(float),
                               cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
            if (ok) {
                cudaMemset(b.send, 0, r1_send_bytes(kR1MaxTokens));
                cudaMemset(b.recv, 0, r1_recv_bytes(kR1MaxTokens, kR1MaxWorld));
                for (std::size_t s = 0; s < kR1ConfSlots; ++s) b.conf_host[s] = 0.0f;
                ok = cudaHostGetDevicePointer(reinterpret_cast<void**>(&b.conf_dev),
                                              static_cast<void*>(b.conf_host), 0) == cudaSuccess;
            }
            cudaSetDevice(prev);
        }
        if (!ok) {
            throw std::runtime_error("TpGroup: R1 staging allocation FAILED at world=" +
                                     std::to_string(I.n) + " (real allocator refused ~kB — report"
                                     " the number; not a budget)");
        }
        I.r1_staged = true;
    }
}

TpGroup::~TpGroup() {
    Impl& I = *impl_;
    I.dispatch_all([](Impl::Rank& k, int) {
        k.task = Task{TaskType::Shutdown, nullptr, 0, 0};
        k.stop = true;
    });
    I.wait_all();
    for (auto& k : I.ranks) {
        if (k->worker) {
            k->worker->join();
        }
        if (k->comm) {
            ncclCommDestroy(k->comm);
        }
        for (cudaEvent_t e : k->async_events) { if (e != nullptr) { cudaEventDestroy(e); } }
        for (cudaEvent_t e : k->async_ready) { if (e != nullptr) { cudaEventDestroy(e); } }
        if (k->comm_stream != nullptr) { cudaStreamDestroy(k->comm_stream); }
    }
    for (int r = 0; r < kR1MaxWorld; ++r) {
        R1RankBuffers& b = I.r1[static_cast<std::size_t>(r)];
        if (b.send) cudaFree(b.send);
        if (b.recv) cudaFree(b.recv);
        if (b.conf_host) cudaFreeHost(b.conf_host);
        b = R1RankBuffers{};
    }
}

int TpGroup::size() const noexcept { return impl_->n; }

DeviceContext& TpGroup::ctx(int rank) noexcept {
    return impl_->ranks[checked_rank_index(rank, impl_->ranks.size())]->ctx;
}
const DeviceContext& TpGroup::ctx(int rank) const noexcept {
    return impl_->ranks[checked_rank_index(rank, impl_->ranks.size())]->ctx;
}
cudaStream_t TpGroup::stream(int rank) const noexcept {
    return impl_->ranks[checked_rank_index(rank, impl_->ranks.size())]->ctx.stream;
}
int TpGroup::device_of(int rank) const noexcept {
    return impl_->ranks[checked_rank_index(rank, impl_->ranks.size())]->ctx.device;
}

DeviceArena& TpGroup::make_arena(int rank, std::size_t capacity_bytes) {
    Impl& I = *impl_;
    const std::size_t r = starlight::multi_gpu::checked_rank_index(rank, I.arenas.size());
    if (!I.arenas[r]) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device_of(rank));
        I.arenas[r] = std::make_unique<DeviceArena>(capacity_bytes);
        cudaSetDevice(prev);
    }
    return *I.arenas[r];
}
DeviceArena& TpGroup::arena(int rank) noexcept {
    return *impl_->arenas[starlight::multi_gpu::checked_rank_index(rank, impl_->arenas.size())];
}
bool TpGroup::has_arena(int rank) const noexcept {
    return impl_->arenas[starlight::multi_gpu::checked_rank_index(rank, impl_->arenas.size())] != nullptr;
}

void TpGroup::allreduce_bf16(const std::vector<void*>& per_rank_ptr, std::size_t n_elems) {
    Impl& I = *impl_;
    I.dispatch_all([&](Impl::Rank& k, int r) {
        k.task = Task{TaskType::AllReduceBf16, per_rank_ptr[static_cast<std::size_t>(r)], n_elems, 0};
    });
    I.wait_all();
}
void TpGroup::allreduce_f32(const std::vector<void*>& per_rank_ptr, std::size_t n_elems) {
    Impl& I = *impl_;
    I.dispatch_all([&](Impl::Rank& k, int r) {
        k.task = Task{TaskType::AllReduceF32, per_rank_ptr[static_cast<std::size_t>(r)], n_elems, 0};
    });
    I.wait_all();
}
void TpGroup::set_ar_l2_prefetch_hint(int rank, const L2PrefetchSegment* segments, int count) {
    (void)starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size());
    if (impl_->one_shot) { impl_->one_shot->set_l2_prefetch_hint(rank, segments, count); }
}

void TpGroup::set_ar_l2_prefetch_hint(int rank, const void* ptr, std::size_t bytes) {
    const L2PrefetchSegment seg{ptr, bytes};
    set_ar_l2_prefetch_hint(rank, &seg, 1);
}

void TpGroup::allreduce_local_bf16(int rank, void* local_ptr, std::size_t n_elems, void* residual_ptr) {
    Impl::Rank& k = *impl_->ranks[starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size())];
    if (impl_->one_shot && n_elems <= OneShotAllReduce::dispatch_cap()) {
        impl_->one_shot->allreduce_bf16(rank, local_ptr, n_elems, k.ctx.stream, residual_ptr);
        return;
    }
    if (impl_->one_shot) { impl_->one_shot->set_l2_prefetch_hint(rank, nullptr, 0); }
    NCCL_CHECK(ncclAllReduce(local_ptr, local_ptr, n_elems, ncclBfloat16, ncclSum, k.comm,
                             k.ctx.stream));
    if (residual_ptr != nullptr) {
        one_shot_axpy_bf16(residual_ptr, local_ptr, n_elems, k.ctx.stream);
    }
}
cudaEvent_t TpGroup::allreduce_local_bf16_async(int rank, void* local_ptr, std::size_t n_elems, void* residual_ptr) {
    Impl::Rank& k = *impl_->ranks[starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size())];
    if (k.comm_stream == nullptr) {
        int prev = 0;
        CUDA_CHECK(cudaGetDevice(&prev));
        CUDA_CHECK(cudaSetDevice(k.ctx.device));
        int lo = 0, hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&k.comm_stream, cudaStreamNonBlocking, hi));
        for (int i = 0; i < kAsyncEventRing; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&k.async_events[static_cast<std::size_t>(i)], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&k.async_ready[static_cast<std::size_t>(i)], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaSetDevice(prev));
    }
    const std::size_t slot = static_cast<std::size_t>(k.async_next);
    k.async_next           = (k.async_next + 1) % kAsyncEventRing;
    CUDA_CHECK(cudaEventRecord(k.async_ready[slot], k.ctx.stream));
    static const bool fault_drop_ready_edge = std::getenv("STARLIGHT_TP2_AR_OVERLAP_FAULT") != nullptr;
    if (!fault_drop_ready_edge) { CUDA_CHECK(cudaStreamWaitEvent(k.comm_stream, k.async_ready[slot], 0)); }
    if (impl_->one_shot) { impl_->one_shot->set_l2_prefetch_hint(rank, nullptr, 0); }
    NCCL_CHECK(ncclAllReduce(local_ptr, local_ptr, n_elems, ncclBfloat16, ncclSum, k.comm, k.comm_stream));
    if (residual_ptr != nullptr) { one_shot_axpy_bf16(residual_ptr, local_ptr, n_elems, k.comm_stream); }
    CUDA_CHECK(cudaEventRecord(k.async_events[slot], k.comm_stream));
    return k.async_events[slot];
}

void TpGroup::wait_event(int rank, cudaEvent_t ev) {
    Impl::Rank& k = *impl_->ranks[starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size())];
    CUDA_CHECK(cudaStreamWaitEvent(k.ctx.stream, ev, 0));
}

void TpGroup::allgather_local_bf16(int rank, void* local_ptr, std::size_t n_elems, void* out_ptr,
                                   std::size_t out_capacity_elems) {
    const int world = size();
    if (out_capacity_elems == 0 && world > 2) {
        throw std::out_of_range(
            "TpGroup::allgather_local_bf16: called at world=" + std::to_string(world) +
            " without out_capacity_elems, so the destination extent is UNVERIFIABLE and an"
            " allgather here writes sendcount x world into a buffer sized for two ranks. Pass the"
            " real capacity (this is the A-4 Class-2 derivation of shard/gather sizes); refusing"
            " is the capability answer, silently corrupting the arena is not.");
    }
    require_gather_capacity(world, n_elems,
                            out_capacity_elems ? out_capacity_elems
                                               : (n_elems * 2));
    Impl::Rank& k = *impl_->ranks[starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size())];
    NCCL_CHECK(ncclAllGather(local_ptr, out_ptr, n_elems, ncclBfloat16, k.comm,
                             k.ctx.stream));
}
void TpGroup::advance_one_shot_epoch(int rank, int epoch, cudaStream_t stream) {
    if (impl_->one_shot) {
        impl_->one_shot->advance_epoch(rank, epoch, stream);
    }
}
void TpGroup::reset_one_shot_step(int rank) {
    if (impl_->one_shot) {
        impl_->one_shot->reset_step(rank);
    }
    if (impl_->one_shot_argmax) {
        impl_->one_shot_argmax->reset_step(rank);
    }
}

void TpGroup::allreduce_argmax(int rank, const Tensor& logits, Tensor& out_token,
                              const int* draft_vocab_ids, cudaStream_t stream, bool emit_conf,
                              bool census) {
    if (impl_->one_shot_argmax) {
        require_argmax_transport(size(), true);
        impl_->one_shot_argmax->allreduce_argmax(rank, logits, out_token, draft_vocab_ids, stream,
                                                 emit_conf, census);
        return;
    }
    const int world = size();
    const bool r1_ready =
        impl_->r1_staged &&
        [&I = *impl_] { for (auto& k : I.ranks) if (!k->comm) return false; return true; }();
    require_argmax_transport(world,
                             argmax_route(world, false, r1_ready) ==
                                 ArgmaxRoute::Rccl);
    const int T = (logits.ne[1] > 1) ? logits.ne[1] : 1;
    r1_allreduce_argmax(impl_->ranks[checked_rank_index(rank, impl_->ranks.size())]->comm, rank,
                        world, logits.data, logits.ne[0], static_cast<std::size_t>(T),
                        draft_vocab_ids, out_token.data, emit_conf,
                        impl_->r1_step[checked_rank_index(rank, impl_->ranks.size())],
                        impl_->r1[checked_rank_index(rank, impl_->ranks.size())], stream);
    impl_->r1_step[checked_rank_index(rank, impl_->ranks.size())]++;
}
const MergedCensusRow* TpGroup::one_shot_argmax_merged_census_at(
    int rank, std::uint64_t step) {
    return impl_->one_shot_argmax ? impl_->one_shot_argmax->merged_census_at(rank, step)
                                  : nullptr;
}
float TpGroup::one_shot_argmax_last_conf(int rank) {
    if (impl_->one_shot_argmax) {
        return impl_->one_shot_argmax->last_conf(rank);
    }
    const std::size_t i = checked_rank_index(rank, impl_->ranks.size());
    const std::uint64_t step = impl_->r1_step[i];
    if (step == 0) {
        return 0.0f;
    }
    return r1_conf_at(impl_->r1[i].conf_host, step - 1, size());
}
float TpGroup::one_shot_argmax_conf(int rank) {
    if (impl_->one_shot_argmax) {
        return impl_->one_shot_argmax->conf_from_payloads(rank);
    }
    const std::size_t i = checked_rank_index(rank, impl_->ranks.size());
    const std::uint64_t step = impl_->r1_step[i];
    if (step == 0) {
        return 0.0f;
    }
    return r1_conf_at(impl_->r1[i].conf_host, step - 1, size());
}
float TpGroup::one_shot_argmax_conf_at(int rank, std::uint64_t step) {
    if (impl_->one_shot_argmax) {
        return impl_->one_shot_argmax->conf_from_payloads_at(rank, step);
    }
    const std::size_t i = checked_rank_index(rank, impl_->ranks.size());
    return r1_conf_at(impl_->r1[i].conf_host, step, size());
}
std::uint64_t TpGroup::one_shot_argmax_rank_step_now(int rank) {
    if (impl_->one_shot_argmax) {
        return impl_->one_shot_argmax->rank_step_now(rank);
    }
    return impl_->r1_step[checked_rank_index(rank, impl_->ranks.size())];
}
void TpGroup::advance_one_shot_argmax_epoch(int rank, int epoch, cudaStream_t stream) {
    (void)rank; (void)epoch; (void)stream;
}
void TpGroup::reset_one_shot_argmax_step(int rank) {
    if (impl_->one_shot_argmax) {
        impl_->one_shot_argmax->reset_step(rank);
        return;
    }
    impl_->r1_step[checked_rank_index(rank, impl_->ranks.size())] = 0;
}
void TpGroup::send(void* ptr, std::size_t bytes, int rank, int dst_rank) {
    Impl::Rank& k = *impl_->ranks[starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size())];
    {
        std::lock_guard<std::mutex> lk(k.m);
        if (k.in_flight != 0) {
            throw std::runtime_error("TpGroup::send: rank has a pending task; call synchronize_all()");
        }
        k.task      = Task{TaskType::Send, ptr, bytes / 2, dst_rank};
        k.has_task  = true;
        k.task_done = false;
        k.in_flight = 1;
        k.cv_task.notify_one();
    }
}
void TpGroup::recv(void* ptr, std::size_t bytes, int rank, int src_rank) {
    Impl::Rank& k = *impl_->ranks[starlight::multi_gpu::checked_rank_index(rank, impl_->ranks.size())];
    {
        std::lock_guard<std::mutex> lk(k.m);
        if (k.in_flight != 0) {
            throw std::runtime_error("TpGroup::recv: rank has a pending task; call synchronize_all()");
        }
        k.task      = Task{TaskType::Recv, ptr, bytes / 2, src_rank};
        k.has_task  = true;
        k.task_done = false;
        k.in_flight = 1;
        k.cv_task.notify_one();
    }
}
void TpGroup::synchronize_all() {
    Impl& I = *impl_;
    for (int r = 0; r < I.n; ++r) {
        Impl::Rank& k = *I.ranks[static_cast<std::size_t>(r)];
        std::unique_lock<std::mutex> lk(k.m);
        k.cv_done.wait(lk, [&] { return k.in_flight == 0; });
    }
    I.dispatch_all([](Impl::Rank& k, int) { k.task = Task{TaskType::Sync, nullptr, 0, 0}; });
    I.wait_all();
}

}
