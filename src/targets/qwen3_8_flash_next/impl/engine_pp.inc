struct Engine::Hop {
    static constexpr std::size_t kPieceDefault = std::size_t(8) << 20;
    std::size_t piece = kPieceDefault;
    struct Dir {
        int from_dev = -1, to_dev = -1;
        void* host[2] = {nullptr, nullptr};
        cudaEvent_t d2h[2] = {nullptr, nullptr};
        cudaEvent_t h2d[2] = {nullptr, nullptr};
        bool pending[2] = {false, false};
        ~Dir() {
            int prev = -1;
            const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
            for (int b = 0; b < 2; ++b) {
                if (pending[b] && h2d[b]) (void)cudaEventSynchronize(h2d[b]);
                if (d2h[b] && from_dev >= 0) { (void)cudaSetDevice(from_dev); (void)cudaEventDestroy(d2h[b]); }
                if (h2d[b] && to_dev >= 0) { (void)cudaSetDevice(to_dev); (void)cudaEventDestroy(h2d[b]); }
                if (host[b]) (void)cudaFreeHost(host[b]);
            }
            if (have_prev) (void)cudaSetDevice(prev);
        }
    } fwd, back;
    std::uint64_t hops = 0, bytes = 0;
    double ms = 0;
    int last_remote = -1;
    enum class FaultKind { kAdd, kFlip, kDrop, kThrow };
    long fault_hop = -1;
    FaultKind fault_kind = FaultKind::kAdd;
    int fault_bit = 23;
    bool verify = false;
    std::uint64_t verified = 0;
};

void Engine::attach_peer(Engine* peer) {
    if (peer_) fail("attach_peer: a peer is already attached");
    if (!peer || peer == this) fail("attach_peer: needs another engine");
    if (lb_ != 0 || !head_) fail("attach_peer: only the front stage (layer_begin 0, with the head) takes a peer");
    if (peer->peer_) fail("attach_peer: the peer has a peer of its own (exactly two stages)");
    if (peer->head_ || peer->lb_ != le_ || peer->le_ != cfg_.L)
        fail("attach_peer: the peer must own [" + std::to_string(le_) + ", " + std::to_string(cfg_.L) + ") without the head (it owns [" + std::to_string(peer->lb_) + ", " + std::to_string(peer->le_) + "), head " + (peer->head_ ? "true" : "false") + ")");
    if (peer->cfg_.stream_elems() != cfg_.stream_elems() || peer->cfg_.L != cfg_.L) fail("attach_peer: the two stages disagree about the model's geometry");
    if (peer->opt_.device == opt_.device)
        std::fprintf(stderr, "flash_next: pipeline split: BOTH stages on device %d (a test arrangement: it holds the dense weights and the caches twice)\n", opt_.device);
    auto hop = std::make_unique<Hop>();
    if (const char* e = std::getenv("STARLIGHT_FN_PP_FAULT"); e && e[0]) {
        char* end = nullptr;
        hop->fault_hop = std::strtol(e, &end, 10);
        if (end == e || hop->fault_hop < 0) fail("STARLIGHT_FN_PP_FAULT must be \"<hop index>[:add|:flip|:drop|:throw]\"");
        if (*end == ':') {
            if (std::strcmp(end + 1, "drop") == 0) hop->fault_kind = Hop::FaultKind::kDrop;
            else if (std::strcmp(end + 1, "flip") == 0) hop->fault_kind = Hop::FaultKind::kFlip;
            else if (std::strcmp(end + 1, "throw") == 0) hop->fault_kind = Hop::FaultKind::kThrow;
            else if (std::strcmp(end + 1, "add") != 0) fail("STARLIGHT_FN_PP_FAULT must be \"<hop index>[:add|:flip|:drop|:throw]\"");
        } else if (*end != '\0') {
            fail("STARLIGHT_FN_PP_FAULT must be \"<hop index>[:add|:flip|:drop|:throw]\"");
        }
        if (const char* bb = std::getenv("STARLIGHT_FN_PP_FAULT_BIT"); bb && bb[0]) hop->fault_bit = std::atoi(bb) & 31;
        std::fprintf(stderr, "flash_next: pipeline split: FAULT INJECTION armed: %s at hop %ld%s -- a test of the equal-stream cell, never a serving configuration\n",
                     hop->fault_kind == Hop::FaultKind::kDrop ? "drop" : hop->fault_kind == Hop::FaultKind::kFlip ? "flip" : hop->fault_kind == Hop::FaultKind::kThrow ? "throw (a stage failure, once)" : "add 1.0", hop->fault_hop,
                     hop->fault_kind == Hop::FaultKind::kFlip ? (" (bit " + std::to_string(hop->fault_bit) + ")").c_str() : "");
    }
    if (const char* e = std::getenv("STARLIGHT_FN_PP_PIECE_KIB"); e && e[0]) {
        const long kib = std::atol(e);
        if (kib < 4 || kib > 65536) fail("STARLIGHT_FN_PP_PIECE_KIB must be 4..65536");
        hop->piece = std::size_t(kib) << 10;
    }
    if (const char* e = std::getenv("STARLIGHT_FN_PP_VERIFY"); e && e[0] && std::strcmp(e, "0") != 0) {
        hop->verify = true;
        std::fprintf(stderr, "flash_next: pipeline split: STARLIGHT_FN_PP_VERIFY on -- every hop is read back at both ends and compared byte for byte (a debug check, slow)\n");
    }
    auto setup = [&](Hop::Dir& d, int from, int to) {
        d.from_dev = from;
        d.to_dev = to;
        for (int b = 0; b < 2; ++b) {
            cuda_ok(cudaHostAlloc(&d.host[b], hop->piece, cudaHostAllocPortable), "pipeline hop: pinned buffer");
            { DevScope ds(from); cuda_ok(cudaEventCreateWithFlags(&d.d2h[b], cudaEventDisableTiming), "pipeline hop: event"); }
            { DevScope ds(to); cuda_ok(cudaEventCreateWithFlags(&d.h2d[b], cudaEventDisableTiming), "pipeline hop: event"); }
        }
    };
    setup(hop->fwd, opt_.device, peer->opt_.device);
    setup(hop->back, peer->opt_.device, opt_.device);
    {
        DevScope ds(peer->opt_.device);
        peer->hop_x_ = DeviceBuffer(std::size_t(kT) * std::size_t(cfg_.stream_elems()) * sizeof(float));
    }
    hop_ = std::move(hop);
    peer_ = peer;
    std::fprintf(stderr, "flash_next: pipeline split: front stage = layers [%d, %d) + the head on device %d, tail stage = layers [%d, %d) on device %d; streams hop through pinned host memory (%zu KiB x 2 pieces per direction)\n",
                 lb_, le_, opt_.device, peer->lb_, peer->le_, peer->opt_.device, hop_->piece >> 10);
}

void Engine::pp_hop(Engine& from, const void* src, Engine& to, void* dst, std::size_t bytes) {
    Hop& h = *hop_;
    Hop::Dir& d = &from == this ? h.fwd : h.back;
    const double t0 = now_ms();
    const std::size_t P = h.piece, n = (bytes + P - 1) / P;
    const char* s = static_cast<const char*>(src);
    char* t = static_cast<char*>(dst);
    for (std::size_t k = 0; k <= n; ++k) {
        if (k < n) {
            const int b = static_cast<int>(k & 1);
            const std::size_t off = k * P, len = std::min(P, bytes - off);
            if (d.pending[b]) {
                cuda_ok(cudaEventSynchronize(d.h2d[b]), "pipeline hop: wait for the pinned buffer");
                d.pending[b] = false;
            }
            DevScope ds(d.from_dev);
            cuda_ok(cudaMemcpyAsync(d.host[b], s + off, len, cudaMemcpyDeviceToHost, from.stream_), "pipeline hop: D2H");
            cuda_ok(cudaEventRecord(d.d2h[b], from.stream_), "pipeline hop: event");
        }
        if (k >= 1) {
            const std::size_t j = k - 1, off = j * P, len = std::min(P, bytes - off);
            const int b = static_cast<int>(j & 1);
            cuda_ok(cudaEventSynchronize(d.d2h[b]), "pipeline hop: wait for the D2H");
            const bool faulted = h.fault_hop >= 0 && static_cast<long>(h.hops) == h.fault_hop && j == 0;
            if (faulted && h.fault_kind == Hop::FaultKind::kAdd) *static_cast<float*>(d.host[b]) += 1.0f;
            if (faulted && h.fault_kind == Hop::FaultKind::kFlip) *static_cast<std::uint32_t*>(d.host[b]) ^= std::uint32_t(1) << h.fault_bit;
            if (faulted && h.fault_kind == Hop::FaultKind::kDrop) continue;
            if (faulted && h.fault_kind == Hop::FaultKind::kThrow) {
                h.fault_hop = -1;
                fail("pipeline hop " + std::to_string(h.hops) + " (" + (&from == this ? "front -> tail" : "tail -> front") + "): injected stage failure (STARLIGHT_FN_PP_FAULT=...:throw)");
            }
            DevScope ds(d.to_dev);
            cuda_ok(cudaMemcpyAsync(t + off, d.host[b], len, cudaMemcpyHostToDevice, to.stream_), "pipeline hop: H2D");
            cuda_ok(cudaEventRecord(d.h2d[b], to.stream_), "pipeline hop: event");
            d.pending[b] = true;
        }
    }
    if (h.verify) {
        std::vector<char> a(bytes), b(bytes);
        { DevScope ds(d.from_dev); cuda_ok(cudaStreamSynchronize(from.stream_), "pipeline hop verify: sync"); cuda_ok(cudaMemcpy(a.data(), src, bytes, cudaMemcpyDeviceToHost), "pipeline hop verify: read the source"); }
        { DevScope ds(d.to_dev); cuda_ok(cudaStreamSynchronize(to.stream_), "pipeline hop verify: sync"); cuda_ok(cudaMemcpy(b.data(), dst, bytes, cudaMemcpyDeviceToHost), "pipeline hop verify: read the destination"); }
        if (std::memcmp(a.data(), b.data(), bytes) != 0) {
            std::size_t at = 0;
            while (a[at] == b[at]) ++at;
            std::uint32_t wa = 0, wb = 0;
            std::memcpy(&wa, a.data() + (at & ~std::size_t(3)), 4);
            std::memcpy(&wb, b.data() + (at & ~std::size_t(3)), 4);
            fail("pipeline hop " + std::to_string(h.hops) + " (" + (&from == this ? "front -> tail" : "tail -> front") + ", " + std::to_string(bytes) + " bytes): the destination differs from the source, first at byte " +
                 std::to_string(at) + " (word " + std::to_string(at / 4) + ": source 0x" + [&] { char x[16]; std::snprintf(x, sizeof x, "%08x", wa); return std::string(x); }() + ", destination 0x" +
                 [&] { char x[16]; std::snprintf(x, sizeof x, "%08x", wb); return std::string(x); }() + ")");
        }
        h.verified += 1;
    }
    h.hops += 1;
    h.bytes += bytes;
    h.ms += now_ms() - t0;
}

void Engine::pp_remote_layer(int i, float* x, int T, int pos0, LayerTrace* tr) {
    Engine& B = *peer_;
    Hop& h = *hop_;
    if (i < B.lb_ || i >= B.le_) fail("layer " + std::to_string(i) + " is not a layer of the pipeline's tail stage [" + std::to_string(B.lb_) + ", " + std::to_string(B.le_) + ")");
    if (i == B.lb_) {
        pp_hop(*this, x, B, B.hop_x_.data(), std::size_t(T) * std::size_t(cfg_.stream_elems()) * sizeof(float));
    } else if (h.last_remote + 1 != i) {
        fail("pipeline tail: layer " + std::to_string(i) + " called after layer " + std::to_string(h.last_remote) + " (the tail's layers run in order, from " + std::to_string(B.lb_) + ")");
    }
    h.last_remote = i;
    {
        DevScope ds(B.opt_.device);
        B.layer(i, B.hop_x_.as<float>(), T, pos0, tr);
    }
    if (i + 1 == cfg_.L) {
        pp_hop(B, B.hop_x_.data(), *this, x, std::size_t(T) * std::size_t(cfg_.stream_elems()) * sizeof(float));
        h.last_remote = -1;
    }
}

void Engine::pp_chunk_tail(int C, int pos0) {
    Engine& B = *peer_;
    if (!B.ck_) fail("prefill_chunk: the pipeline's tail stage has no chunk scratch (enable_chunk_prefill on the front stage sets up both)");
    if (C > B.ck_->cap) fail("prefill_chunk: the tail stage's chunk capacity is " + std::to_string(B.ck_->cap) + " tokens, this chunk has " + std::to_string(C) + " (prefill_begin returns the smaller of the two)");
    const std::size_t bytes = std::size_t(C) * std::size_t(cfg_.stream_elems()) * sizeof(float);
    float* xa = ck_->x.as<float>();
    float* xb = B.ck_->x.as<float>();
    pp_hop(*this, xa, B, xb, bytes);
    {
        DevScope ds(B.opt_.device);
        B.pp_chunk_layers(C, pos0);
    }
    pp_hop(B, xb, *this, xa, bytes);
}

void Engine::pp_chunk_layers(int C, int pos0) {
    if (!ck_) fail("pp_chunk_layers: chunked prefill is not enabled on this stage");
    auto& c = *ck_;
    if (C < 1 || C > c.cap) fail("pp_chunk_layers: C must be 1.." + std::to_string(c.cap));
    if (pos0 < 0 || pos0 + C > opt_.max_ctx) fail("pp_chunk_layers: positions exceed max_ctx");
    if (trace_ || ps_) fail("pp_chunk_layers: not available with a layer trace or STARLIGHT_FN_PREDICT_STATS");
    kv_tail_ensure(pos0 + C);
    const double t0 = now_ms();
    c.pend_inj = false;
    for (int i = lb_; i < le_; ++i) {
        if (pg_) layer_chunk_gemm(i, C, pos0);
        else layer_chunk(i, C, pos0);
    }
    if (c.pend_inj) {
        inject(c.x.as<float>(), c.moe_out.as<float>(), c.inj.as<float>(), C);
        c.pend_inj = false;
    }
    c.st.chunks += 1;
    c.st.tokens += std::uint64_t(C);
    c.st.ms_total += now_ms() - t0;
    chunk_trace(C, pos0, t0);
}

std::string Engine::pp_stats_line() const {
    if (!peer_ || !hop_) return std::string();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf, "pipeline split: %llu hops, %.1f MiB moved, %.2f ms in the hop code (%.1f us per hop)", static_cast<unsigned long long>(hop_->hops), double(hop_->bytes) / 1048576.0, hop_->ms,
                          hop_->hops ? 1000.0 * hop_->ms / double(hop_->hops) : 0.0);
    if (hop_->verify && n > 0 && std::size_t(n) < sizeof buf) std::snprintf(buf + n, sizeof buf - std::size_t(n), "; %llu hops read back and compared byte for byte, all equal", static_cast<unsigned long long>(hop_->verified));
    return std::string(buf);
}

bool Engine::logits_chain_on() const {
    static const bool v = [] {
        const char* e = std::getenv("STARLIGHT_FN_LOGITS_CHAIN");
        return e && e[0] && std::strcmp(e, "0") != 0;
    }();
    return v;
}

void Engine::logits_chain_fold(const float* logits_dev, int T) {
    const std::size_t V = static_cast<std::size_t>(cfg_.vocab);
    std::vector<float> h(V * static_cast<std::size_t>(T));
    cuda_ok(cudaStreamSynchronize(stream_), "logits chain: sync");
    cuda_ok(cudaMemcpy(h.data(), logits_dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "logits chain: D2H");
    for (int r = 0; r < T; ++r) {
        std::uint64_t f = 1469598103934665603ULL;
        for (std::size_t i = 0; i < V; ++i) {
            std::uint32_t u;
            std::memcpy(&u, &h[static_cast<std::size_t>(r) * V + i], sizeof u);
            f = (f ^ u) * 1099511628211ULL;
        }
        lchain_hash_ = lchain_hash_ * 1099511628211ULL + f;
        lchain_rows_ += 1;
    }
}

std::string Engine::logits_chain_line() const {
    if (!logits_chain_on()) return std::string();
    char buf[96];
    std::snprintf(buf, sizeof buf, "logits chain fnv64 %016llx rows %llu", static_cast<unsigned long long>(lchain_hash_), static_cast<unsigned long long>(lchain_rows_));
    return std::string(buf);
}

bool Engine::pipe_stage_ensure(std::size_t bytes) {
    if (pipe_stage_ && pipe_stage_->bytes >= bytes) return true;
    auto ns = std::make_unique<PipeStage>();
    try {
        for (int b = 0; b < 2; ++b) {
            ns->fwd[b] = PinnedArray<std::uint8_t>(bytes);
            ns->back[b] = PinnedArray<std::uint8_t>(bytes);
        }
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "flash_next: pipelined prefill: no pinned staging of 4 x %.0f MiB (%s); this prompt's chunks run one after the other\n", double(bytes) / 1048576.0, e.what());
        return false;
    }
    ns->bytes = bytes;
    pipe_stage_ = std::move(ns);
    return true;
}

void Engine::pipe_worker_main() {
    PipeRun& P = *pipe_;
    Engine& B = *peer_;
    try {
        cuda_ok(cudaSetDevice(B.opt_.device), "pipelined prefill worker: device");
        const std::size_t S = std::size_t(cfg_.stream_elems());
        for (;;) {
            PipeRun::Job job;
            {
                std::unique_lock<std::mutex> lk(P.mu);
                P.cv.wait(lk, [&] { return P.stop || !P.jobs.empty(); });
                if (P.jobs.empty()) return;
                job = P.jobs.front();
                P.jobs.pop_front();
            }
            const double t0 = now_ms();
            const std::size_t bytes = std::size_t(job.C) * S * sizeof(float);
            const int slot = job.idx & 1;
            B.hist_append(job.tokens, job.C);
            float* xb = B.ck_->x.as<float>();
            cuda_ok(cudaMemcpyAsync(xb, pipe_stage_->fwd[slot].data(), bytes, cudaMemcpyHostToDevice, B.stream_), "pipelined prefill: tail H2D");
            StateSnapshot ts;
            if (job.snap && B.sab("pipe_snap_stale")) B.snap_layers(ts);
            B.pp_chunk_layers(job.C, job.pos0);
            if (!B.sab("pipe_stale_tail")) cuda_ok(cudaMemcpyAsync(pipe_stage_->back[slot].data(), xb, bytes, cudaMemcpyDeviceToHost, B.stream_), "pipelined prefill: tail D2H");
            cuda_ok(cudaStreamSynchronize(B.stream_), "pipelined prefill: tail sync");
            if (job.snap && !B.sab("pipe_snap_stale")) B.snap_layers(ts);
            {
                std::lock_guard<std::mutex> lk(P.mu);
                if (job.snap) P.tail_snaps.emplace(job.idx, std::move(ts));
                P.done = job.idx + 1;
                P.ms_tail += now_ms() - t0;
            }
            P.cv.notify_all();
        }
    } catch (const std::exception& e) {
        {
            std::lock_guard<std::mutex> lk(P.mu);
            P.failed = true;
            P.what = e.what();
        }
        P.cv.notify_all();
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(P.mu);
            P.failed = true;
            P.what = "unknown exception";
        }
        P.cv.notify_all();
    }
}

void Engine::prefill_chunk_pipe(const std::int32_t* tokens, int C, int pos0, float* x_last, int* T_last, bool last, bool want_snap) {
    PipeRun& P = *pipe_;
    Engine& B = *peer_;
    const std::int32_t* hint_tok = ple_hint_tok_;
    const int hint_n = ple_hint_n_;
    ple_hint_tok_ = nullptr;
    ple_hint_n_ = 0;
    if (!ck_ || !B.ck_) fail("prefill_chunk: chunked prefill is not enabled on both stages");
    auto& c = *ck_;
    const int S = cfg_.stream_elems();
    const std::size_t bytes = std::size_t(C) * std::size_t(S) * sizeof(float);
    if (C < 1 || C > c.cap || C > B.ck_->cap) fail("prefill_chunk: C must be 1.." + std::to_string(std::min(c.cap, B.ck_->cap)));
    if (pos0 < 0 || pos0 + C > opt_.max_ctx) fail("prefill_chunk: positions " + std::to_string(pos0) + ".." + std::to_string(pos0 + C - 1) + " exceed max_ctx " + std::to_string(opt_.max_ctx));
    if (trace_ || ps_) fail("prefill_chunk: not available with a layer trace or STARLIGHT_FN_PREDICT_STATS");
    if (!c.xr.data() || c.xr.size() < bytes || !pipe_stage_ || pipe_stage_->bytes < bytes) fail("prefill_chunk: the pipelined run has no result buffer / staging for a chunk of " + std::to_string(C) + " rows");
    if (!P.running) {
        {
            std::lock_guard<std::mutex> lk(P.mu);
            P.stop = false;
        }
        P.th = std::thread([this] { pipe_worker_main(); });
        P.running = true;
    }
    P.x_last = x_last;
    kv_tail_ensure(pos0 + C);
    const double t0 = now_ms();
    float* x = c.x.as<float>();
    ple_pf_embed_ = false;
    for (int s0 = 0; s0 < C; s0 += kT) embed(tokens + s0, std::min(kT, C - s0), x + std::size_t(s0) * S);
    ple_pf_embed_ = true;
    if (ple_ahead_enabled() && pg_ && ple_table_ && !cfg_.ple_layers.empty()) ple_ahead_roll(C, pos0, hint_tok, hint_n);
    else ple_prefetch_chunk(C, pos0);
    c.pend_inj = false;
    for (int i = lb_; i < le_; ++i) {
        if (pg_) layer_chunk_gemm(i, C, pos0);
        else layer_chunk(i, C, pos0);
    }
    if (c.pend_inj) {
        inject(x, c.moe_out.as<float>(), c.inj.as<float>(), C);
        c.pend_inj = false;
    }
    if (pg_ && pg_->ple_cur) pg_->ple_cur->pos0 = -1;
    const double t1 = now_ms();
    chunk_trace(C, pos0, t0);
    PipeRun::Rec rec;
    rec.tokens = tokens;
    rec.C = C;
    rec.pos0 = pos0;
    rec.idx = P.issued;
    rec.Tl = C - ((C - 1) / kT) * kT;
    rec.snap = want_snap && static_cast<bool>(ckpt_sink_);
    if (rec.snap) {
        snap_hist(rec.front);
        snap_layers(rec.front);
    }
    const int slot = rec.idx & 1;
    cuda_ok(cudaMemcpyAsync(pipe_stage_->fwd[slot].data(), x, bytes, cudaMemcpyDeviceToHost, stream_), "pipelined prefill: front D2H");
    cuda_ok(cudaStreamSynchronize(stream_), "pipelined prefill: front sync");
    {
        PipeRun::Job job;
        job.tokens = tokens;
        job.C = C;
        job.pos0 = pos0;
        job.idx = rec.idx;
        job.snap = rec.snap;
        std::lock_guard<std::mutex> lk(P.mu);
        if (P.failed) {
            const std::string w = P.what;
            fail("pipelined prefill: the tail stage failed: " + w);
        }
        P.jobs.push_back(job);
    }
    P.cv.notify_all();
    P.issued += 1;
    *T_last = rec.Tl;
    P.recs.push_back(std::move(rec));
    const double t2 = now_ms();
    P.ms_front += t1 - t0;
    P.ms_hand += t2 - t1;
    P.chunks += 1;
    P.rows += C;
    while (!P.recs.empty() && (last || P.recs.size() > 1)) pipe_consume_one(x_last);
    c.st.chunks += 1;
    c.st.tokens += std::uint64_t(C);
    c.st.ms_total += now_ms() - t0;
    if (last) pipe_stop(true);
}

void Engine::pipe_consume_one(float* x_last) {
    PipeRun& P = *pipe_;
    if (P.recs.empty()) return;
    PipeRun::Rec rec = std::move(P.recs.front());
    P.recs.pop_front();
    const double t0 = now_ms();
    StateSnapshot tail;
    {
        std::unique_lock<std::mutex> lk(P.mu);
        if (!sab("pipe_nowait")) P.cv.wait(lk, [&] { return P.done > rec.idx || P.failed; });
        if (P.failed) {
            const std::string w = P.what;
            lk.unlock();
            fail("pipelined prefill: the tail stage failed: " + w);
        }
        if (rec.snap) {
            auto it = P.tail_snaps.find(rec.idx);
            if (it == P.tail_snaps.end()) fail("pipelined prefill: the tail's snapshot of chunk " + std::to_string(rec.idx) + " is missing");
            tail = std::move(it->second);
            P.tail_snaps.erase(it);
        }
    }
    const double t1 = now_ms();
    P.ms_wait += t1 - t0;
    const int S = cfg_.stream_elems();
    auto& c = *ck_;
    const std::size_t bytes = std::size_t(rec.C) * std::size_t(S) * sizeof(float);
    float* xr = c.xr.as<float>();
    cuda_ok(cudaMemcpyAsync(xr, pipe_stage_->back[rec.idx & 1].data(), bytes, cudaMemcpyHostToDevice, stream_), "pipelined prefill: result H2D");
    if (mtp_ && mtp_auto_) mtp_chunk_history(xr, rec.tokens, rec.C, rec.pos0);
    if (x_last) cuda_ok(cudaMemcpyAsync(x_last, xr + std::size_t(rec.C - rec.Tl) * S, std::size_t(rec.Tl) * S * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "chunk x_last");
    P.consumed += 1;
    if (rec.snap) {
        snap_head(rec.front);
        for (auto& kv : tail.layers) rec.front.layers.emplace(kv.first, std::move(kv.second));
        ckpt_sink_(rec.pos0 + rec.C, std::move(rec.front));
    }
    P.ms_consume += now_ms() - t1;
}

void Engine::pipe_drain_all() {
    if (!pipe_) return;
    while (!pipe_->recs.empty()) pipe_consume_one(pipe_->x_last);
}

void Engine::pipe_stop(bool drain) {
    if (!pipe_) return;
    PipeRun& P = *pipe_;
    std::exception_ptr err;
    if (drain && P.running) {
        try {
            pipe_drain_all();
        } catch (...) {
            err = std::current_exception();
        }
    }
    if (P.running) {
        {
            std::lock_guard<std::mutex> lk(P.mu);
            P.stop = true;
            if (!drain || err) P.jobs.clear();
        }
        P.cv.notify_all();
        P.th.join();
        P.running = false;
        if (!drain || err) {
            P.recs.clear();
            if (stream_) (void)cudaStreamSynchronize(stream_);
            if (peer_ && peer_->stream_) { DevScope ds(peer_->opt_.device); (void)cudaStreamSynchronize(peer_->stream_); }
        }
        if (drain && !err && P.chunks > 0) {
            std::fprintf(stderr, "flash_next: pipelined prefill: %d chunks, %d rows in %.0f ms; front stage: layers %.0f ms, hand-over %.0f ms, waited for the tail %.0f ms, consuming %.0f ms; tail stage busy %.0f ms\n", P.chunks, P.rows,
                         now_ms() - P.t_begin, P.ms_front, P.ms_hand, P.ms_wait, P.ms_consume, P.ms_tail);
            P.chunks = 0;
        }
    }
    if (err) std::rethrow_exception(err);
}

void Engine::prefill_flush() { pipe_stop(true); }
