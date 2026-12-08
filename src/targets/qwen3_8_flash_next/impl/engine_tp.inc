#if defined(STARLIGHT_FN_CUDA_TP2)

Engine::Tp::~Tp() {
    {
        std::lock_guard<std::mutex> g(mu);
        stop = true;
    }
    cv.notify_all();
    if (th.joinable()) th.join();
    if (owns_x && ev_x) { DevScope ds(dev_x); (void)cudaEventDestroy(ev_x); }
    if (ev_done) { DevScope ds(dev_done); (void)cudaEventDestroy(ev_done); }
    if (lm_ev_q) { DevScope ds(lm_dev_q); (void)cudaEventDestroy(lm_ev_q); }
    if (lm_ev_r) { DevScope ds(lm_dev_r); (void)cudaEventDestroy(lm_ev_r); }
    if (dev_cs >= 0) {
        DevScope ds(dev_cs);
        if (cs) (void)cudaStreamSynchronize(cs);
        for (cudaEvent_t e : ring) (void)cudaEventDestroy(e);
        for (cudaEvent_t e : mx_ev) (void)cudaEventDestroy(e);
        if (cs) (void)cudaStreamDestroy(cs);
    }
}

bool Engine::tp_ready() const { return tp_ && tp_->chan; }

bool Engine::tp_owns(int layer, int e) const { return tp_->own[static_cast<std::size_t>(layer) * static_cast<std::size_t>(cfg_.NE) + static_cast<std::size_t>(e)] == tp_rank_; }

std::string Engine::tp_stats_line() const {
    if (!tp_ || tp_rank_ != 0 || !tp_->chan) return {};
    return "tp2: " + std::to_string(tp_->windows) + " windows, " + std::to_string(tp_->chunks) + " prefill chunks, " + std::to_string(tp_->exchanges) + " exchange launches per rank" +
           (tp_->lm_on ? ", " + std::to_string(tp_->lm_calls) + " split LM head calls (rank 0 waited " + std::to_string(static_cast<long>(tp_->lm_wait_ms * 1000.0)) + " us in all for rank 1's worker)" : std::string()) +
           (tp_->k8_on && tp_->other ? ", K8: " + std::to_string(tp_->k8_calls) + " draft steps on rank 0's rows, " + std::to_string(tp_->other->tp_->k8_calls) + " on rank 1's" +
                                           (tp_->k8_check > 0 ? " (compared with the exact head: rank 0 " + std::to_string(tp_->k8_checked) + " checked / " + std::to_string(tp_->k8_miss) + " argmax misses, rank 1 " +
                                                                    std::to_string(tp_->other->tp_->k8_checked) + " checked / " + std::to_string(tp_->other->tp_->k8_miss) + " misses)" : std::string())
                                     : std::string());
}

static bool tp_ple_hint_enabled() {
    static const bool v = [] { const char* e = std::getenv("STARLIGHT_FN_TP_PLE_HINT"); return !(e && e[0] == '0'); }();
    return v;
}

void Engine::attach_tp_peer(Engine* peer) {
    if (tp_world_ != 2 || tp_rank_ != 0 || !tp_) fail("attach_tp_peer: this engine is not tensor-split rank 0 (EngineOptions tp_world 2, tp_rank 0)");
    if (!peer || peer == this || peer->tp_world_ != 2 || peer->tp_rank_ != 1 || !peer->tp_) fail("attach_tp_peer: the peer is not tensor-split rank 1 (EngineOptions tp_world 2, tp_rank 1, head false)");
    if (peer_ || tp_->chan) fail("attach_tp_peer: already attached");
    if (peer->opt_.device == opt_.device) fail("attach_tp_peer: the two ranks need two different devices");
    if (car_on_ != peer->car_on_) fail("a tensor split: the two ranks disagree about cache-aware routing (STARLIGHT_FN_CAR) -- one would bias its router and the other not");
    if (car_on_ && cfg_.L > Tp::CarSync::kLayers) fail("a tensor split with cache-aware routing supports at most " + std::to_string(Tp::CarSync::kLayers) + " layers");
    if (pf_side_ || peer->pf_side_) fail("a tensor split cannot run the side-stream prediction chain (STARLIGHT_FN_PF_SIDE)");
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_passes_ != peer->loop_passes_ || opt_.loop_adapter_path != peer->opt_.loop_adapter_path ||
        std::fabs(loop_cd_omega_ - peer->loop_cd_omega_) > 1e-6f) {
        fail("attach_tp_peer: ranks disagree on loop_adapter / loop_passes / loop_cd_omega");
    }
#endif
    std::string why;
    std::unique_ptr<tp::Channel> chan = tp::Channel::create(opt_.device, peer->opt_.device, tp::kChunkCap, &why);
    if (!chan) fail("attach_tp_peer: the two devices cannot exchange partial sums (" + why + ")");
    Tp& a = *tp_;
    Tp& b = *peer->tp_;
    const std::size_t NE = static_cast<std::size_t>(cfg_.NE), L = static_cast<std::size_t>(cfg_.L);
    a.own.assign(L * NE, 0);
    for (std::size_t l = 0; l < L; ++l)
        for (std::size_t e = 0; e < NE; ++e) a.own[l * NE + e] = static_cast<std::uint8_t>(e & 1u);
    b.own = a.own;
    static const bool xchg16 = [] {
        const char* e = std::getenv("STARLIGHT_FN_TP_XCHG16");
        return !(e && e[0] == '0');
    }();
    static const bool overlap = [] {
        const char* e = std::getenv("STARLIGHT_FN_TP_OVERLAP");
        return !(e && e[0] == '0');
    }();
    static const int look = [] {
        const char* e = std::getenv("STARLIGHT_FN_TP_LOOK");
        return e && e[0] ? std::max(0, std::atoi(e)) : 2;
    }();
    for (Engine* eng : {this, peer}) {
        DevScope ds(eng->opt_.device);
        eng->tp_->own_dev = DeviceBuffer(eng->tp_->own.size());
        cuda_ok(cudaMemcpy(eng->tp_->own_dev.data(), eng->tp_->own.data(), eng->tp_->own.size(), cudaMemcpyHostToDevice), "tp: ownership table");
        Tp& t = *eng->tp_;
        int prio_lo = 0, prio_hi = 0;
        cuda_ok(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi), "tp: stream priority range");
        cuda_ok(cudaStreamCreateWithPriority(&t.cs, cudaStreamNonBlocking, prio_hi), "tp: comm stream");
        t.dev_cs = eng->opt_.device;
        t.ring.resize(Tp::kRing);
        for (auto& e : t.ring) cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "tp: ring event");
        t.mx_ev.resize(Tp::kMaxBlk);
        for (auto& e : t.mx_ev) cuda_ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "tp: moe block event");
        t.xchg16 = xchg16;
        t.overlap = overlap;
        t.look = look;
    }
    std::fprintf(stderr, "flash_next: tensor split: exchange schedule: overlap %s (STARLIGHT_FN_TP_OVERLAP=0: every exchange of a chunk pass waits in stream order), MoE look-ahead %d block(s) (STARLIGHT_FN_TP_LOOK; 0 = all of a layer's blocks at once), MoE partials cross as fp%d (STARLIGHT_FN_TP_XCHG16=0: fp32)\n",
                 overlap ? "ON" : "OFF", look, xchg16 ? 16 : 32);
    std::fprintf(stderr, "flash_next: tensor split: PLE lookahead for rank 1: %s (STARLIGHT_FN_TP_PLE_HINT=0: rank 1 gathers a chunk's PLE rows at the top of its own pass)\n", tp_ple_hint_enabled() ? "ON" : "OFF");
    {
        DevScope ds(opt_.device);
        cuda_ok(cudaEventCreateWithFlags(&a.ev_x, cudaEventDisableTiming), "tp: event");
        a.owns_x = true;
        a.dev_x = b.dev_x = opt_.device;
        b.ev_x = a.ev_x;
    }
    {
        DevScope ds(peer->opt_.device);
        cuda_ok(cudaEventCreateWithFlags(&b.ev_done, cudaEventDisableTiming), "tp: event");
        b.dev_done = peer->opt_.device;
        b.x = DeviceBuffer(static_cast<std::size_t>(kT) * static_cast<std::size_t>(cfg_.stream_elems()) * sizeof(float));
        cuda_ok(cudaMemset(b.x.data(), 0, b.x.size()), "tp: zero rank 1's streams");
    }
    if (a.lm_planned != b.lm_planned || a.lm_v0 != b.lm_v0) fail("attach_tp_peer: the two ranks disagree about the split LM head (STARLIGHT_FN_TP_LMSPLIT)");
    if (a.lm_planned) {
        const std::size_t V = static_cast<std::size_t>(cfg_.vocab), V0 = static_cast<std::size_t>(a.lm_v0), V1 = V - V0;
        if (V0 < 1 || V1 < 1 || !b.lm_half.d || b.lm_half.n_out != static_cast<int>(V1) || !globals_ || globals_->lm_head.n_out != static_cast<int>(V0)) fail("attach_tp_peer: the split LM head's rows do not add up to the vocabulary");
        {
            DevScope ds(opt_.device);
            a.lm_tmp = DeviceBuffer(static_cast<std::size_t>(kT) * V0 * sizeof(float));
            a.lm_in = DeviceBuffer(static_cast<std::size_t>(kT) * V1 * sizeof(float));
            cuda_ok(cudaEventCreateWithFlags(&a.lm_ev_q, cudaEventDisableTiming), "tp lm: event");
            a.lm_dev_q = opt_.device;
            a.lm_keys_in = DeviceBuffer(static_cast<std::size_t>(kT) * k::kTopkMax * sizeof(unsigned long long));
            a.lm_keys0 = DeviceBuffer(static_cast<std::size_t>(kT) * k::kTopkMax * sizeof(unsigned long long));
        }
        {
            DevScope ds(peer->opt_.device);
            b.lm_tmp = DeviceBuffer(static_cast<std::size_t>(kT) * V1 * sizeof(float));
            b.lm_q8 = DeviceBuffer(bk::native_q8_1_bytes(cfg_.D, kT));
            cuda_ok(cudaEventCreateWithFlags(&b.lm_ev_r, cudaEventDisableTiming), "tp lm: event");
            b.lm_dev_r = peer->opt_.device;
            b.lm_part = DeviceBuffer(static_cast<std::size_t>(kT) * k::kTopkBlocks * k::kTopkMax * sizeof(unsigned long long));
            b.lm_keys = DeviceBuffer(static_cast<std::size_t>(kT) * k::kTopkMax * sizeof(unsigned long long));
            b.lm_valid = DeviceBuffer(V);
            cuda_ok(cudaMemset(b.lm_valid.data(), 1, V), "tp lm: rank 1's validity mask (all valid until the sampler's arrives)");
        }
        {
            const char* e = std::getenv("STARLIGHT_FN_TP_TOPK");
            a.topk_on = b.topk_on = !(e && e[0] == '0');
        }
        {
            const char* e = std::getenv("STARLIGHT_FN_K8_TP");
            if (e && e[0] == '1' && a.topk_on) {
                try {
                    const int D = cfg_.D;
                    const QMat& h0 = globals_->lm_head;
                    const QMat& h1 = b.lm_half;
                    if (h0.type != 14 || h1.type != 14 || !k8::supported(D, h0.n_out) || !k8::supported(D, h1.n_out) || h0.n_in != D || h1.n_in != D)
                        fail("K8 needs the LM head as Q6_K rows of 2560 inputs (this one is type " + std::to_string(h0.type) + ", " + std::to_string(h0.n_in) + " inputs)");
                    const char* dl = std::getenv("STARLIGHT_FN_K8_DELTA");
                    const char* ck = std::getenv("STARLIGHT_FN_K8_CHECK");
                    const float delta_s = dl && dl[0] ? static_cast<float>(std::atof(dl)) : 8.f;
                    const int check = ck && ck[0] ? std::atoi(ck) : 0;
                    for (int r = 0; r < 2; ++r) {
                        Engine& E = r == 0 ? *this : *peer;
                        Tp& t = r == 0 ? a : b;
                        const QMat& h = r == 0 ? h0 : h1;
                        DevScope ds(E.opt_.device);
                        t.k8_shadow = DeviceBuffer(k8::shadow_bytes(D, h.n_out));
                        t.k8_gmax = DeviceBuffer(sizeof(unsigned long long));
                        cuda_ok(cudaMemset(t.k8_gmax.data(), 0, sizeof(unsigned long long)), "k8: gmax");
                        if (check > 0) {
                            t.k8_chk_logits = DeviceBuffer(static_cast<std::size_t>(h.n_out) * sizeof(float));
                            t.k8_chk_ids = DeviceBuffer((2 + 2 * static_cast<std::size_t>(k::kArgmaxBlocks)) * sizeof(int));
                        }
                        k8::build_shadow(h.d, t.k8_shadow.data(), D, h.n_out, E.stream_);
                        cuda_ok(cudaStreamSynchronize(E.stream_), "k8: shadow build");
                        t.k8_delta_s = delta_s;
                        t.k8_check = check;
                    }
                    a.k8_on = b.k8_on = true;
                    std::fprintf(stderr, "flash_next: tensor split: K8 ON (STARLIGHT_FN_K8_TP=1): each card scans a 2-bit shadow of its rows of the draft head (%.1f MiB + %.1f MiB) and takes the exact logit of the rows within %.1f nats x max(1, T) of its best%s\n",
                                 static_cast<double>(a.k8_shadow.size()) / 1048576.0, static_cast<double>(b.k8_shadow.size()) / 1048576.0, static_cast<double>(delta_s),
                                 check > 0 ? " (STARLIGHT_FN_K8_CHECK: every Nth draft step is also run through the exact head and compared)" : "");
                } catch (const std::exception& ex) {
                    (void)cudaGetLastError();
                    a.k8_shadow = DeviceBuffer(); a.k8_gmax = DeviceBuffer(); a.k8_chk_logits = DeviceBuffer(); a.k8_chk_ids = DeviceBuffer();
                    b.k8_shadow = DeviceBuffer(); b.k8_gmax = DeviceBuffer(); b.k8_chk_logits = DeviceBuffer(); b.k8_chk_ids = DeviceBuffer();
                    a.k8_on = b.k8_on = false;
                    std::fprintf(stderr, "flash_next: tensor split: K8 OFF: %s (the draft head stays the exact matvec)\n", ex.what());
                }
            } else {
                std::fprintf(stderr, "flash_next: tensor split: K8 OFF (STARLIGHT_FN_K8_TP=1 builds a 2-bit shadow of each card's rows of the draft head; default off)\n");
            }
        }
        a.lm_on = b.lm_on = true;
        if (!a.valid_h.empty()) {
            DevScope ds(peer->opt_.device);
            cuda_ok(cudaMemcpy(b.lm_valid.data(), a.valid_h.data(), a.valid_h.size(), cudaMemcpyHostToDevice), "tp lm: the sampler's validity mask to rank 1");
            a.valid_mirrored = true;
        }
        std::fprintf(stderr, "flash_next: tensor split: LM head split ACTIVE: rank 0 rows [0, %zu), rank 1 rows [%zu, %zu) (the logits are assembled on rank 0; STARLIGHT_FN_TP_LMSPLIT=0: the whole head on rank 0); the top-K of the final logits is taken per card: %s (STARLIGHT_FN_TP_TOPK=0: from the assembled row)\n", V0, V0, V, a.topk_on ? "ON" : "OFF");
    } else {
        std::fprintf(stderr, "flash_next: tensor split: LM head split OFF (STARLIGHT_FN_TP_LMSPLIT=0): the whole LM head on rank 0\n");
    }
    a.chan = b.chan = std::shared_ptr<tp::Channel>(std::move(chan));
    {
        const char* e = std::getenv("STARLIGHT_FN_TP_LOCAL_EMBED");
        const bool want = !(e && e[0] == '0');
        std::string no_copy;
        if (want && globals_ && globals_->embed.d && !globals_->embed_host) {
            const std::size_t n = static_cast<std::size_t>(globals_->embed.n_out) * globals_->embed_row_bytes;
            try {
                PinnedArray<std::uint8_t> pin(n);
                if (!pin.dp) fail("the runtime gave no device address for the page-locked copy");
                {
                    DevScope ds(opt_.device);
                    cuda_ok(cudaMemcpy(pin.p, globals_->embed.d, n, cudaMemcpyDeviceToHost), "tp: embedding table to its page-locked copy");
                }
                b.emb_pin = std::move(pin);
                b.emb_d = b.emb_pin.dp;
                b.emb_type = globals_->embed.type;
                b.emb_row_bytes = globals_->embed_row_bytes;
                b.local_embed = true;
                std::fprintf(stderr, "flash_next: tensor split: chunk embed LOCAL: rank 1 gathers a chunk's embedding rows from a page-locked host copy of the table (%.1f MiB) and expands them itself (STARLIGHT_FN_TP_LOCAL_EMBED=0: rank 0 copies the streams)\n", double(n) / 1048576.0);
            } catch (const std::exception& ex) {
                (void)cudaGetLastError();
                no_copy = ex.what();
            }
        } else if (want && globals_ && globals_->embed_host && globals_->embed.d && embed_pin_) {
            try {
                void* d1 = nullptr;
                {
                    DevScope ds(peer->opt_.device);
                    cuda_ok(cudaHostGetDevicePointer(&d1, embed_pin_, 0), "tp: rank 1's address of the shared page-locked embedding table");
                }
                if (!d1) fail("the runtime gave no device address on rank 1 for the page-locked table");
                b.emb_d = d1;
                b.emb_type = globals_->embed.type;
                b.emb_row_bytes = globals_->embed_row_bytes;
                b.local_embed = true;
                std::fprintf(stderr, "flash_next: tensor split: chunk embed LOCAL: rank 1 gathers a chunk's embedding rows from the engine's page-locked host copy of the table (%.1f MiB, shared with rank 0: STARLIGHT_FN_EMBED_HOST) and expands them itself (STARLIGHT_FN_TP_LOCAL_EMBED=0: rank 0 copies the streams)\n",
                             double(globals_->embed_info->nbytes) / 1048576.0);
            } catch (const std::exception& ex) {
                (void)cudaGetLastError();
                no_copy = ex.what();
            }
        } else if (want) {
            no_copy = "no device-resident embedding table to copy";
        }
        if (!b.local_embed) std::fprintf(stderr, "flash_next: tensor split: chunk embed COPY%s: rank 0 copies a chunk's streams to rank 1\n", want ? (" (" + no_copy + ")").c_str() : " (STARLIGHT_FN_TP_LOCAL_EMBED=0)");
    }
    a.car = b.car = std::make_shared<Tp::CarSync>();
    a.other = peer;
    b.other = this;
    a.seq = b.seq = 0;
    peer_ = peer;
    b.th = std::thread([peer] { peer->tp_worker_main(); });
    std::fprintf(stderr, "flash_next: tensor split attached: rank 0 on device %d, rank 1 on device %d; %zu experts per layer split by id parity; exchange inbox %d floats\n", opt_.device, peer->opt_.device, NE, tp::kChunkCap);
}

bool Engine::tp_chunk_ready() const { return tp_ && tp_chunk_ok_ && peer_ && peer_->tp_chunk_ok_ && ck_ && peer_->ck_ && pg_ && peer_->pg_; }

void Engine::tp_quiesce() {
    if (!tp_ || tp_rank_ != 0 || !peer_ || !peer_->tp_) return;
    Tp& b = *peer_->tp_;
    std::unique_lock<std::mutex> lk(b.mu);
    b.cv.wait(lk, [&] { return !b.busy; });
    if (b.failed) {
        const std::string w = b.what;
        b.failed = false;
        b.what.clear();
        lk.unlock();
        fail("tensor split: rank 1's pass over its window failed: " + w);
    }
}

void Engine::tp_drain() {
    if (!tp_ || tp_rank_ != 0 || !peer_ || !peer_->tp_) return;
    Tp& b = *peer_->tp_;
    std::unique_lock<std::mutex> lk(b.mu);
    b.cv.wait(lk, [&] { return !b.busy && b.lm_ack.load(std::memory_order_acquire) == b.lm_post.load(std::memory_order_acquire); });
    if (b.failed) {
        std::fprintf(stderr, "flash_next: tensor split: rank 1's last window had failed (%s); resetting\n", b.what.c_str());
        b.failed = false;
        b.what.clear();
    }
    if (b.lm_failed.exchange(false, std::memory_order_acq_rel)) {
        std::fprintf(stderr, "flash_next: tensor split: rank 1's last LM head rows had failed (%s); resetting\n", b.lm_what.c_str());
        b.lm_what.clear();
    }
    tp_->win_open = false;
}

void Engine::tp_check_error(const char* where) {
    if (!tp_ || !tp_->chan) return;
    for (int r = 0; r < 2; ++r)
        if (tp_->chan->error_word(r) != 0u) fail("tensor split: an exchange timed out on rank " + std::to_string(r) + " (" + where + "): the other rank did not deliver its partial sum -- its pass failed or the ranks' windows diverged");
}

void Engine::tp_resync() {
    if (!tp_ || tp_rank_ != 0 || !peer_ || !peer_->tp_ || !tp_->chan) return;
    Tp& a = *tp_;
    Tp& b = *peer_->tp_;
    const std::uint32_t base = std::max(a.seq, b.seq) + 4u;
    a.seq = b.seq = base;
    a.chan->clear_error();
    a.win_open = false;
    a.route_hash = b.route_hash = 14695981039346656037ull;
    a.route_calls = b.route_calls = 0;
}

static inline std::uint64_t car_stamp(std::uint64_t win, int layer) { return (win << 7) | static_cast<std::uint64_t>(layer + 1); }

int Engine::tp_car_lag() {
    static const int lag = [] {
        const char* e = std::getenv("STARLIGHT_FN_TP_CAR_LAG");
        return e && e[0] ? std::max(0, std::min(8, std::atoi(e))) : 0;
    }();
    return lag;
}

void Engine::tp_begin_window(float* x, int T, int pos0) {
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    tp_begin_window_loop(x, T, pos0, 0);
}
void Engine::tp_begin_window_loop(float* x, int T, int pos0, int passes) {
#endif
    Tp& a = *tp_;
    Engine& B = *peer_;
    Tp& b = *B.tp_;
    tp_quiesce();
    tp_route_check();
    a.chan->set_long_wait(false);
    if ((a.windows & 15u) == 0u) tp_check_error("window start");
    const std::size_t bytes = static_cast<std::size_t>(T) * static_cast<std::size_t>(cfg_.stream_elems()) * sizeof(float);
    if (b.done_valid) cuda_ok(cudaStreamWaitEvent(stream_, b.ev_done, 0), "tp: wait for rank 1's previous window");
    cuda_ok(cudaMemcpyPeerAsync(b.x.data(), B.opt_.device, x, opt_.device, bytes, stream_), "tp: the streams to rank 1");
    cuda_ok(cudaEventRecord(a.ev_x, stream_), "tp: streams event");
    const std::uint64_t wid = a.windows + 1;
    const bool car = car_on_ && B.car_on_ && sc_ && B.sc_ && !sc_->car_bits.empty() && !B.sc_->car_bits.empty() && a.car;
    a.cur_win = wid;
    a.car_active = car;
    if (car) {
        static const bool snap = [] {
            const char* e = std::getenv("STARLIGHT_FN_TP_CAR_SNAP");
            return e && e[0] == '1';
        }();
        const int lag = tp_car_lag();
        const int nl = snap ? static_cast<int>(std::min<std::size_t>(cfg_.L, Tp::CarSync::kLayers)) : std::min(1 + lag, static_cast<int>(std::min<std::size_t>(cfg_.L, Tp::CarSync::kLayers)));
        for (int l = 0; l < nl; ++l)
            for (int r = 0; r < 2; ++r) {
                const Engine& e = r == 0 ? *this : B;
                Tp::CarSync::Row& row = a.car->row[r][l];
                for (int j = 0; j < 16; ++j) row.w[j] = e.sc_->car_bits[static_cast<std::size_t>(l) * 16 + static_cast<std::size_t>(j)];
                row.stamp.store(car_stamp(wid, l), std::memory_order_release);
            }
        a.car_snap = b.car_snap = snap;
    }
    {
        std::lock_guard<std::mutex> g(b.mu);
        b.job = true;
        b.job_a.store(true, std::memory_order_release);
        b.busy = true;
        b.job_T = T;
        b.job_pos0 = pos0;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        b.job_passes = passes;
#endif
        b.job_win = wid;
        b.job_car = car;
    }
    b.cv.notify_one();
    a.win_open = true;
    ++a.windows;
}

void Engine::tp_car_publish(int layer) {
    Tp& t = *tp_;
    if (!t.car_active || t.car_snap || !t.car || layer < 1 || layer >= Tp::CarSync::kLayers || !sc_ || sc_->car_bits.size() < static_cast<std::size_t>(layer + 1) * 16) return;
    Tp::CarSync::Row& row = t.car->row[tp_rank_][layer];
    const std::uint32_t* src = sc_->car_bits.data() + static_cast<std::size_t>(layer) * 16;
    for (int j = 0; j < 16; ++j) row.w[j] = src[j];
    row.stamp.store(car_stamp(t.cur_win, layer), std::memory_order_release);
}

bool Engine::tp_car_row(int layer, std::uint32_t* out) {
    Tp& t = *tp_;
    if (!t.car_active || !t.car || layer < 0 || layer >= Tp::CarSync::kLayers) return false;
    if (sab("tp_car_live")) {
        if (!sc_ || sc_->car_bits.size() < static_cast<std::size_t>(layer + 1) * 16) return false;
        for (int j = 0; j < 16; ++j) out[j] = sc_->car_bits[static_cast<std::size_t>(layer) * 16 + static_cast<std::size_t>(j)];
        return true;
    }
    const std::uint64_t want = car_stamp(t.cur_win, layer);
    Tp::CarSync::Row& mine = t.car->row[tp_rank_][layer];
    Tp::CarSync::Row& peer = t.car->row[1 - tp_rank_][layer];
    if (mine.stamp.load(std::memory_order_acquire) != want)
        fail("tensor split: rank " + std::to_string(tp_rank_) + " reached router " + std::to_string(layer) + " of window " + std::to_string(t.cur_win) + " without having published its residency row");
    std::uint64_t got = peer.stamp.load(std::memory_order_acquire);
    if (got != want) {
        const auto t0 = std::chrono::steady_clock::now();
        ++t.car_waits;
        for (unsigned spin = 1; got != want; ++spin) {
            if (got > want) fail("tensor split: the peer's residency row of layer " + std::to_string(layer) + " is from a LATER window (" + std::to_string(got >> 7) + " > " + std::to_string(t.cur_win) + ")");
            if (spin > 256) std::this_thread::yield();
            if ((spin & 0x3FFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5))
                fail("tensor split: rank " + std::to_string(tp_rank_) + " waited 5 s for the peer's residency row of layer " + std::to_string(layer) + " (window " + std::to_string(t.cur_win) + "): the other rank's pass did not get there");
            got = peer.stamp.load(std::memory_order_acquire);
        }
        t.car_wait_ns += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int j = 0; j < 16; ++j) out[j] = mine.w[j] | peer.w[j];
    return true;
}

void Engine::tp_route_note(const std::int32_t* ids, std::size_t n) {
    Tp& t = *tp_;
    std::uint64_t h = t.route_hash;
    auto mix = [&h](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(static_cast<std::uint64_t>(cur_layer_) + 1u);
    mix(static_cast<std::uint64_t>(n));
    for (std::size_t i = 0; i < n; ++i) mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(ids[i])));
    t.route_hash = h;
    ++t.route_calls;
}

void Engine::tp_route_check() {
    if (!tp_ || tp_rank_ != 0 || !peer_ || !peer_->tp_) return;
    Tp& a = *tp_;
    Tp& b = *peer_->tp_;
    if (a.route_calls == 0 && b.route_calls == 0) return;
    ++a.route_windows;
    if (a.route_hash != b.route_hash || a.route_calls != b.route_calls) {
        ++a.route_bad;
        if (a.route_bad <= 3)
            std::fprintf(stderr, "flash_next: tensor split: ROUTING DISAGREEMENT in the window before window %llu: rank 0 chain %016llx over %llu router calls, rank 1 chain %016llx over %llu -- the two replicated routers picked different experts\n",
                         static_cast<unsigned long long>(a.windows + 1), static_cast<unsigned long long>(a.route_hash), static_cast<unsigned long long>(a.route_calls), static_cast<unsigned long long>(b.route_hash), static_cast<unsigned long long>(b.route_calls));
    }
    a.route_hash = b.route_hash = 14695981039346656037ull;
    a.route_calls = b.route_calls = 0;
}

void Engine::tp_route_report() {
    if (tp_world_ < 2 || tp_rank_ != 0 || !tp_ || !tp_->chan || !peer_ || !peer_->tp_) return;
    {
        Tp& b = *peer_->tp_;
        std::unique_lock<std::mutex> lk(b.mu);
        b.cv.wait(lk, [&] { return !b.busy; });
    }
    tp_route_check();
    Tp& a = *tp_;
    static const bool want = [] {
        const char* e = std::getenv("STARLIGHT_FN_TP_ROUTE_AUDIT");
        return e && e[0] == '1';
    }();
    if (!want && a.route_bad == 0) return;
    Tp& b = *peer_->tp_;
    std::fprintf(stderr, "tp2_route_audit: %s (%llu windows compared, %llu differed; cache-aware routing %s: rank 0 waited %llu times for a peer row (%.3f ms total), rank 1 %llu (%.3f ms))\n", a.route_bad ? "MISMATCH" : "OK",
                 static_cast<unsigned long long>(a.route_windows), static_cast<unsigned long long>(a.route_bad), a.car_active ? "merged rows" : "off", static_cast<unsigned long long>(a.car_waits), double(a.car_wait_ns) * 1e-6,
                 static_cast<unsigned long long>(b.car_waits), double(b.car_wait_ns) * 1e-6);
}

static int tp_fault_take(int kind) {
    const char* base = std::getenv("STARLIGHT_FN_TP_FAULT_FILE");
    if (!base || !base[0]) return -1;
    static const char* const suffix[5] = {".decode", ".chunk", ".lm", ".r0decode", ".r0chunk"};
    const std::string path = std::string(base) + suffix[kind];
    if (::unlink(path.c_str()) != 0) return -1;
    const char* l = std::getenv("STARLIGHT_FN_TP_FAULT_LAYER");
    return l && l[0] ? std::atoi(l) : 12;
}

void Engine::tp_worker_main() {
    Tp& t = *tp_;
    std::string init_err;
    if (cudaSetDevice(opt_.device) != cudaSuccess) init_err = "cudaSetDevice failed in the rank-1 worker";
    static const long spin_us = [] {
        const char* e = std::getenv("STARLIGHT_FN_TP_SPIN_US");
        return e && e[0] ? std::max(0L, std::min(1000000L, std::atol(e))) : 2500L;
    }();
    auto last_job = std::chrono::steady_clock::now();
    for (;;) {
        int T = 0, pos0 = 0;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
        int job_passes = 0;
#endif
        bool chunk = false, lm = false, local = false;
        std::vector<std::int32_t> toks;
        std::vector<std::int32_t> hint;
        std::uint32_t lm_want = 0;
        if (t.lm_planned && spin_us > 0) {
            const auto limit = std::chrono::microseconds(spin_us);
            for (unsigned i = 1; !t.job_a.load(std::memory_order_acquire) && t.lm_post.load(std::memory_order_acquire) == t.lm_ack.load(std::memory_order_relaxed); ++i) {
                if ((i & 0x7Fu) == 0 && std::chrono::steady_clock::now() - last_job > limit) break;
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
        }
        {
            std::unique_lock<std::mutex> lk(t.mu);
            t.cv.wait(lk, [&] { return t.stop || t.job || t.lm_post.load(std::memory_order_acquire) != t.lm_ack.load(std::memory_order_relaxed); });
            if (t.stop) return;
            if (t.job) {
                t.job = false;
                t.job_a.store(false, std::memory_order_release);
                T = t.job_T;
                pos0 = t.job_pos0;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
                job_passes = t.job_passes;
#endif
                chunk = t.job_chunk;
                t.job_chunk = false;
                local = t.job_local;
                t.job_local = false;
                if (local) toks.swap(t.job_tokens);
                hint.swap(t.job_hint);
                t.cur_win = t.job_win;
                t.car_active = t.job_car;
            } else {
                lm = true;
                T = t.lm_T.load(std::memory_order_relaxed);
                lm_want = t.lm_post.load(std::memory_order_acquire);
            }
        }
        if (lm) {
            std::string why = init_err;
            if (why.empty()) {
                try {
                    if (sab("tp_rank1_throw") && tp_fault_take(2) >= 0) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank1_throw): rank 1's rows of the LM head stop before they are enqueued");
                    tp_lm_run(T);
                } catch (const std::exception& e) {
                    why = e.what();
                } catch (...) {
                    why = "unknown exception";
                }
            }
            if (!why.empty()) {
                std::fprintf(stderr, "flash_next: tensor split: rank 1's LM head rows failed: %s\n", why.c_str());
                {
                    std::lock_guard<std::mutex> g(t.mu);
                    t.lm_what = why;
                }
                t.lm_failed.store(true, std::memory_order_release);
            }
            t.lm_ack.store(lm_want, std::memory_order_release);
            { std::lock_guard<std::mutex> g(t.mu); }
            t.cv.notify_all();
            last_job = std::chrono::steady_clock::now();
            continue;
        }
        std::string what = init_err;
        if (what.empty()) {
            try {
                if (chunk && local) tp_chunk_embed_local(T, toks.data());
                else cuda_ok(cudaStreamWaitEvent(stream_, t.ev_x, 0), chunk ? "tp: wait for the chunk's streams" : "tp: wait for the window's streams");
                const int fault_at = sab("tp_rank1_throw") ? tp_fault_take(chunk ? 1 : 0) : -1;
                if (chunk) {
                    tp_chunk_prep(T, pos0, hint.empty() ? nullptr : hint.data(), static_cast<int>(hint.size()));
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
                    auto run_r1_layer = [&](int i, int pass, int total_passes) {
                        if (i == fault_at) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank1_throw): rank 1 stops at layer " + std::to_string(i) + " of a prefill chunk");
                        cur_pass_ = pass;
                        cur_total_passes_ = total_passes;
                        layer_chunk_gemm(i, T, pos0);
                    };
                    if (!loop_adapter_ || loop_passes_ <= 1) {
                        for (int i = lb_; i < le_; ++i) run_r1_layer(i, 0, 1);
                    } else {
                        const int cs = std::max(lb_, loop_adapter_->core_start());
                        const int ce = std::min(le_, loop_adapter_->core_end());
                        float* cx = ck_->x.as<float>();
                        for (int i = lb_; i < cs; ++i) run_r1_layer(i, 0, loop_passes_);
                        tp_moe_flush();
                        loop_adapter_->save_anchor(cx, T, stream_);
                        for (int pass = 0; pass < loop_passes_; ++pass) {
                            if (pass > 0) {
                                tp_moe_flush();
                                loop_adapter_->save_m_prev(cx, T, stream_);
                                if (pass == loop_passes_ - 1 && loop_cd_omega_ != 0.f) {
                                    loop_adapter_->save_m_ref(cx, T, stream_);
                                }
                                loop_adapter_->apply_workspace_entry(cx, pass, loop_passes_, T, stream_);
                            }
                            for (int i = cs; i < ce; ++i) run_r1_layer(i, pass, loop_passes_);
                        }
                        if (loop_cd_omega_ != 0.f) {
                            tp_moe_flush();
                            loop_adapter_->apply_loop_cd(cx, loop_cd_omega_, T, stream_);
                        }
                        for (int i = ce; i < le_; ++i) run_r1_layer(i, 0, loop_passes_);
                    }
                    cur_pass_ = 0;
                    cur_total_passes_ = 1;
#else
                    for (int i = lb_; i < le_; ++i) {
                        if (i == fault_at) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank1_throw): rank 1 stops at layer " + std::to_string(i) + " of a prefill chunk");
                        layer_chunk_gemm(i, T, pos0);
                    }
#endif
                    tp_moe_flush();
                    if (pg_ && pg_->ple_cur) pg_->ple_cur->pos0 = -1;
                    ck_->st.chunks += 1;
                    ck_->st.tokens += std::uint64_t(T);
                } else {
                    float* const xx = t.x.as<float>();
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
                    if (loop_adapter_ && fault_at < 0) {
                        run_layers(xx, T, pos0, job_passes, nullptr);
                    } else {
                        for (int i = lb_; i < le_; ++i) {
                            if (i == fault_at) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank1_throw): rank 1 stops at layer " + std::to_string(i) + " of a window");
                            layer(i, xx, T, pos0, nullptr);
                        }
                    }
#else
                    for (int i = lb_; i < le_; ++i) {
                        if (i == fault_at) fail("injected fault (STARLIGHT_FN_SABOTAGE=tp_rank1_throw): rank 1 stops at layer " + std::to_string(i) + " of a window");
                        layer(i, xx, T, pos0, nullptr);
                    }
#endif
                }
                cuda_ok(cudaEventRecord(t.ev_done, stream_), "tp: window-done event");
            } catch (const std::exception& e) {
                what = e.what();
            } catch (...) {
                what = "unknown exception";
            }
            if (!what.empty()) std::fprintf(stderr, "flash_next: tensor split: rank 1's %s failed: %s\n", chunk ? "prefill chunk" : "window", what.c_str());
        }
        {
            std::lock_guard<std::mutex> g(t.mu);
            if (what.empty()) t.done_valid = true;
            else {
                t.failed = true;
                t.what = what;
            }
            t.busy = false;
        }
        t.cv.notify_all();
        last_job = std::chrono::steady_clock::now();
    }
}

bool Engine::tp_lm_planned() const { return tp_ && tp_->lm_planned; }

void Engine::lm_head_logits(const void* q8, int T, float* logits) {
    if (tp_ && tp_->lm_planned) {
        if (!tp_->lm_on || tp_rank_ != 0) fail("the LM head of this rank is cut by vocabulary rows (STARLIGHT_FN_TP_LMSPLIT) and the tensor-split pair is not attached: it cannot give the logits alone");
        tp_lm_head(q8, T, logits);
        return;
    }
    matvec(globals_->lm_head, q8, logits, T);
}

void Engine::tp_lm_head(const void* q8, int T, float* logits) {
    Tp& a = *tp_;
    Engine& B = *peer_;
    Tp& b = *B.tp_;
    if (T < 1 || T > kT) fail("tp_lm_head: T must be 1.." + std::to_string(kT));
    const std::size_t V = static_cast<std::size_t>(cfg_.vocab), V0 = static_cast<std::size_t>(a.lm_v0), V1 = V - V0;
    const bool swap = sab("tp_lm_swap");
    const std::size_t qbytes = bk::native_q8_1_bytes(cfg_.D, T);
    cuda_ok(cudaMemcpyPeerAsync(b.lm_q8.data(), B.opt_.device, q8, opt_.device, qbytes, stream_), "tp lm: the activation to rank 1");
    cuda_ok(cudaEventRecord(a.lm_ev_q, stream_), "tp lm: activation event");
    const std::uint32_t want = b.lm_post.load(std::memory_order_relaxed) + 1u;
    {
        std::lock_guard<std::mutex> g(b.mu);
        b.lm_T.store(T, std::memory_order_relaxed);
        b.lm_topk_K = 0;
        b.lm_post.store(want, std::memory_order_release);
    }
    b.cv.notify_one();
    const bool direct = T == 1 && !swap;
    float* const mine = direct ? logits : a.lm_tmp.as<float>();
    matvec(globals_->lm_head, q8, mine, T);
    if (!direct) cuda_ok(cudaMemcpy2DAsync(logits + (swap ? V1 : 0), V * sizeof(float), mine, V0 * sizeof(float), V0 * sizeof(float), static_cast<std::size_t>(T), cudaMemcpyDeviceToDevice, stream_), "tp lm: place rank 0's rows");
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned spin = 1; b.lm_ack.load(std::memory_order_acquire) != want; ++spin) {
        if (spin > 512) std::this_thread::yield();
        if ((spin & 0x3FFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5))
            fail("tensor split: rank 0 waited 5 s for rank 1's worker to enqueue its rows of the LM head: the worker is stuck or its window never finished enqueuing");
    }
    a.lm_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++a.lm_calls;
    if (b.lm_failed.exchange(false, std::memory_order_acq_rel)) {
        std::string w;
        {
            std::lock_guard<std::mutex> g(b.mu);
            w = b.lm_what;
        }
        fail("tensor split: rank 1's rows of the LM head failed: " + w);
    }
    cuda_ok(cudaStreamWaitEvent(stream_, b.lm_ev_r, 0), "tp lm: wait for rank 1's rows");
    cuda_ok(cudaMemcpy2DAsync(logits + (swap ? 0 : V0), V * sizeof(float), a.lm_in.data(), V1 * sizeof(float), V1 * sizeof(float), static_cast<std::size_t>(T), cudaMemcpyDeviceToDevice, stream_), "tp lm: place rank 1's rows");
}

void Engine::tp_lm_run(int T) {
    Tp& t = *tp_;
    Tp& a = *t.other->tp_;
    const std::size_t V1 = static_cast<std::size_t>(cfg_.vocab) - static_cast<std::size_t>(a.lm_v0);
    cuda_ok(cudaStreamWaitEvent(stream_, a.lm_ev_q, 0), "tp lm: wait for the activation");
    if (t.lm_topk_K > 0 && t.lm_topk_k8 >= 0.f && T == 1)
        tp_k8_half(t.lm_half, t.lm_q8.data(), t.lm_tmp.as<float>(), t.lm_valid.as<unsigned char>() + a.lm_v0, t.lm_topk_excl, a.lm_v0, t.lm_topk_k8);
    else
        matvec(t.lm_half, t.lm_q8.data(), t.lm_tmp.as<float>(), T);
    if (t.lm_topk_K > 0) {
        const int row0 = t.lm_topk_row0, rows = t.lm_topk_rows, id0 = t.lm_topk_swap ? 0 : a.lm_v0;
        k::topk_rows_part(t.lm_tmp.as<float>() + static_cast<std::size_t>(row0) * V1, rows, static_cast<int>(V1), id0, t.lm_valid.as<unsigned char>() + id0, t.lm_topk_excl, t.lm_topk_K,
                          t.lm_part.as<unsigned long long>(), t.lm_keys.as<unsigned long long>(), stream_);
        cuda_ok(cudaMemcpyPeerAsync(a.lm_keys_in.data(), a.lm_dev_q, t.lm_keys.data(), opt_.device, static_cast<std::size_t>(rows) * k::kTopkMax * sizeof(unsigned long long), stream_), "tp lm: rank 1's keys to rank 0");
    } else {
        cuda_ok(cudaMemcpyPeerAsync(a.lm_in.data(), a.lm_dev_q, t.lm_tmp.data(), opt_.device, static_cast<std::size_t>(T) * V1 * sizeof(float), stream_), "tp lm: rank 1's rows to rank 0");
    }
    cuda_ok(cudaEventRecord(t.lm_ev_r, stream_), "tp lm: rows event");
}

bool Engine::tp_topk_split(const unsigned char* valid) const { return tp_ && tp_->lm_planned && tp_->lm_on && tp_->topk_on && tp_rank_ == 0 && (valid == nullptr || tp_->valid_mirrored); }

void Engine::tp_set_valid(const unsigned char* host_mask, std::size_t n) {
    if (!tp_ || !tp_->lm_planned || tp_rank_ != 0) return;
    Tp& a = *tp_;
    if (n != static_cast<std::size_t>(cfg_.vocab)) fail("tp_set_valid: the validity mask must have one byte per vocabulary id");
    a.valid_h.assign(host_mask, host_mask + n);
    a.valid_mirrored = false;
    if (!a.lm_on || !peer_) return;
    Tp& b = *peer_->tp_;
    DevScope ds(peer_->opt_.device);
    cuda_ok(cudaMemcpy(b.lm_valid.data(), a.valid_h.data(), n, cudaMemcpyHostToDevice), "tp lm: the sampler's validity mask to rank 1");
    a.valid_mirrored = true;
}

void Engine::tp_lm_head_topk(const void* q8, int T, const TopkReq& req) {
    Tp& a = *tp_;
    Engine& B = *peer_;
    Tp& b = *B.tp_;
    if (T < 1 || T > kT) fail("tp_lm_head_topk: T must be 1.." + std::to_string(kT));
    if (req.K < 1 || req.K > k::kTopkMax || req.row0 < 0 || req.rows < 1 || req.row0 + req.rows > T || !req.part || !req.out) fail("tp_lm_head_topk: a bad request");
    const std::size_t V = static_cast<std::size_t>(cfg_.vocab), V0 = static_cast<std::size_t>(a.lm_v0), V1 = V - V0;
    const bool swap = sab("tp_lm_swap");
    const bool k8 = a.k8_on && b.k8_on && !swap && T == 1 && req.rows == 1 && req.k8_delta >= 0.f;
    const std::size_t qbytes = bk::native_q8_1_bytes(cfg_.D, T);
    cuda_ok(cudaMemcpyPeerAsync(b.lm_q8.data(), B.opt_.device, q8, opt_.device, qbytes, stream_), "tp lm: the activation to rank 1");
    cuda_ok(cudaEventRecord(a.lm_ev_q, stream_), "tp lm: activation event");
    const std::uint32_t want = b.lm_post.load(std::memory_order_relaxed) + 1u;
    {
        std::lock_guard<std::mutex> g(b.mu);
        b.lm_T.store(T, std::memory_order_relaxed);
        b.lm_topk_K = req.K;
        b.lm_topk_row0 = req.row0;
        b.lm_topk_rows = req.rows;
        b.lm_topk_excl = req.excl;
        b.lm_topk_swap = swap;
        b.lm_topk_k8 = k8 ? req.k8_delta : -1.f;
        b.lm_post.store(want, std::memory_order_release);
    }
    b.cv.notify_one();
    const int id0 = swap ? static_cast<int>(V1) : 0;
    if (k8)
        tp_k8_half(globals_->lm_head, q8, a.lm_tmp.as<float>(), req.valid, req.excl, 0, req.k8_delta);
    else
        matvec(globals_->lm_head, q8, a.lm_tmp.as<float>(), T);
    k::topk_rows_part(a.lm_tmp.as<float>() + static_cast<std::size_t>(req.row0) * V0, req.rows, static_cast<int>(V0), id0, req.valid ? req.valid + id0 : nullptr, req.excl, req.K, req.part,
                      a.lm_keys0.as<unsigned long long>(), stream_);
    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned spin = 1; b.lm_ack.load(std::memory_order_acquire) != want; ++spin) {
        if (spin > 512) std::this_thread::yield();
        if ((spin & 0x3FFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5))
            fail("tensor split: rank 0 waited 5 s for rank 1's worker to enqueue its rows of the LM head: the worker is stuck or its window never finished enqueuing");
    }
    a.lm_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++a.lm_calls;
    if (b.lm_failed.exchange(false, std::memory_order_acq_rel)) {
        std::string w;
        {
            std::lock_guard<std::mutex> g(b.mu);
            w = b.lm_what;
        }
        fail("tensor split: rank 1's rows of the LM head failed: " + w);
    }
    cuda_ok(cudaStreamWaitEvent(stream_, b.lm_ev_r, 0), "tp lm: wait for rank 1's keys");
    if (sab("tp_topk_drop"))
        cuda_ok(cudaMemsetAsync(a.lm_keys_in.data(), 0, static_cast<std::size_t>(req.rows) * k::kTopkMax * sizeof(unsigned long long), stream_), "tp lm: SABOTAGE tp_topk_drop");
    k::topk_merge_rows(a.lm_keys0.as<unsigned long long>(), a.lm_keys_in.as<unsigned long long>(), req.rows, req.K, req.out, stream_);
}

float Engine::tp_k8_delta(float temperature) const {
    if (!tp_ || tp_rank_ != 0 || !tp_->k8_on) return -1.f;
    return tp_->k8_delta_s * std::max(1.0f, temperature);
}

void Engine::tp_k8_half(const QMat& rows, const void* q8, float* out, const unsigned char* valid, const k::ArgmaxExcl& excl, int id0, float delta) {
    Tp& t = *tp_;
    if (++t.k8_epoch == 0) {
        cuda_ok(cudaMemsetAsync(t.k8_gmax.data(), 0, sizeof(unsigned long long), stream_), "k8 gmax reset");
        t.k8_epoch = 1;
    }
    k8::Excl kx;
    for (int e = 0; e < excl.n && kx.n < 8; ++e) {
        const int r = excl.id[e] - id0;
        if (r >= 0 && r < rows.n_out) kx.id[kx.n++] = r;
    }
    k8::scan(t.k8_shadow.data(), q8, out, t.k8_gmax.as<unsigned long long>(), t.k8_epoch, rows.n_in, rows.n_out, valid, kx, stream_);
    k8::rescore(rows.d, q8, out, t.k8_gmax.as<unsigned long long>(), t.k8_epoch, delta, rows.n_in, rows.n_out, stream_);
    cuda_ok(cudaGetLastError(), "k8: launch");
    ++t.k8_calls;
    if (t.k8_check > 0 && t.k8_calls % static_cast<std::uint64_t>(t.k8_check) == 0) {
        k::ArgmaxExcl local;
        local.n = kx.n;
        for (int e = 0; e < kx.n; ++e) local.id[e] = kx.id[e];
        int* ids = t.k8_chk_ids.as<int>();
        float* pv = reinterpret_cast<float*>(ids + 2);
        int* pi = ids + 2 + k::kArgmaxBlocks;
        matvec(rows, q8, t.k8_chk_logits.as<float>(), 1);
        k::argmax_rows(out, 1, rows.n_out, valid, local, pv, pi, ids, stream_);
        k::argmax_rows(t.k8_chk_logits.as<float>(), 1, rows.n_out, valid, local, pv, pi, ids + 1, stream_);
        int two[2] = {-2, -2};
        cuda_ok(cudaMemcpyAsync(two, ids, sizeof(two), cudaMemcpyDeviceToHost, stream_), "k8 check ids");
        cuda_ok(cudaStreamSynchronize(stream_), "k8 check sync");
        ++t.k8_checked;
        if (two[0] != two[1]) {
            ++t.k8_miss;
            if (t.k8_miss <= 8) std::fprintf(stderr, "tp2: K8 check MISS on rank %d at draft step %llu: window argmax %d, exact argmax %d (window %.1f)\n", tp_rank_, static_cast<unsigned long long>(t.k8_calls), two[0] + id0, two[1] + id0, static_cast<double>(delta));
        }
        if (t.k8_checked % 256 == 0)
            std::fprintf(stderr, "tp2: K8 check, rank %d: %llu draft steps compared with the exact head, %llu argmax misses\n", tp_rank_, static_cast<unsigned long long>(t.k8_checked), static_cast<unsigned long long>(t.k8_miss));
    }
}

void Engine::lm_head_topk(const void* q8, int T, const TopkReq& req) {
    if (tp_topk_split(req.valid)) {
        tp_lm_head_topk(q8, T, req);
        return;
    }
    if (!req.logits) fail("lm_head_topk: no logits buffer for the assembled form");
    lm_head_logits(q8, T, req.logits);
    k::topk_rows(req.logits + static_cast<std::size_t>(req.row0) * static_cast<std::size_t>(cfg_.vocab), req.rows, cfg_.vocab, req.valid, req.excl, req.K, req.part, req.out, stream_);
}

void Engine::tp_exchange(float* buf, int n) {
    Tp& t = *tp_;
    ++t.seq;
    ++t.exchanges;
    cuda_ok(t.chan->xchg_sum(tp_rank_, buf, n, t.seq, stream_), "tp: exchange launch");
}

void Engine::tp_exchange_bulk(float* buf, std::size_t n, cudaStream_t s) {
    Tp& t = *tp_;
    if (!s) s = stream_;
    const std::size_t cap = static_cast<std::size_t>(t.chan->cap());
    for (std::size_t off = 0; off < n; off += cap) {
        const int m = static_cast<int>(std::min(cap, n - off));
        ++t.seq;
        ++t.exchanges;
        cuda_ok(t.chan->xchg_sum(tp_rank_, buf + off, m, t.seq, s), "tp: bulk exchange launch");
    }
}

void Engine::tp_exchange_h16(const std::uint16_t* mine, float* out, std::size_t n, cudaStream_t s) {
    Tp& t = *tp_;
    if (!s) s = stream_;
    const std::size_t cap = 2 * static_cast<std::size_t>(t.chan->cap());
    for (std::size_t off = 0; off < n; off += cap) {
        const int m = static_cast<int>(std::min(cap, n - off));
        ++t.seq;
        ++t.exchanges;
        cuda_ok(t.chan->xchg_sum_h(tp_rank_, mine + off, out + off, m, t.seq, s), "tp: fp16 exchange launch");
    }
}

cudaEvent_t Engine::tp_ev() {
    Tp& t = *tp_;
    return t.ring[t.ring_i++ % t.ring.size()];
}

void Engine::tp_comm_wait_compute() {
    Tp& t = *tp_;
    cudaEvent_t e = tp_ev();
    cuda_ok(cudaEventRecord(e, stream_), "tp: comm: producer event");
    cuda_ok(cudaStreamWaitEvent(t.cs, e, 0), "tp: comm: wait for the producer");
}

cudaEvent_t Engine::tp_mix_issue(bool h16, const void* part, float* sum, std::size_t n) {
    Tp& t = *tp_;
    tp_comm_wait_compute();
    if (h16) tp_exchange_h16(static_cast<const std::uint16_t*>(part), sum, n, t.cs);
    else tp_exchange_bulk(const_cast<float*>(static_cast<const float*>(part)), n, t.cs);
    cudaEvent_t e = tp_ev();
    cuda_ok(cudaEventRecord(e, t.cs), "tp: comm: exchange event");
    return e;
}

void Engine::tp_moe_issue(int C, bool defer) {
    Tp& t = *tp_;
    auto& c = *ck_;
    auto& p = *pg_;
    const int D = cfg_.D, cb = p.cb;
    const int nblk = (C + cb - 1) / cb;
    if (defer && nblk > Tp::kMaxBlk) fail("tp_moe_issue: more row blocks than events (" + std::to_string(nblk) + ")");
    const auto t0 = std::chrono::steady_clock::now();
    if (defer) {
        tp_comm_wait_compute();
        if (sab("tp_cs_late")) k::spin_ns(30000000ULL, t.cs);
        t.pend_on = true;
        t.pend_C = C;
        t.pend_nblk = nblk;
        t.pend_cb = cb;
        t.pend_issued = 0;
        tp_moe_pump(t.look > 0 ? t.look + 1 : nblk);
    } else {
        for (int j = 0; j < nblk; ++j) {
            const int b0 = j * cb, Tb = std::min(cb, C - b0);
            float* blk = c.moe_out.as<float>() + std::size_t(b0) * D;
            const std::size_t n = std::size_t(Tb) * D;
            if (t.xchg16) {
                tp::to_half_sat(blk, p.tp_stage16.as<std::uint16_t>(), n, stream_);
                tp_exchange_h16(p.tp_stage16.as<std::uint16_t>(), blk, n, stream_);
            } else {
                tp_exchange_bulk(blk, n, stream_);
            }
        }
        inject(c.x.as<float>(), c.moe_out.as<float>(), c.inj.as<float>(), C);
    }
    t.ms_issue += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Engine::tp_moe_pump(int upto) {
    Tp& t = *tp_;
    auto& c = *ck_;
    auto& p = *pg_;
    const int D = cfg_.D, cb = t.pend_cb, C = t.pend_C;
    upto = std::min(upto, t.pend_nblk);
    for (int j = t.pend_issued; j < upto; ++j) {
        const int b0 = j * cb, Tb = std::min(cb, C - b0);
        float* blk = c.moe_out.as<float>() + std::size_t(b0) * D;
        const std::size_t n = std::size_t(Tb) * D;
        if (t.xchg16) {
            tp::to_half_sat(blk, p.tp_stage16.as<std::uint16_t>(), n, t.cs);
            tp_exchange_h16(p.tp_stage16.as<std::uint16_t>(), blk, n, t.cs);
        } else {
            tp_exchange_bulk(blk, n, t.cs);
        }
        cuda_ok(cudaEventRecord(t.mx_ev[static_cast<std::size_t>(j)], t.cs), "tp: comm: moe block event");
    }
    t.pend_issued = std::max(t.pend_issued, upto);
}

bool Engine::tp_overlap_on(int C, int cb) const {
    return tp_ && tp_->cs && tp_->overlap && !probe_ && cb > 0 && (C + cb - 1) / cb <= Tp::kMaxBlk;
}

bool Engine::tp_pending() const { return tp_ && tp_->pend_on; }

void Engine::tp_moe_apply(int blk, int b0, int Tb) {
    Tp& t = *tp_;
    auto& c = *ck_;
    const int D = cfg_.D, S = cfg_.stream_elems(), HC = cfg_.HC;
    tp_moe_pump(t.look > 0 ? blk + t.look + 1 : t.pend_nblk);
    cuda_ok(cudaStreamWaitEvent(stream_, t.mx_ev[static_cast<std::size_t>(blk)], 0), "tp: wait for a MoE block's exchange");
    inject(c.x.as<float>() + std::size_t(b0) * S, c.moe_out.as<float>() + std::size_t(b0) * D, c.inj.as<float>() + std::size_t(b0) * HC, Tb);
    if (blk + 1 >= t.pend_nblk) t.pend_on = false;
}

void Engine::tp_moe_flush() {
    if (!tp_ || !tp_->cs || !ck_) return;
    Tp& t = *tp_;
    if (t.pend_on) {
        const int C = t.pend_C, cb = t.pend_cb;
        for (int j = 0; j < t.pend_nblk; ++j) tp_moe_apply(j, j * cb, std::min(cb, C - j * cb));
        t.pend_on = false;
    }
    cudaEvent_t e = tp_ev();
    cuda_ok(cudaEventRecord(e, t.cs), "tp: comm: pass-end event");
    cuda_ok(cudaStreamWaitEvent(stream_, e, 0), "tp: wait for the comm stream at the end of the pass");
}

void Engine::tp_chunk_prep(int C, int pos0, const std::int32_t* hint, int hint_n) {
    auto& c = *ck_;
    kv_tail_ensure(pos0 + C);
    c.tp_rows_fmt = -1;
    tp_->pend_on = false;
    if (tp_->cs) {
        tp_comm_wait_compute();
    }
    if (tp_rank_ != 0) {
        cuda_ok(cudaMemsetAsync(c.shared.data(), 0, std::min(c.shared.size(), std::size_t(C) * std::size_t(cfg_.D) * sizeof(float)), stream_), "tp: zero the shared-expert rows");
        cuda_ok(cudaMemsetAsync(c.sgl.data(), 0, std::min(c.sgl.size(), std::size_t(C) * sizeof(float)), stream_), "tp: zero the shared-expert gate");
        if (ple_ahead_enabled() && pg_ && ple_table_ && !cfg_.ple_layers.empty()) ple_ahead_roll(C, pos0, hint, hint_n);
        else ple_prefetch_chunk(C, pos0);
    }
}

static void tp_embed_check(const char* who, int rank, const float* x_dev, std::size_t n, cudaStream_t s, int C) {
    cuda_ok(cudaStreamSynchronize(s), "tp embed check: sync");
    std::vector<float> h(n);
    cuda_ok(cudaMemcpy(h.data(), x_dev, n * sizeof(float), cudaMemcpyDeviceToHost), "tp embed check: copy");
    std::uint64_t hash = 14695981039346656037ull;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t u;
        std::memcpy(&u, &h[i], 4);
        hash = (hash ^ u) * 1099511628211ull;
        if (!std::isfinite(h[i])) ++bad;
    }
    std::fprintf(stderr, "tp2 embed check[%s, rank %d]: chunk of %d rows, streams hash %016llx, %zu non-finite, x[0][0..3] = %g %g %g %g, x[last][0..3] = %g %g %g %g\n", who, rank, C, static_cast<unsigned long long>(hash), bad,
                 double(h[0]), double(h[1]), double(h[2]), double(h[3]), double(h[n - 4]), double(h[n - 3]), double(h[n - 2]), double(h[n - 1]));
}

void Engine::tp_chunk_begin(float* x, int C, int pos0, const std::int32_t* tokens, const std::int32_t* hint, int hint_n) {
    Tp& a = *tp_;
    Engine& B = *peer_;
    Tp& b = *B.tp_;
    const bool ple_hint = tp_ple_hint_enabled();
    static const bool embed_check = [] { const char* e = std::getenv("STARLIGHT_FN_TP_EMBED_CHECK"); return e && e[0] == '1'; }();
    if (embed_check) tp_embed_check("embedded here", 0, x, std::size_t(C) * std::size_t(cfg_.stream_elems()), stream_, C);
    if (!tp_chunk_ready()) fail("prefill_chunk: a tensor split without chunked prefill on both ranks");
    tp_quiesce();
    tp_check_error("chunk start");
    a.chan->set_long_wait(true);
    const std::size_t bytes = static_cast<std::size_t>(C) * static_cast<std::size_t>(cfg_.stream_elems()) * sizeof(float);
    if (bytes > B.ck_->x.size()) fail("prefill_chunk: rank 1's chunk scratch is smaller than rank 0's chunk");
    const bool local = b.local_embed && tokens != nullptr;
    if (!local) {
        if (b.done_valid) cuda_ok(cudaStreamWaitEvent(stream_, b.ev_done, 0), "tp: wait for rank 1's previous pass");
        cuda_ok(cudaMemcpyPeerAsync(B.ck_->x.data(), B.opt_.device, x, opt_.device, bytes, stream_), "tp: the chunk's streams to rank 1");
        cuda_ok(cudaEventRecord(a.ev_x, stream_), "tp: chunk streams event");
    }
    {
        std::lock_guard<std::mutex> g(b.mu);
        b.job = true;
        b.job_a.store(true, std::memory_order_release);
        b.busy = true;
        b.job_chunk = true;
        b.job_T = C;
        b.job_pos0 = pos0;
        b.job_local = local;
        if (local) b.job_tokens.assign(tokens, tokens + C);
        if (ple_hint && hint && hint_n > 0) b.job_hint.assign(hint, hint + hint_n);
        else b.job_hint.clear();
    }
    b.cv.notify_one();
    a.win_open = false;
    ++a.chunks;
}

void Engine::tp_chunk_embed_local(int C, const std::int32_t* tokens) {
    Tp& t = *tp_;
    auto& c = *ck_;
    const std::size_t D = static_cast<std::size_t>(cfg_.D), S = static_cast<std::size_t>(cfg_.stream_elems());
    if (!t.emb_d || !t.local_embed) fail("tp: local chunk embedding without a table");
    if (C < 1 || C > c.cap || c.x.size() < std::size_t(C) * S * sizeof(float) || c.h.size() < std::size_t(C) * D * sizeof(float) || c.ids.size() < std::size_t(C) * sizeof(std::int32_t))
        fail("tp: local chunk embedding: rank 1's chunk scratch is smaller than the chunk");
    std::vector<std::int32_t> tok(tokens, tokens + C);
    if (sab("tp_embed_wrong"))
        for (auto& v : tok) v = (v + 1) % cfg_.vocab;
    cuda_ok(cudaMemcpyAsync(c.ids.data(), tok.data(), std::size_t(C) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "tp: chunk token ids to rank 1");
    bk::iq_embed_rows(t.emb_type, t.emb_d, t.emb_row_bytes, c.ids.as<std::int32_t>(), C, cfg_.D, c.h.as<float>(), reinterpret_cast<void*>(stream_));
    k::hc_expand(c.x.as<float>(), c.h.as<float>(), C, cfg_.D, stream_);
    static const bool embed_check = [] { const char* e = std::getenv("STARLIGHT_FN_TP_EMBED_CHECK"); return e && e[0] == '1'; }();
    if (embed_check) tp_embed_check("built locally", 1, c.x.as<float>(), std::size_t(C) * S, stream_, C);
}

#else

static int tp_fault_take(int) { return -1; }
bool Engine::tp_ready() const { return false; }
bool Engine::tp_chunk_ready() const { return false; }
void Engine::tp_exchange_bulk(float*, std::size_t, cudaStream_t) { fail("tp_exchange_bulk: this build has no tensor split"); }
void Engine::tp_exchange_h16(const std::uint16_t*, float*, std::size_t, cudaStream_t) { fail("tp_exchange_h16: this build has no tensor split"); }
cudaEvent_t Engine::tp_ev() { return nullptr; }
void Engine::tp_comm_wait_compute() {}
cudaEvent_t Engine::tp_mix_issue(bool, const void*, float*, std::size_t) { fail("tp_mix_issue: this build has no tensor split"); return nullptr; }
void Engine::tp_moe_issue(int, bool) { fail("tp_moe_issue: this build has no tensor split"); }
void Engine::tp_moe_pump(int) {}
bool Engine::tp_overlap_on(int, int) const { return false; }
bool Engine::tp_pending() const { return false; }
void Engine::tp_moe_apply(int, int, int) {}
void Engine::tp_moe_flush() {}
void Engine::tp_chunk_prep(int, int, const std::int32_t*, int) {}
void Engine::tp_chunk_begin(float*, int, int, const std::int32_t*, const std::int32_t*, int) { fail("tp_chunk_begin: this build has no tensor split"); }
void Engine::tp_chunk_embed_local(int, const std::int32_t*) { fail("tp_chunk_embed_local: this build has no tensor split"); }
bool Engine::tp_owns(int, int) const { return true; }
std::string Engine::tp_stats_line() const { return {}; }
void Engine::attach_tp_peer(Engine*) { fail("attach_tp_peer: this build has no tensor split (CUDA, STARLIGHT_FN_CUDA_TP2)"); }
void Engine::tp_quiesce() {}
void Engine::tp_drain() {}
void Engine::tp_check_error(const char*) {}
void Engine::tp_resync() {}
void Engine::tp_begin_window(float*, int, int) {}
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
void Engine::tp_begin_window_loop(float*, int, int, int) {}
#endif
void Engine::tp_car_publish(int) {}
int Engine::tp_car_lag() { return 0; }
bool Engine::tp_car_row(int, std::uint32_t*) { return false; }
void Engine::tp_route_note(const std::int32_t*, std::size_t) {}
void Engine::tp_route_check() {}
void Engine::tp_route_report() {}
void Engine::tp_worker_main() {}
void Engine::tp_exchange(float*, int) { fail("tp_exchange: this build has no tensor split"); }
bool Engine::tp_lm_planned() const { return false; }
void Engine::lm_head_logits(const void* q8, int T, float* logits) { matvec(globals_->lm_head, q8, logits, T); }
void Engine::tp_lm_head(const void*, int, float*) { fail("tp_lm_head: this build has no tensor split"); }
void Engine::tp_lm_run(int) {}
float Engine::tp_k8_delta(float) const { return -1.f; }
void Engine::tp_k8_half(const QMat&, const void*, float*, const unsigned char*, const k::ArgmaxExcl&, int, float) { fail("tp_k8_half: this build has no tensor split"); }
bool Engine::tp_topk_split(const unsigned char*) const { return false; }
void Engine::tp_set_valid(const unsigned char*, std::size_t) {}
void Engine::tp_lm_head_topk(const void*, int, const TopkReq&) { fail("tp_lm_head_topk: this build has no tensor split"); }
void Engine::lm_head_topk(const void* q8, int T, const TopkReq& req) {
    if (!req.logits) fail("lm_head_topk: no logits buffer for the assembled form");
    lm_head_logits(q8, T, req.logits);
    k::topk_rows(req.logits + static_cast<std::size_t>(req.row0) * static_cast<std::size_t>(cfg_.vocab), req.rows, cfg_.vocab, req.valid, req.excl, req.K, req.part, req.out, stream_);
}

#endif
