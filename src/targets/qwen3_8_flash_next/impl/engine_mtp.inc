void Engine::mtp_load(const std::string& path) {
    if (mtp_) fail("mtp_load: the head is already loaded");
    const double t0 = now_ms();
    auto m = std::make_unique<Mtp>();
    m->gguf = std::make_shared<artifact::GgufModel>(artifact::GgufModel::open({std::filesystem::path(path)}));
    std::vector<int> hot;
    int hot_n = cfg_.NE;
#if defined(STARLIGHT_FN_PREFILL_GEMM) || defined(STARLIGHT_FN_CUDA_PREFILL_GEMM)
    hot_n = kMtpHotDefault;
#endif
    if (const char* e = std::getenv("STARLIGHT_FN_MTP_HOT"); e && *e) hot_n = std::atoi(e);
    if (hot_n > 0 && hot_n < cfg_.NE) {
        std::vector<int> order;
        if (const char* f = std::getenv("STARLIGHT_FN_MTP_HOT_FILE"); f && *f) {
            std::FILE* fp = std::fopen(f, "r");
            if (!fp) fail(std::string("STARLIGHT_FN_MTP_HOT_FILE: cannot open ") + f);
            int v = 0;
            while (std::fscanf(fp, "%d", &v) == 1) order.push_back(v);
            std::fclose(fp);
        } else {
            order.assign(kMtpHotOrder, kMtpHotOrder + sizeof(kMtpHotOrder) / sizeof(kMtpHotOrder[0]));
        }
        if (static_cast<int>(order.size()) < cfg_.NE) fail("STARLIGHT_FN_MTP_HOT: the popularity order lists " + std::to_string(order.size()) + " experts, the head has " + std::to_string(cfg_.NE));
        hot.assign(order.begin(), order.begin() + hot_n);
    }
    m->w = load_mtp(*m->gguf, cfg_, hot.empty() ? nullptr : &hot);
    const std::size_t D = std::size_t(cfg_.D), S = std::size_t(cfg_.stream_elems()), V = std::size_t(cfg_.vocab);
    if (!hot.empty()) {
        const LayerWeights& lw = *m->w->layer;
        const auto& L = lw.expert_layout;
        const std::size_t gate_b = lw.gate_exps->nbytes / cfg_.NE, up_b = lw.up_exps->nbytes / cfg_.NE, down_b = lw.down_exps->nbytes / cfg_.NE, stride = m->w->blob_stride;
        m->n_cold = cfg_.NE - static_cast<int>(hot.size());
        m->cold = PinnedArray<std::uint8_t>(std::size_t(m->n_cold) * stride);
        m->ptab_h.assign(std::size_t(cfg_.NE), 0ull);
        int ci = 0;
        bool dev_ok = m->cold.dp != nullptr;
        for (int e = 0; e < cfg_.NE; ++e) {
            const int slot = m->w->slot_of[std::size_t(e)];
            if (slot >= 0) {
                m->ptab_h[std::size_t(e)] = reinterpret_cast<unsigned long long>(m->w->experts.as<std::uint8_t>() + std::size_t(slot) * stride);
                continue;
            }
            std::uint8_t* dst = m->cold.data() + std::size_t(ci) * stride;
            std::memset(dst, 0, stride);
            std::memcpy(dst, lw.gate_exps->data + std::size_t(e) * gate_b, gate_b);
            std::memcpy(dst + L.up_off, lw.up_exps->data + std::size_t(e) * up_b, up_b);
            std::memcpy(dst + L.down_off, lw.down_exps->data + std::size_t(e) * down_b, down_b);
            if (dev_ok) m->ptab_h[std::size_t(e)] = reinterpret_cast<unsigned long long>(m->cold.dp + std::size_t(ci) * stride);
            ++ci;
        }
        if (!dev_ok) fail("STARLIGHT_FN_MTP_HOT: the runtime gave no device address for the page-locked expert copy (unset STARLIGHT_FN_MTP_HOT to keep all head experts resident)");
        m->ptab = DeviceBuffer(std::size_t(cfg_.NE) * sizeof(unsigned long long));
        cuda_ok(cudaMemcpy(m->ptab.data(), m->ptab_h.data(), std::size_t(cfg_.NE) * sizeof(unsigned long long), cudaMemcpyHostToDevice), "mtp expert pointer table");
    }
    {
        const std::size_t rows = std::size_t(cfg_.KV) * std::size_t(opt_.max_ctx);
        const std::size_t n = rows * k::kv_row_bytes(kv_dtype_, cfg_.hd), ns = rows * k::kv_scale_row_bytes(kv_dtype_, cfg_.hd);
        kv_data_alloc(m->st, n);
        if (ns) {
            m->st.ksc = DeviceBuffer(ns);
            m->st.vsc = DeviceBuffer(ns);
            kv_bytes_ += 2 * ns;
        }
#if defined(STARLIGHT_FN_QSA_INDEX)
        if (qsa_index_ && mtp_qsa_ && kv_dtype_ != k::kKvF32 && m->w->layer->idx_qk.d && sc_->idx.rows > 0) idx_alloc(m->st);
#endif
    }
    const std::size_t T = std::size_t(kT);
    m->tok_d = DeviceBuffer(T * sizeof(std::int32_t));
    m->e_rows = DeviceBuffer(T * D * sizeof(float));
    m->e_n = DeviceBuffer(T * D * sizeof(float));
    m->e_proj = DeviceBuffer(T * D * sizeof(float));
    m->h_n = DeviceBuffer(T * S * sizeof(float));
    m->h_proj = DeviceBuffer(T * S * sizeof(float));
    m->xr = DeviceBuffer(T * S * sizeof(float));
    m->xp = DeviceBuffer(T * S * sizeof(float));
    m->xo = DeviceBuffer(T * S * sizeof(float));
    m->q_rows = DeviceBuffer(T * S * sizeof(float));
    m->fm = DeviceBuffer(T * D * sizeof(float));
    m->logits = DeviceBuffer(T * V * sizeof(float));
    m->amv = DeviceBuffer(T * k::kArgmaxBlocks * sizeof(float));
    m->ami = DeviceBuffer(T * k::kArgmaxBlocks * sizeof(int));
    m->ids_d = DeviceBuffer(T * sizeof(int));
    m->drafts_d = DeviceBuffer(T * sizeof(int));
    m->tk_part = DeviceBuffer(std::size_t(k::kTopkBlocks) * k::kTopkMax * sizeof(unsigned long long));
    m->tk_out = DeviceBuffer(std::size_t(k::kTopkMax) * sizeof(unsigned long long));
    if (const char* e = std::getenv("STARLIGHT_FN_SPEC_DUMP"); e && e[0]) {
        m->dump = true;
        m->tk_dump = DeviceBuffer(T * std::size_t(k::kTopkMax) * sizeof(unsigned long long));
        m->dump_h.assign(T * std::size_t(k::kTopkMax), 0ull);
    }
    if (const char* e = std::getenv("STARLIGHT_FN_MTP_ROUTE_STATS"); e && e[0] && e[0] != '0') {
        m->route_stats = true;
        if (e[0] != '1' || e[1]) m->route_path = e;
        m->ids_dbg = DeviceBuffer(T * std::size_t(cfg_.K) * sizeof(std::int32_t));
        m->use_count.assign(std::size_t(cfg_.NE), 0u);
    }
    m->tok_h = PinnedArray<std::int32_t>(T);
    m->ids_h = PinnedArray<std::int32_t>(T);
    m->drafts_h = PinnedArray<std::int32_t>(T);
    auto env_i = [](const char* n, int d) {
        const char* e = std::getenv(n);
        return e && *e ? std::atoi(e) : d;
    };
#if defined(STARLIGHT_FN_DENSE_DECODE)
    {
        const QMat& lh = globals_->lm_head;
        if (env_i("STARLIGHT_FN_K8", 1) != 0 && lh.type == 14 && lh.d && lh.n_out == cfg_.vocab && lh.n_in == cfg_.D && k::k8_supported(lh.n_in, lh.n_out)) {
            const double tk0 = now_ms();
            m->k8_shadow = DeviceBuffer(k::k8_shadow_bytes(lh.n_in, lh.n_out));
            m->k8_gmax = DeviceBuffer(sizeof(unsigned long long));
            cuda_ok(cudaMemsetAsync(m->k8_gmax.data(), 0, sizeof(unsigned long long), stream_), "k8 gmax init");
            k::k8_build_shadow(lh.d, m->k8_shadow.data(), lh.n_in, lh.n_out, stream_);
            cuda_ok(cudaStreamSynchronize(stream_), "k8 shadow build");
            if (const char* e = std::getenv("STARLIGHT_FN_K8_DELTA"); e && *e) m->k8_delta = static_cast<float>(std::atof(e));
            if (const char* e = std::getenv("STARLIGHT_FN_K8_DELTA_S"); e && *e) m->k8_delta_s = static_cast<float>(std::atof(e));
            m->k8_check = env_i("STARLIGHT_FN_K8_CHECK", 0);
            if (m->k8_check > 0) {
                m->k8_chk_logits = DeviceBuffer(V * sizeof(float));
                m->k8_chk_ids = DeviceBuffer(2 * sizeof(int));
            }
            std::fprintf(stderr, "mtp: K8 draft head: %.1f MB 2-bit shadow of the %d-row lm_head (Q6_K %.1f MB) built in %.0f ms; exact rescoring window %.1f (greedy) / %.1f x max(1, T) (sampled)%s\n",
                         double(m->k8_shadow.size()) / 1e6, lh.n_out, double(lh.n_out) * 2100.0 / 1e6, now_ms() - tk0, m->k8_delta, m->k8_delta_s, m->k8_check > 0 ? " [CHECK on]" : "");
        }
    }
#endif
    m->eh_swap = env_i("STARLIGHT_FN_MTP_EH", 0);
    m->norm1 = env_i("STARLIGHT_FN_MTP_NORM1", 0);
    if (const char* e = std::getenv("STARLIGHT_FN_MTP_HNORM")) m->hn_stream = std::string(e) == "pooled" ? 0 : 1;
    std::fprintf(stderr, "mtp: head loaded from %s: %.2f GiB device (experts %.2f GiB resident), %.1f s; conventions eh_swap=%d norm1=%d hnorm=%s\n", path.c_str(), double(m->w->bytes) / 1073741824.0,
                 double(m->w->experts.size()) / 1073741824.0, (now_ms() - t0) / 1000.0, m->eh_swap, m->norm1, m->hn_stream ? "stream" : "pooled");
    if (m->n_cold > 0)
        std::fprintf(stderr, "mtp: L2 head residency: %d of %d experts in VRAM, %d (%.2f GiB) in page-locked host memory read in place by the draft kernels (STARLIGHT_FN_MTP_HOT=%d)\n", cfg_.NE - m->n_cold, cfg_.NE, m->n_cold,
                     double(m->cold.n) / 1073741824.0, cfg_.NE - m->n_cold);
    mtp_ = std::move(m);
}

void Engine::mtp_stash(const float* x_row_dev) {
    if (!mtp_) fail("mtp_stash: no head loaded");
    cuda_ok(cudaMemcpyAsync(mtp_->xp.data(), x_row_dev, std::size_t(cfg_.stream_elems()) * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "mtp stash");
}

const unsigned long long* Engine::mtp_dump_keys(int c) const {
    if (!mtp_ || c < 0 || c >= kT) return nullptr;
    if (mtp_->keys_on) return mtp_->keys_h.data() + std::size_t(c) * k::kTopkMax;
    return mtp_->dump ? mtp_->dump_h.data() + std::size_t(c) * k::kTopkMax : nullptr;
}

void Engine::mtp_keys_arm(bool on) {
    if (!mtp_) return;
    if (on && !mtp_->keys_h.data()) mtp_->keys_h = PinnedArray<unsigned long long>(std::size_t(kT) * k::kTopkMax);
    mtp_->keys_on = on;
}

Engine::MtpStats Engine::mtp_stats() const {
    MtpStats r;
    if (mtp_) {
        r.steps = mtp_->steps;
        r.history = mtp_->history;
        r.ms = mtp_->ms;
    }
    return r;
}

void Engine::mtp_reset_queue() {
    if (mtp_) mtp_->q_n = 0;
}

void Engine::mtp_front(const float* xprev, const std::int32_t* tok_dev, int T) {
    auto& m = *mtp_;
    const int D = cfg_.D, S = cfg_.stream_elems(), HC = cfg_.HC;
#if defined(STARLIGHT_FN_DENSE_DECODE) && defined(STARLIGHT_FN_GFX1100)
    if (!k::embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, tok_dev, T, D, m.e_rows.as<float>(), stream_))
#endif
    bk::iq_embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, tok_dev, T, D, m.e_rows.as<float>(), reinterpret_cast<void*>(stream_));
    k::grouped_rmsnorm(m.e_rows.as<float>(), m.norm1 ? m.w->enorm1 : m.w->enorm, m.e_n.as<float>(), T, 1, D, eps(), stream_);
    const BMat& W_e = m.eh_swap ? m.w->eh_second : m.w->eh_first;
    const BMat& W_h = m.eh_swap ? m.w->eh_first : m.w->eh_second;
    gemv_bf16_wide(W_e.d, m.e_n.as<float>(), m.e_proj.as<float>(), D, T);
    const float* hw = m.norm1 ? m.w->hnorm1 : m.w->hnorm;
    if (m.hn_stream) k::grouped_rmsnorm(xprev, hw, m.h_n.as<float>(), T, HC, D, eps(), stream_);
    else k::grouped_rmsnorm(xprev, hw, m.h_n.as<float>(), T, 1, S, eps(), stream_);
    for (int c0 = 0; c0 < HC * T; c0 += kT)
        gemv_bf16_wide(W_h.d, m.h_n.as<float>() + std::size_t(c0) * D, m.h_proj.as<float>() + std::size_t(c0) * D, D, std::min(kT, HC * T - c0));
    k::mtp_add_embed(m.h_proj.as<float>(), m.e_proj.as<float>(), m.xo.as<float>(), T, HC, D, stream_);
}

void Engine::mtp_moe_dev(const float* h, float* out) {
    auto& s = *sc_;
    auto& m = *mtp_;
    const LayerWeights& w = *m.w->layer;
    const int D = cfg_.D, K = cfg_.K, FF = cfg_.FF, NE = cfg_.NE;
    const auto& L = w.expert_layout;
    bool gate_done = false;
#if defined(STARLIGHT_FN_DENSE_DECODE)
    gate_done = !wide_gemv_off() && (dd_mask_ & 32) && D == 2560 && k::dense_gemv_bf16_x2_2560(w.router.d, w.shared_gate.d, h, s.router_logits.as<float>(), s.sgl.as<float>(), NE, 1, 1, stream_);
#endif
    if (!gate_done) gemv_bf16_wide(w.router.d, h, s.router_logits.as<float>(), NE, 1);
    k::router_topk(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), 1, NE, K, stream_);
    if (m.route_stats && m.dbg_steps < kT) {
        cuda_ok(cudaMemcpyAsync(m.ids_dbg.as<std::int32_t>() + std::size_t(m.dbg_steps) * K, s.ids.data(), std::size_t(K) * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream_), "mtp ids dbg");
        ++m.dbg_steps;
    }
    k::mtp_tables(s.ids.as<std::int32_t>(), m.w->experts.data(), m.w->blob_stride, K, s.grp_ptr.data(), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(),
                  s.ent_dst.as<std::int32_t>(), s.ent_tok.as<std::int32_t>(), stream_, m.ptab.data() ? m.ptab.as<unsigned long long>() : nullptr);
    quantize(h, D, 1);
    matvec(w.sh_gate, s.q8.data(), s.sh_g.as<float>(), 1);
    matvec(w.sh_up, s.q8.data(), s.sh_u.as<float>(), 1);
    if (vendored_quant_) bk::native_swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FF, 1, reinterpret_cast<void*>(stream_));
    else k::swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FF, stream_);
    matvec(w.sh_down, s.q8h.data(), s.shared.as<float>(), 1);
    if (!gate_done) k::gemv_bf16(w.shared_gate.d, h, s.sgl.as<float>(), D, 1, 1, 1.f, k::Act::None, stream_);
    prepare_routed_q8(h, D, 1, s.q8.data(), L.gu_type);
#if defined(STARLIGHT_FN_DENSE_DECODE) && defined(STARLIGHT_FN_GFX1100)
    if (dd_mask_ & 8)
        k::moe_decode_grouped(L, static_cast<const unsigned long long*>(s.grp_ptr.data()), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(), s.ent_dst.as<std::int32_t>(),
                              s.ent_tok.as<std::int32_t>(), std::int64_t(K), std::int64_t(K), s.q8.data(), s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_));
    else
#endif
    bk::native_expert_grouped(L, static_cast<const unsigned long long*>(s.grp_ptr.data()), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(), s.ent_dst.as<std::int32_t>(),
                              s.ent_tok.as<std::int32_t>(), std::int64_t(K), std::int64_t(K), s.q8.data(), s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_));
    k::moe_combine(s.rows.as<float>(), s.rw.as<float>(), s.sgl.as<float>(), s.shared.as<float>(), out, 1, K, D, stream_);
}

void Engine::mtp_moe(const float* h, int T, float* out) {
    auto& s = *sc_;
    auto& m = *mtp_;
    const LayerWeights& w = *m.w->layer;
    const int D = cfg_.D, K = cfg_.K, FF = cfg_.FF, NE = cfg_.NE;
    const auto& L = w.expert_layout;
    k::gemv_bf16(w.router.d, h, s.router_logits.as<float>(), D, NE, T, 1.f, k::Act::None, stream_);
    k::router_topk(s.router_logits.as<float>(), s.ids.as<std::int32_t>(), s.rw.as<float>(), T, NE, K, stream_);
    cuda_ok(cudaMemcpyAsync(s.ids_h.data(), s.ids.data(), std::size_t(T) * K * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "mtp ids D2H");
    cuda_ok(cudaEventRecord(ids_ev_, stream_), "mtp ids event");
    quantize(h, D, T);
    matvec(w.sh_gate, s.q8.data(), s.sh_g.as<float>(), T);
    matvec(w.sh_up, s.q8.data(), s.sh_u.as<float>(), T);
    if (vendored_quant_) bk::native_swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FF, T, reinterpret_cast<void*>(stream_));
    else k::swiglu_quantize_q8_1(s.sh_g.as<float>(), s.sh_u.as<float>(), s.q8h.data(), FF * T, stream_);
    matvec(w.sh_down, s.q8h.data(), s.shared.as<float>(), T);
    k::gemv_bf16(w.shared_gate.d, h, s.sgl.as<float>(), D, 1, T, 1.f, k::Act::None, stream_);
    cuda_ok(cudaEventSynchronize(ids_ev_), "mtp router ids");
    std::unordered_map<int, int> group_of;
    std::vector<int> experts;
    std::vector<std::vector<std::pair<int, int>>> members;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            const int e = s.ids_h[std::size_t(t) * K + j];
            if (e < 0 || e >= NE) fail("mtp: the router produced an out-of-range expert id");
            auto it = group_of.find(e);
            if (it == group_of.end()) {
                it = group_of.emplace(e, static_cast<int>(experts.size())).first;
                experts.push_back(e);
                members.emplace_back();
            }
            members[static_cast<std::size_t>(it->second)].emplace_back(t, j);
        }
    }
    const int G = static_cast<int>(experts.size());
    int e_count = 0;
    s.grp_start_h[0] = 0;
    for (int gi = 0; gi < G; ++gi) {
        const int e = experts[static_cast<std::size_t>(gi)];
        s.grp_ptr_h[static_cast<std::size_t>(gi)] = m.ptab_h.empty() ? reinterpret_cast<unsigned long long>(m.w->experts.as<std::uint8_t>() + std::size_t(e) * m.w->blob_stride) : m.ptab_h[std::size_t(e)];
        for (const auto& [t, j] : members[static_cast<std::size_t>(gi)]) {
            s.ent_dst_h[static_cast<std::size_t>(e_count)] = t * K + j;
            s.ent_tok_h[static_cast<std::size_t>(e_count)] = t;
            ++e_count;
        }
        s.grp_start_h[static_cast<std::size_t>(gi) + 1] = e_count;
    }
    const std::int32_t ng = G;
    if (table_gather_) {
        s.ng_h[0] = ng;
        s.ng_h[1] = 0;
        k::moe_tables_gather(static_cast<unsigned long long*>(s.grp_ptr.data()), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(), s.ent_dst.as<std::int32_t>(),
                             s.ent_tok.as<std::int32_t>(), s.grp_ptr_h.dp, s.grp_start_h.dp, s.ng_h.dp, s.ent_dst_h.dp, s.ent_tok_h.dp, int(G), int(e_count), stream_);
    } else {
        cuda_ok(cudaMemcpyAsync(s.grp_ptr.data(), s.grp_ptr_h.data(), std::size_t(G) * sizeof(unsigned long long), cudaMemcpyHostToDevice, stream_), "mtp grp_ptr");
        cuda_ok(cudaMemcpyAsync(s.grp_start.data(), s.grp_start_h.data(), std::size_t(G + 1) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp grp_start");
        cuda_ok(cudaMemcpyAsync(s.n_groups.data(), &ng, sizeof(ng), cudaMemcpyHostToDevice, stream_), "mtp n_groups");
        cuda_ok(cudaMemcpyAsync(s.ent_dst.data(), s.ent_dst_h.data(), std::size_t(e_count) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp ent_dst");
        cuda_ok(cudaMemcpyAsync(s.ent_tok.data(), s.ent_tok_h.data(), std::size_t(e_count) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp ent_tok");
    }
    prepare_routed_q8(h, D, T, s.q8.data(), L.gu_type);
#if defined(STARLIGHT_FN_DENSE_DECODE) && defined(STARLIGHT_FN_GFX1100)
    if (dd_mask_ & 8)
        k::moe_decode_grouped(L, static_cast<const unsigned long long*>(s.grp_ptr.data()), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(), s.ent_dst.as<std::int32_t>(),
                              s.ent_tok.as<std::int32_t>(), std::int64_t(T) * K, std::int64_t(T) * K, s.q8.data(), s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_));
    else
#endif
    bk::native_expert_grouped(L, static_cast<const unsigned long long*>(s.grp_ptr.data()), s.grp_start.as<std::int32_t>(), s.n_groups.as<std::int32_t>(), s.ent_dst.as<std::int32_t>(),
                              s.ent_tok.as<std::int32_t>(), std::int64_t(T) * K, std::int64_t(T) * K, s.q8.data(), s.exp_scratch.data(), s.rows.as<float>(), reinterpret_cast<void*>(stream_));
    k::moe_combine(s.rows.as<float>(), s.rw.as<float>(), s.sgl.as<float>(), s.shared.as<float>(), out, T, K, D, stream_);
}

int Engine::mtp_step(std::int32_t token, int pos, bool want_logits, std::vector<std::int32_t>* top) {
    if (!mtp_) fail("mtp_step: no head loaded");
    auto& m = *mtp_;
    auto& s = *sc_;
    const LayerWeights& w = *m.w->layer;
    const int D = cfg_.D, S = cfg_.stream_elems(), V = cfg_.vocab;
    if (pos < 0 || pos >= opt_.max_ctx) fail("mtp_step: position beyond max_ctx");
    kv_tail_ensure(pos + 1);
    if (token < 0 || token >= V) fail("mtp_step: token id out of range");
    const double t0 = now_ms();
    m.tok_h[0] = token;
    cuda_ok(cudaMemcpyAsync(m.tok_d.data(), m.tok_h.data(), sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp token");
    mtp_front(m.xp.as<float>(), m.tok_d.as<std::int32_t>(), 1);
    float* x = m.xo.as<float>();
    hc_pre(w.hc_attn, x, 1, s.mixed.as<float>(), s.inj.as<float>());
    if (!want_logits) {
        quantize(s.mixed.as<float>(), D, 1);
        matvec(w.q, s.q8.data(), s.qg.as<float>(), 1);
        matvec(w.k, s.q8.data(), s.kk.as<float>(), 1);
        matvec(w.v, s.q8.data(), s.vv.as<float>(), 1);
        ensure_rope_range(pos, 1);
        k::qsa_prep(s.qg.as<float>(), s.kk.as<float>(), s.vv.as<float>(), w.q_scale, w.k_scale, rope_cos_.as<float>(), rope_sin_.as<float>(), s.q_out.as<float>(), m.st.kc.data(), m.st.vc.data(),
                    m.st.ksc.data(), m.st.vsc.data(), kv_dtype_, 1, pos, cfg_.H, cfg_.KV, cfg_.hd, cfg_.rd, opt_.max_ctx, eps(), stream_);
#if defined(STARLIGHT_FN_QSA_INDEX)
        if (idx_active(w, m.st)) idx_update(w, m.st, s.mixed.as<float>(), 1, pos, false);
#endif
        m.history += 1;
        m.ms += now_ms() - t0;
        return -1;
    }
    qsa(w, m.st, s.mixed.as<float>(), 1, pos, s.mix_out.as<float>());
    k::hc_inject(x, s.mix_out.as<float>(), s.inj.as<float>(), 1, D, stream_);
    hc_pre(w.hc_ffn, x, 1, s.mixed.as<float>(), s.inj.as<float>());
    mtp_moe(s.mixed.as<float>(), 1, s.moe_out.as<float>());
    k::hc_inject(x, s.moe_out.as<float>(), s.inj.as<float>(), 1, D, stream_);
    cuda_ok(cudaMemcpyAsync(m.xp.data(), x, std::size_t(S) * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "mtp chain");
    hc_pre(m.w->out_hc, x, 1, m.fm.as<float>(), nullptr);
    quantize(m.fm.as<float>(), D, 1);
    lm_head_logits(s.q8.data(), 1, m.logits.as<float>());
    k::argmax_rows(m.logits.as<float>(), 1, V, nullptr, k::ArgmaxExcl{}, m.amv.as<float>(), m.ami.as<int>(), m.ids_d.as<int>(), stream_);
    cuda_ok(cudaMemcpyAsync(m.ids_h.data(), m.ids_d.data(), sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "mtp argmax D2H");
    std::vector<float> lg;
    if (top) {
        lg.resize(std::size_t(V));
        cuda_ok(cudaMemcpyAsync(lg.data(), m.logits.data(), std::size_t(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_), "mtp logits D2H");
    }
    cuda_ok(cudaStreamSynchronize(stream_), "mtp sync");
    if (top) {
        std::vector<int> order(static_cast<std::size_t>(V));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return lg[std::size_t(a)] > lg[std::size_t(b)]; });
        top->assign(order.begin(), order.begin() + 8);
    }
    m.steps += 1;
    m.ms += now_ms() - t0;
    return m.ids_h[0];
}

void Engine::mtp_kv_rows(const float* rows_dev, const std::int32_t* next_host, int T, int pos0) {
    auto& m = *mtp_;
    auto& s = *sc_;
    const LayerWeights& w = *m.w->layer;
    const int D = cfg_.D;
    if (T < 1 || T > kT) fail("mtp_kv_rows: T must be 1.." + std::to_string(kT));
    if (pos0 < 0 || pos0 + T > opt_.max_ctx) fail("mtp_kv_rows: position beyond max_ctx");
    kv_tail_ensure(pos0 + T);
    cuda_ok(cudaMemcpyAsync(m.tok_d.data(), next_host, std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp kv tokens");
    mtp_front(rows_dev, m.tok_d.as<std::int32_t>(), T);
    hc_pre(w.hc_attn, m.xo.as<float>(), T, s.mixed.as<float>(), s.inj.as<float>());
    quantize(s.mixed.as<float>(), D, T);
    matvec(w.q, s.q8.data(), s.qg.as<float>(), T);
    matvec(w.k, s.q8.data(), s.kk.as<float>(), T);
    matvec(w.v, s.q8.data(), s.vv.as<float>(), T);
    kv_tail_check(pos0 + T);
    ensure_rope_range(pos0, T);
    k::qsa_prep(s.qg.as<float>(), s.kk.as<float>(), s.vv.as<float>(), w.q_scale, w.k_scale, rope_cos_.as<float>(), rope_sin_.as<float>(), s.q_out.as<float>(), m.st.kc.data(), m.st.vc.data(),
                m.st.ksc.data(), m.st.vsc.data(), kv_dtype_, T, pos0, cfg_.H, cfg_.KV, cfg_.hd, cfg_.rd, opt_.max_ctx, eps(), stream_);
#if defined(STARLIGHT_FN_QSA_INDEX)
    if (idx_active(w, m.st)) idx_update(w, m.st, s.mixed.as<float>(), T, pos0, false);
#endif
    m.history += static_cast<std::uint64_t>(T);
}

bool Engine::mtp_history_gemm(const float* rows, const std::int32_t* next, int n, int pos0) {
#if defined(STARLIGHT_FN_PG_CORE)
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_FN_MTP_HIST_GEMM");
        return !(e && e[0] == '0');
    }();
    constexpr int kMinRows = 32;
    if (!on || !pg_ || !mtp_ || n < kMinRows) return false;
    auto& m = *mtp_;
    auto& p = *pg_;
    kv_tail_ensure(pos0 + n);
    const LayerWeights& w = *m.w->layer;
    if (m.hist_ok < 0) {
        const auto deq = [](const QMat& q) { return q.type == 8 || q.type == 12 || q.type == 13 || q.type == 14 || q.type == 23; };
        m.hist_ok = deq(w.q) && deq(w.k) && deq(w.v) && m.w->eh_first.d && m.w->eh_second.d && w.hc_attn.down.d ? 1 : 0;
        std::fprintf(stderr, "flash_next: MTP head K/V history for prefill chunks: %s\n", m.hist_ok ? "batched GEMMs over the prefill sub-batches (STARLIGHT_FN_MTP_HIST_GEMM=0: slices of 8)" : "slices of 8 (a head matrix has no dequantiser)");
    }
    if (!m.hist_ok) return false;
    const int D = cfg_.D, S = cfg_.stream_elems(), HC = cfg_.HC;
    const int Tmax = p.cb;
    const std::size_t bS = std::size_t(Tmax) * std::size_t(S) * sizeof(float), bD = std::size_t(Tmax) * std::size_t(D) * sizeof(float);
    if (Tmax < kMinRows || !p.qkv.data() || !p.qkv_conv.data() || p.qkv.size() < bS || p.qkv_conv.size() < bS || p.mixed.size() < bD || p.mix_out.size() < bD || p.xbf.size() < bS / 2 ||
        p.inj.size() < std::size_t(Tmax) * sizeof(std::int32_t))
        return false;
    if (pos0 < 0 || pos0 + n > opt_.max_ctx) fail("mtp_history_gemm: position beyond max_ctx");
    void* const stream = reinterpret_cast<void*>(stream_);
    std::int32_t* tok = reinterpret_cast<std::int32_t*>(p.inj.data());
    float* e_buf = p.mix_out.as<float>();
    float* e_n = p.mixed.as<float>();
    float* h_n = p.qkv.as<float>();
    float* xo = p.qkv_conv.as<float>();
    std::uint16_t* xb = p.xbf.as<std::uint16_t>();
    const BMat& W_e = m.eh_swap ? m.w->eh_second : m.w->eh_first;
    const BMat& W_h = m.eh_swap ? m.w->eh_first : m.w->eh_second;
    const float* hw = m.norm1 ? m.w->hnorm1 : m.w->hnorm;
    const float* ew = m.norm1 ? m.w->enorm1 : m.w->enorm;
    p.wc_n = 0;
    for (int i = 0; i < n; i += Tmax) {
        const int T = std::min(Tmax, n - i);
        const float* xr = rows + std::size_t(i) * S;
        cuda_ok(cudaMemcpyAsync(tok, next + i, std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp history tokens");
#if defined(STARLIGHT_FN_DENSE_DECODE) && defined(STARLIGHT_FN_GFX1100)
        if (!k::embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, tok, T, D, e_buf, stream_))
#endif
        bk::iq_embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, tok, T, D, e_buf, stream);
        k::grouped_rmsnorm(e_buf, ew, e_n, T, 1, D, eps(), stream_);
        k::f32_to_bf16(e_n, xb, std::size_t(T) * D, stream_);
        pg_gemm_b(W_e, xb, e_buf, T);
        if (m.hn_stream) k::grouped_rmsnorm(xr, hw, h_n, T, HC, D, eps(), stream_);
        else k::grouped_rmsnorm(xr, hw, h_n, T, 1, S, eps(), stream_);
        k::f32_to_bf16(h_n, xb, std::size_t(T) * S, stream_);
        pg_gemm_b(W_h, xb, xo, HC * T);
        k::mtp_add_embed(xo, e_buf, xo, T, HC, D, stream_);
        pg_hc_pre(w.hc_attn, xo, T, e_n, nullptr);
        k::f32_to_bf16(e_n, xb, std::size_t(T) * D, stream_);
        static const bool skip_q = [] {
            const char* e = std::getenv("STARLIGHT_FN_MTP_HIST_SKIPQ");
            return !(e && e[0] == '0');
        }();
        if (!skip_q) pg_gemm_q(w.q, xb, p.qg.as<float>(), T);
        if (!sab("mtp_hist_nok")) pg_gemm_q(w.k, xb, p.kk.as<float>(), T);
        pg_gemm_q(w.v, xb, p.vv.as<float>(), T);
        ensure_rope_range(pos0 + i, T);
        k::qsa_prep(p.qg.as<float>(), p.kk.as<float>(), p.vv.as<float>(), w.q_scale, w.k_scale, rope_cos_.as<float>(), rope_sin_.as<float>(), p.q_out.as<float>(), m.st.kc.data(), m.st.vc.data(),
                    m.st.ksc.data(), m.st.vsc.data(), kv_dtype_, T, pos0 + i, cfg_.H, cfg_.KV, cfg_.hd, cfg_.rd, opt_.max_ctx, eps(), stream_);
#if defined(STARLIGHT_FN_QSA_INDEX)
        if (idx_active(w, m.st)) pg_idx(w, m.st, xb, T, pos0 + i, T, qsa_cache(m.st, false));
#endif
    }
    m.history += static_cast<std::uint64_t>(n);
    m.hist_gemm_rows += static_cast<std::uint64_t>(n);
    return true;
#else
    (void)rows, (void)next, (void)n, (void)pos0;
    return false;
#endif
}

void Engine::mtp_rows(const float* x_rows, const std::int32_t* own, int T, int pos0) {
    if (!mtp_ || T < 1) return;
    auto& m = *mtp_;
    const std::size_t S = std::size_t(cfg_.stream_elems());
    for (int off = 0; off < T;) {
        const int n = std::min(T - off, kT);
        if (m.q_n > 0 && m.q_pos0 + m.q_n != pos0 + off) fail("mtp_rows: the rows must continue the queue (position " + std::to_string(pos0 + off) + ", queue ends at " + std::to_string(m.q_pos0 + m.q_n) + ")");
        if (m.q_n > 0 && m.q_n + n > kT) {
            std::int32_t nxt[8];
            for (int i = 0; i + 1 < m.q_n; ++i) nxt[i] = m.q_tok[i + 1];
            nxt[m.q_n - 1] = own[off];
            mtp_kv_rows(m.q_rows.as<float>(), nxt, m.q_n, m.q_pos0);
            m.q_pos0 += m.q_n;
            m.q_n = 0;
        }
        if (m.q_n == 0) m.q_pos0 = pos0 + off;
        cuda_ok(cudaMemcpyAsync(m.q_rows.as<float>() + std::size_t(m.q_n) * S, x_rows + std::size_t(off) * S, std::size_t(n) * S * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "mtp queue rows");
        for (int i = 0; i < n; ++i) m.q_tok[m.q_n + i] = own[off + i];
        m.q_n += n;
        off += n;
    }
}

void Engine::mtp_tail(float* x, int idx, const MtpSampling* sp) {
    auto& m = *mtp_;
    auto& s = *sc_;
    const LayerWeights& w = *m.w->layer;
    const int D = cfg_.D, S = cfg_.stream_elems(), V = cfg_.vocab;
    hc_pre(w.hc_ffn, x, 1, s.mixed.as<float>(), s.inj.as<float>());
    mtp_moe_dev(s.mixed.as<float>(), s.moe_out.as<float>());
    k::hc_inject(x, s.moe_out.as<float>(), s.inj.as<float>(), 1, D, stream_);
    cuda_ok(cudaMemcpyAsync(m.xp.data(), x, std::size_t(S) * sizeof(float), cudaMemcpyDeviceToDevice, stream_), "mtp chain");
    hc_pre(m.w->out_hc, x, 1, m.fm.as<float>(), nullptr);
#if defined(__HIP_PLATFORM_AMD__)
    {
        static const char* dump_path = std::getenv("STARLIGHT_FN_DRAFT_DUMP");
        if (dump_path && dump_path[0]) {
            std::vector<float> hv(static_cast<std::size_t>(D));
            cuda_ok(cudaMemcpyAsync(hv.data(), m.fm.data(), hv.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_), "draft dump");
            cuda_ok(cudaStreamSynchronize(stream_), "draft dump sync");
            if (std::FILE* df = std::fopen(dump_path, "ab")) {
                std::fwrite(hv.data(), sizeof(float), hv.size(), df);
                std::fclose(df);
            }
        }
    }
#endif
    quantize(m.fm.as<float>(), D, 1);
    bool split_keys = sp && tp_topk_split(sp->valid);
#if defined(STARLIGHT_FN_DENSE_DECODE)
    if (m.k8_shadow.size()) split_keys = false;
    if (m.k8_shadow.size()) {
        const QMat& lh = globals_->lm_head;
        if (++m.k8_epoch == 0) {
            cuda_ok(cudaMemsetAsync(m.k8_gmax.data(), 0, sizeof(unsigned long long), stream_), "k8 gmax reset");
            m.k8_epoch = 1;
        }
        k::K8Excl kex;
        const unsigned char* kvalid = nullptr;
        float kdelta = m.k8_delta;
        if (sp) {
            kvalid = sp->valid;
            kex.n = sp->excl.n;
            for (int e = 0; e < kex.n; ++e) kex.id[e] = sp->excl.id[e];
            kdelta = m.k8_delta_s * std::max(1.0f, sp->temperature);
        }
        k::k8_scan(m.k8_shadow.data(), s.q8.data(), m.logits.as<float>(), m.k8_gmax.as<unsigned long long>(), m.k8_epoch, lh.n_in, lh.n_out, kvalid, kex, stream_);
        k::k8_rescore(lh.d, s.q8.data(), m.logits.as<float>(), m.k8_gmax.as<unsigned long long>(), m.k8_epoch, kdelta, lh.n_in, lh.n_out, stream_);
        ++m.k8_calls;
        if (m.k8_check > 0 && m.k8_calls % static_cast<std::uint64_t>(m.k8_check) == 0) {
            const k::ArgmaxExcl aex = sp ? sp->excl : k::ArgmaxExcl{};
            matvec(lh, s.q8.data(), m.k8_chk_logits.as<float>(), 1);
            k::argmax_rows(m.logits.as<float>(), 1, V, kvalid, aex, m.amv.as<float>(), m.ami.as<int>(), m.k8_chk_ids.as<int>(), stream_);
            k::argmax_rows(m.k8_chk_logits.as<float>(), 1, V, kvalid, aex, m.amv.as<float>(), m.ami.as<int>(), m.k8_chk_ids.as<int>() + 1, stream_);
            int ids2[2] = {-2, -2};
            cuda_ok(cudaMemcpyAsync(ids2, m.k8_chk_ids.data(), sizeof(ids2), cudaMemcpyDeviceToHost, stream_), "k8 check ids");
            cuda_ok(cudaStreamSynchronize(stream_), "k8 check sync");
            ++m.k8_checked;
            if (ids2[0] != ids2[1]) {
                ++m.k8_miss;
                if (m.k8_miss <= 8) std::fprintf(stderr, "mtp: K8 check MISS at draft step %llu: window argmax %d, exact argmax %d (delta %.1f)\n", static_cast<unsigned long long>(m.k8_calls), ids2[0], ids2[1], kdelta);
            }
            if (m.k8_checked % 256 == 0)
                std::fprintf(stderr, "mtp: K8 check: %llu draft steps compared with the exact head, %llu argmax misses\n", static_cast<unsigned long long>(m.k8_checked), static_cast<unsigned long long>(m.k8_miss));
        }
    } else
#endif
    if (split_keys) {
        TopkReq rq;
        rq.K = sp->K;
        rq.row0 = 0;
        rq.rows = 1;
        rq.valid = sp->valid;
        rq.excl = sp->excl;
        rq.part = m.tk_part.as<unsigned long long>();
        rq.out = m.tk_out.as<unsigned long long>();
        rq.logits = m.logits.as<float>();
        rq.k8_delta = tp_k8_delta(sp->temperature);
        lm_head_topk(s.q8.data(), 1, rq);
    } else
    lm_head_logits(s.q8.data(), 1, m.logits.as<float>());
    if (sp) {
        if (!split_keys) k::topk_rows(m.logits.as<float>(), 1, V, sp->valid, sp->excl, sp->K, m.tk_part.as<unsigned long long>(), m.tk_out.as<unsigned long long>(), stream_);
        if (m.dump)
            cuda_ok(cudaMemcpyAsync(m.tk_dump.as<unsigned long long>() + std::size_t(idx) * k::kTopkMax, m.tk_out.data(), std::size_t(k::kTopkMax) * sizeof(unsigned long long), cudaMemcpyDeviceToDevice, stream_),
                    "mtp dump keys");
        k::sample_ranked(m.tk_out.as<unsigned long long>(), sp->K, sp->temperature, sp->top_p, sp->u[idx], m.drafts_d.as<int>() + idx, stream_, sp->gumbel, sp->seed, sp->index0 + static_cast<std::uint64_t>(idx));
        if (m.keys_on)
            cuda_ok(cudaMemcpyAsync(m.keys_h.data() + std::size_t(idx) * k::kTopkMax, m.tk_out.data(), std::size_t(k::kTopkMax) * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream_), "mtp keys D2H");
        return;
    }
    k::argmax_rows(m.logits.as<float>(), 1, V, nullptr, k::ArgmaxExcl{}, m.amv.as<float>(), m.ami.as<int>(), m.ids_d.as<int>(), stream_);
    cuda_ok(cudaMemcpyAsync(m.drafts_d.as<std::int32_t>() + idx, m.ids_d.data(), sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream_), "mtp draft id");
}

int Engine::mtp_draft(std::int32_t pending, int K, std::int32_t* out, const MtpSampling* sp) {
    if (!mtp_) fail("mtp_draft: no head loaded");
    auto& m = *mtp_;
    auto& s = *sc_;
    const LayerWeights& w = *m.w->layer;
    const int D = cfg_.D, S = cfg_.stream_elems(), HC = cfg_.HC;
    if (m.q_n < 1) fail("mtp_draft: no backbone rows queued (mtp_rows)");
    if (K < 1 || K > kT) fail("mtp_draft: K must be 1.." + std::to_string(kT));
    if (pending < 0 || pending >= cfg_.vocab) fail("mtp_draft: token id out of range");
    const int T = m.q_n, h = m.q_pos0 + T - 1;
    if (h + K > opt_.max_ctx) fail("mtp_draft: chain beyond max_ctx");
    kv_tail_ensure(h + K);
    const double t0 = now_ms();
    std::int32_t nxt[8];
    for (int i = 0; i + 1 < T; ++i) nxt[i] = m.q_tok[i + 1];
    nxt[T - 1] = pending;
    cuda_ok(cudaMemcpyAsync(m.tok_d.data(), nxt, std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "mtp draft tokens");
    mtp_front(m.q_rows.as<float>(), m.tok_d.as<std::int32_t>(), T);
    float* x = m.xo.as<float>();
    hc_pre(w.hc_attn, x, T, s.mixed.as<float>(), s.inj.as<float>());
    qsa(w, m.st, s.mixed.as<float>(), T, m.q_pos0, s.mix_out.as<float>());
    float* xl = x + std::size_t(T - 1) * S;
    k::hc_inject(xl, s.mix_out.as<float>() + std::size_t(T - 1) * D, s.inj.as<float>() + std::size_t(T - 1) * HC, 1, D, stream_);
    mtp_tail(xl, 0, sp);
    for (int c = 1; c < K; ++c) {
        if (sp && sp->gate && m.keys_on) {
            cuda_ok(cudaStreamSynchronize(stream_), "mtp gate sync");
            if (!sp->gate(c - 1, m.keys_h.data() + std::size_t(c - 1) * k::kTopkMax)) { K = c; break; }
        }
        mtp_front(m.xp.as<float>(), m.drafts_d.as<std::int32_t>() + (c - 1), 1);
        hc_pre(w.hc_attn, x, 1, s.mixed.as<float>(), s.inj.as<float>());
        qsa(w, m.st, s.mixed.as<float>(), 1, h + c, s.mix_out.as<float>());
        k::hc_inject(x, s.mix_out.as<float>(), s.inj.as<float>(), 1, D, stream_);
        mtp_tail(x, c, sp);
    }
    cuda_ok(cudaMemcpyAsync(m.drafts_h.data(), m.drafts_d.data(), std::size_t(K) * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "mtp drafts D2H");
    cuda_ok(cudaStreamSynchronize(stream_), "mtp draft sync");
    if (m.dump && sp) cuda_ok(cudaMemcpy(m.dump_h.data(), m.tk_dump.data(), std::size_t(K) * k::kTopkMax * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "mtp dump keys D2H");
    if (m.route_stats) {
        std::vector<std::int32_t> ids(std::size_t(m.dbg_steps) * cfg_.K);
        cuda_ok(cudaMemcpy(ids.data(), m.ids_dbg.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "mtp ids dbg D2H");
        for (std::int32_t e : ids)
            if (e >= 0 && e < cfg_.NE) ++m.use_count[std::size_t(e)];
        m.dbg_steps = 0;
    }
    for (int i = 0; i < K; ++i) out[i] = m.drafts_h[static_cast<std::size_t>(i)];
    m.history += static_cast<std::uint64_t>(T);
    m.steps += static_cast<std::uint64_t>(K);
    m.q_n = 0;
    m.ms += now_ms() - t0;
    return K;
}

void Engine::mtp_chunk_history(const float* rows, const std::int32_t* tokens, int C, int pos0) {
    auto& m = *mtp_;
    kv_tail_ensure(pos0 + C);
    const std::size_t S = std::size_t(cfg_.stream_elems());
    if (m.q_n > 0) {
        if (m.q_pos0 + m.q_n != pos0) fail("mtp_chunk_history: the chunk must continue the queue");
        std::int32_t nxt[8];
        for (int i = 0; i + 1 < m.q_n; ++i) nxt[i] = m.q_tok[i + 1];
        nxt[m.q_n - 1] = tokens[0];
        mtp_kv_rows(m.q_rows.as<float>(), nxt, m.q_n, m.q_pos0);
        m.q_n = 0;
    }
    const int nh = C - 1;
    int i = 0;
    if (mtp_history_gemm(rows, tokens + 1, nh, pos0)) i = nh;
    for (; i < nh; i += kT) {
        const int n = std::min(kT, nh - i);
        mtp_kv_rows(rows + std::size_t(i) * S, tokens + i + 1, n, pos0 + i);
    }
    mtp_rows(rows + std::size_t(C - 1) * S, tokens + C - 1, 1, pos0 + C - 1);
}

void Engine::mtp_auto(bool on) {
    mtp_auto_ = on;
    if (on && !std::getenv("STARLIGHT_FN_PF_WINDOW")) {
        pf_window_ = true;
        if (peer_) peer_->pf_window_ = true;
#if defined(STARLIGHT_FN_CUDA_TQDEC)
        if (gyro_tq_layers(layers_)) {
            pf_window_ = false;
            if (peer_) peer_->pf_window_ = false;
        }
#endif
    }
}

void Engine::mtp_route_report() const {
    if (!mtp_ || !mtp_->route_stats) return;
    std::vector<std::uint32_t> v = mtp_->use_count;
    std::sort(v.begin(), v.end(), std::greater<std::uint32_t>());
    std::uint64_t tot = 0;
    for (auto c : v) tot += c;
    int distinct = 0;
    for (auto c : v) distinct += c > 0;
    std::fprintf(stderr, "mtp route stats: %llu selections over %d distinct experts of %d; cumulative share of the top N experts:", static_cast<unsigned long long>(tot), distinct, cfg_.NE);
    std::uint64_t acc = 0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        acc += v[i];
        const std::size_t n = i + 1;
        if (n == 16 || n == 32 || n == 64 || n == 96 || n == 128 || n == 192 || n == 256 || n == 384 || n == 512) std::fprintf(stderr, " top%zu=%.1f%%", n, 100.0 * double(acc) / double(std::max<std::uint64_t>(1, tot)));
    }
    std::fprintf(stderr, "\n");
    if (!mtp_->route_path.empty()) {
        std::vector<int> ord(mtp_->use_count.size());
        for (std::size_t i = 0; i < ord.size(); ++i) ord[i] = static_cast<int>(i);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return mtp_->use_count[std::size_t(a)] > mtp_->use_count[std::size_t(b)]; });
        if (std::FILE* fp = std::fopen(mtp_->route_path.c_str(), "w")) {
            for (int e : ord) std::fprintf(fp, "%d %u\n", e, static_cast<unsigned>(mtp_->use_count[std::size_t(e)]));
            std::fclose(fp);
        }
    }
}
