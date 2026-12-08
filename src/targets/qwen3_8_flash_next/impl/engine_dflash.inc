namespace dfd = starlight::flash_next::dfdraft;

void Engine::dflash_load(const std::string& path) {
    if (dfd_) fail("dflash_load: a drafter is already loaded");
    if (mtp_) fail("dflash_load: the MTP head is loaded -- the two drafters are alternatives (--drafter dflash replaces the head; its VRAM stays free for the expert cache)");
    const double t0 = now_ms();
    auto d = std::make_unique<Dfd>();
    std::vector<std::int64_t> ids = cfg_.vocab_old_ids;
    if (ids.empty()) {
        ids.resize(static_cast<std::size_t>(cfg_.vocab));
        std::iota(ids.begin(), ids.end(), std::int64_t(0));
    }
    try {
        d->d = std::make_unique<dfd::Drafter>(path, dfd::vocab_hash(ids), cfg_.vocab, stream_);
    } catch (const std::exception& e) {
        fail(std::string("dflash_load: ") + e.what());
    }
    const std::size_t V = static_cast<std::size_t>(cfg_.vocab);
    d->anchor = DeviceBuffer(std::size_t(cfg_.D) * sizeof(float));
    d->tok_d = DeviceBuffer(sizeof(std::int32_t));
    d->logits = DeviceBuffer(std::size_t(dfd::kSlots) * V * sizeof(float));
    d->tk_part = DeviceBuffer(std::size_t(dfd::kSlots) * k::kTopkBlocks * k::kTopkMax * sizeof(unsigned long long));
    d->tk_out = DeviceBuffer(std::size_t(dfd::kSlots) * k::kTopkMax * sizeof(unsigned long long));
    d->out_d = DeviceBuffer(std::size_t(dfd::kSlots) * sizeof(std::int32_t));
    d->out_h = PinnedArray<std::int32_t>(dfd::kSlots);
    if (!std::getenv("STARLIGHT_FN_PF_WINDOW")) pf_window_ = true;
    std::fprintf(stderr, "dflash: drafter loaded in %.1f s: %.2f GiB on the device (weights + rings + scratch) + %.1f MiB of head logits; the MTP head is not loaded\n", (now_ms() - t0) / 1000.0,
                 double(d->d->device_bytes()) / 1073741824.0, double(d->logits.size() + d->tk_part.size()) / 1048576.0);
    dfd_ = std::move(d);
}

void Engine::dflash_forget() {
    if (dfd_) dfd_->d->forget();
}

void Engine::dflash_tap_chunk(int layer, int C, int pos0) {
    const int slot = dfd::tap_slot(layer);
    if (slot < 0) return;
    auto& c = *ck_;
    const bool pend = c.pend_inj;
#if defined(STARLIGHT_FN_CUDA_LOOP_ADAPTER)
    if (loop_adapter_ && loop_adapter_->has_dflash_bridge(layer)) {
        const float* h_br = loop_adapter_->prepare_dflash_tap(
            layer, c.x.as<float>(), C, cfg_.HC,
            pend ? c.moe_out.as<float>() : nullptr, pend ? c.inj.as<float>() : nullptr,
            pend && abl_r_.data() ? abl_r_.as<float>() : nullptr, stream_);
        dfd_->d->tap_rows(slot, h_br, C, pos0, 1, nullptr, nullptr, nullptr);
        return;
    }
#endif
    dfd_->d->tap_rows(slot, c.x.as<float>(), C, pos0, cfg_.HC, pend ? c.moe_out.as<float>() : nullptr, pend ? c.inj.as<float>() : nullptr, pend && abl_r_.data() ? abl_r_.as<float>() : nullptr);
}

int Engine::dflash_draft(std::int32_t pending, int pos, int K, std::int32_t* out, const MtpSampling* sp, bool coupled) {
    if (!dfd_) fail("dflash_draft: no drafter loaded");
    auto& d = *dfd_;
    const int D = cfg_.D, V = cfg_.vocab;
    if (K < 1 || K > dfd::kSlots) fail("dflash_draft: K must be 1.." + std::to_string(dfd::kSlots));
    if (pending < 0 || pending >= V) fail("dflash_draft: token id out of range");
    const double t0 = now_ms();
    const int lo = d.d->prepare(pos);
    if (lo < 0) {
        d.skipped += 1;
        return 0;
    }
    void* const stream = reinterpret_cast<void*>(stream_);
    cuda_ok(cudaMemcpyAsync(d.tok_d.data(), &pending, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream_), "dflash anchor token");
    bk::iq_embed_rows(globals_->embed.type, globals_->embed.d, globals_->embed_row_bytes, d.tok_d.as<std::int32_t>(), 1, D, d.anchor.as<float>(), stream);
    d.d->block(d.anchor.as<float>(), pos, lo);
    quantize(d.d->slots(), D, dfd::kSlots);
    matvec(globals_->lm_head, sc_->q8.data(), d.logits.as<float>(), dfd::kSlots);
    k::topk_rows(d.logits.as<float>(), dfd::kSlots, V, sp ? sp->valid : nullptr, sp ? sp->excl : k::ArgmaxExcl{}, dfd::kTopk, d.tk_part.as<unsigned long long>(), d.tk_out.as<unsigned long long>(), stream_);
    dfd::Select sel;
    if (coupled && sp) {
        sel.coupled = true;
        sel.temperature = sp->temperature;
        sel.top_p = sp->top_p;
        sel.top_k = sp->K;
        sel.gumbel = sp->gumbel;
        sel.seed = sp->seed;
        sel.index0 = sp->index0;
        for (int i = 0; i < dfd::kSlots; ++i) sel.u[i] = sp->u[i];
    }
    d.d->select(d.tk_out.as<unsigned long long>(), k::kTopkMax, pending, sel, d.out_d.as<int>());
    cuda_ok(cudaMemcpyAsync(d.out_h.data(), d.out_d.data(), std::size_t(dfd::kSlots) * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream_), "dflash chain D2H");
    cuda_ok(cudaStreamSynchronize(stream_), "dflash draft sync");
    for (int i = 0; i < K; ++i) out[i] = d.out_h[static_cast<std::size_t>(i)];
    d.drafts += 1;
    d.rows_drafted += static_cast<std::uint64_t>(K);
    d.ms += now_ms() - t0;
    return K;
}

std::string Engine::dflash_report() {
    if (!dfd_) return {};
    auto& d = *dfd_;
    const auto st = d.d->stats();
    char buf[320];
    std::snprintf(buf, sizeof(buf), "dflash: %llu drafts (%llu skipped: taps missing), %.2f ms per draft (host wall, incl. the head matvec + top-k + the wait), %llu rows tapped, %llu window rows built, %llu block passes",
                  static_cast<unsigned long long>(d.drafts), static_cast<unsigned long long>(d.skipped), d.drafts ? d.ms / double(d.drafts) : 0.0, static_cast<unsigned long long>(st.taps - d.prev.taps),
                  static_cast<unsigned long long>(st.ctx_rows - d.prev.ctx_rows), static_cast<unsigned long long>(st.blocks - d.prev.blocks));
    d.drafts = d.skipped = d.rows_drafted = 0;
    d.ms = 0;
    d.prev = st;
    return buf;
}
