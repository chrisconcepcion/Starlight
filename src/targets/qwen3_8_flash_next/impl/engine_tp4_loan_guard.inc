void Engine::loan_zone_note(std::uint8_t* at, std::size_t logical, const std::string& name, std::size_t guard) {
    if (loan_guard_bytes_ == 0 || !at) return;
    loan_zones_.push_back(LoanZone{at, logical, guard ? guard : loan_guard_bytes_, name});
}

void Engine::loan_geometry_log() {
    if (loan_geometry_said_) return;
    loan_geometry_said_ = true;
    for (std::size_t k = 0; k < xcs_.size(); ++k) {
        const auto& p = *xcs_[k];
        const std::uint8_t* base = const_cast<ExpertCache&>(p).addr(0);
        const std::size_t lo_slot = std::size_t(p.n_primary - p.lent);
        char strip[200] = "; this loan lent nothing from the pool";
        if (p.lent > 0) {
            const LoanZone* z = nullptr;
            const std::string want = "front_pool" + std::to_string(k);
            for (const auto& w : loan_zones_)
                if (w.name == want) z = &w;
            if (z) {
                const std::size_t s0 = std::size_t(z->at - base) / p.slot_bytes;
                std::snprintf(strip, sizeof strip, "; FRONT strip slots [%zu, %zu) = %zu KiB", s0, s0 + z->guard / p.slot_bytes, z->guard >> 10);
            } else {
                std::snprintf(strip, sizeof strip, "; NO FRONT STRIP although this loan lent %d slots of the pool", p.lent);
            }
        }
        std::fprintf(stderr, "flash_next: loan geometry (rank %d, first loan): pool %zu slab [%p, %p) = %d slots of %zu KiB, lent now slots [%zu, %d) = [%p, %p)%s\n", tp_rank_, k, static_cast<const void*>(base),
                     static_cast<const void*>(base + std::size_t(p.n_primary) * p.slot_bytes), p.n_primary, p.slot_bytes >> 10, lo_slot, p.n_primary, static_cast<const void*>(base + lo_slot * p.slot_bytes),
                     static_cast<const void*>(base + std::size_t(p.n_primary) * p.slot_bytes), strip);
    }
}

void Engine::loan_zones_arm() {
    if (loan_zones_.empty()) return;
    std::size_t total = 0, nfront = 0;
    for (const auto& z : loan_zones_) {
        const std::size_t arm = loanguard::sample_bytes(z.guard);
        if (loanguard::sweep_on_host()) {
            std::memset(static_cast<std::uint8_t*>(z.at) + z.logical, loanguard::kCanary, arm);
        } else {
            cuda_ok(cudaMemsetAsync(z.at + z.logical, loanguard::kCanary, arm, stream_), "loan guard: the canary");
        }
        total += arm;
        if (z.name.rfind("front_", 0) == 0) ++nfront;
    }
    std::fprintf(stderr, "flash_next: loan guard (rank %d): %zu zones of %zu KiB armed after the lent buffers (STARLIGHT_FN_LOAN_GUARD; %.1f MiB of the loan; %zu of the zones are FRONT strips under the lowest lent buffer of a pool or a borrowed region)\n", tp_rank_, loan_zones_.size(), loan_guard_bytes_ >> 10,
                 double(total) / 1048576.0, nfront);
    if (tp_rank_ == 1 && sab("loan_underrun")) {
        for (const auto& z : loan_zones_) {
            if (z.name.rfind("front_pool", 0) != 0) continue;
            constexpr std::size_t kUnder = 4096;
            if (z.guard >= 2 * kUnder) {
                cuda_ok(cudaMemsetAsync(z.at + z.guard - kUnder, 0, kUnder, stream_), "loan guard: sabotage loan_underrun");
                std::fprintf(stderr, "flash_next: SABOTAGE loan_underrun: rank 1 writes %zu zero bytes right BEFORE the lowest lent buffer of %s\n", kUnder, z.name.c_str());
            } else {
                std::fprintf(stderr, "flash_next: SABOTAGE loan_underrun refused: the strip (%zu bytes) is under twice the write\n", z.guard);
            }
            break;
        }
    }
    if (tp_rank_ == 0 && sab("loan_underrun_park")) {
        for (const auto& z : loan_zones_) {
            if (z.name.rfind("front_park", 0) != 0) continue;
            constexpr std::size_t kUnder = 4096;
            if (z.guard >= 2 * kUnder) {
                cuda_ok(cudaMemsetAsync(z.at + z.guard - kUnder, 0, kUnder, stream_), "loan guard: sabotage loan_underrun_park");
                std::fprintf(stderr, "flash_next: SABOTAGE loan_underrun_park: rank 0 writes %zu zero bytes right BEFORE the first buffer taken from the borrowed region of %s\n", kUnder, z.name.c_str());
            } else {
                std::fprintf(stderr, "flash_next: SABOTAGE loan_underrun_park refused: the strip (%zu bytes) is under twice the write\n", z.guard);
            }
            break;
        }
    }
    if (tp_rank_ == 1 && sab("loan_overrun")) {
        for (const auto& z : loan_zones_) {
            if (z.name != "h") continue;
            constexpr std::size_t kOver = 4096;
            if (z.guard >= 2 * kOver) {
                cuda_ok(cudaMemsetAsync(z.at + z.logical, 0, kOver, stream_), "loan guard: sabotage loan_overrun");
                std::fprintf(stderr, "flash_next: SABOTAGE loan_overrun: rank 1 writes %zu zero bytes right behind the buffer h (%zu bytes)\n", kOver, z.logical);
            } else {
                std::fprintf(stderr, "flash_next: SABOTAGE loan_overrun refused: the guard (%zu bytes) is under twice the overrun\n", z.guard);
            }
            break;
        }
    }
}

int Engine::loan_zones_check(const char* when) {
    if (loan_zones_.empty()) return 0;
    int hit = 0;
    std::size_t read = 0;
    const auto verify = [&](const LoanZone& z, const std::uint8_t* host) {
        const std::size_t seen = loanguard::sample_bytes(z.guard);
        read += seen;
        if (loanguard::zone_clean(host, seen)) return;
        std::size_t first = seen, nbad = 0;
        unsigned firstv = 0;
        for (std::size_t i = 0; i < seen; ++i) {
            if (host[i] == loanguard::kCanary) continue;
            if (nbad == 0) {
                first = i;
                firstv = host[i];
            }
            ++nbad;
        }
        if (nbad > 0) {
            ++hit;
            const bool front = z.name.rfind("front_", 0) == 0;
            char where[200] = "";
            if (front) std::snprintf(where, sizeof where, " [a FRONT strip: a write BEFORE the first byte of the lowest lent buffer of its pool or region, its first changed byte lies %zu bytes below it]", z.guard - first);
            std::fprintf(stderr, "flash_next: LOAN GUARD VIOLATION (rank %d, %s): the buffer %s (%zu bytes) was overrun: %zu of its %zu guard bytes changed, the first one %zu bytes past its end (value 0x%02x)%s\n", tp_rank_, when, z.name.c_str(), z.logical, nbad, z.guard, first, firstv, where);
        }
    };
    {
        constexpr std::size_t kStage = std::size_t(32) << 20;
        static std::mutex chk_mu;
        static auto* const chk = new PinnedArray<std::uint8_t>();
        std::lock_guard<std::mutex> lg(chk_mu);
        std::size_t total = 0, widest = 0;
        for (const auto& z : loan_zones_) {
            const std::size_t seen = loanguard::sample_bytes(z.guard);
            total += seen;
            widest = std::max(widest, seen);
        }
        const std::size_t want = std::max(widest, std::min(kStage, total));
        if (chk->n < want) *chk = PinnedArray<std::uint8_t>(want);
        if (loanguard::sweep_on_host()) {
            cuda_ok(cudaStreamSynchronize(stream_), "loan guard: read back (sync)");
            for (const auto& z : loan_zones_) verify(z, static_cast<const std::uint8_t*>(z.at) + z.logical);
            std::fprintf(stderr, "flash_next: loan guard (rank %d, %s): %zu zones, %zu KiB read back on the host: %s\n",
                         tp_rank_, when, loan_zones_.size(), read >> 10, hit ? "VIOLATED" : "clean");
            loan_zones_.clear();
            return hit;
        }
        std::size_t b0 = 0;
        while (b0 < loan_zones_.size()) {
            std::size_t b1 = b0, bytes = 0;
            while (b1 < loan_zones_.size() && bytes + loanguard::sample_bytes(loan_zones_[b1].guard) <= chk->n) {
                const auto& z = loan_zones_[b1];
                const std::size_t seen = loanguard::sample_bytes(z.guard);
                cuda_ok(cudaMemcpyAsync(chk->data() + bytes, z.at + z.logical, seen, cudaMemcpyDeviceToHost, stream_), "loan guard: read back");
                bytes += seen;
                ++b1;
            }
            cuda_ok(cudaStreamSynchronize(stream_), "loan guard: read back (sync)");
            std::size_t off = 0;
            for (std::size_t k = b0; k < b1; ++k) {
                verify(loan_zones_[k], chk->data() + off);
                off += loanguard::sample_bytes(loan_zones_[k].guard);
            }
            b0 = b1;
        }
    }
    std::fprintf(stderr, "flash_next: loan guard (rank %d, %s): %zu zones, %zu KiB read back: %s\n", tp_rank_, when, loan_zones_.size(), read >> 10, hit ? "VIOLATED" : "clean");
    loan_zones_.clear();
    return hit;
}

