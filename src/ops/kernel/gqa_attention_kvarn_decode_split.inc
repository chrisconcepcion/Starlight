inline __global__ void gqa_attention_kvarn_decode_split_kernel(
    const __nv_bfloat16* q, const std::int32_t* positions, float scale,
    const std::uint8_t* k_codes, const std::uint8_t* v_codes, const float* scales,
    const std::int32_t* block_table, const __nv_bfloat16* tail_k, const __nv_bfloat16* tail_v,
    float* part_m, float* part_l, float* part_acc,
    int q_heads, int kv_heads, int tokens, int packed_pages, int tail_count, int layer,
    int n_layers, int n_heads_scale, int n_pages_scale, int physical_pages) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int sp      = static_cast<int>(blockIdx.z);
    if (kv_head >= kv_heads || sp >= kKvarnDecodeSplits) { return; }

    extern __shared__ char raw[];
    auto& sm = *reinterpret_cast<KvarnDecodeShared*>(raw);

    const int group = q_heads / kv_heads;
    if (group > kKvarnDecodeGroupMax) { return; }
    const int rows  = group * tokens;
    if (rows > kKvarnTileRows) { return; }
    const int q_head0 = kv_head * group;
    const int d       = static_cast<int>(threadIdx.x);
    const int warp    = d >> 5;
    const int lane    = d & 31;

#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const int tq_r = r / group;
        const int g_r  = r % group;
        sm.X[d] = __bfloat162float(q[d + kKvarnAttnD * (q_head0 + g_r + q_heads * tq_r)]);
        __syncthreads();
        kvarn_fwht_vec(&sm.X[0]);
        sm.q_rot[r][d] = __float2bfloat16(sm.X[d]);
        sm.pos_r[r] =
            static_cast<float>(positions[tq_r]);
        __syncthreads();
    }

    float m_i[kKvarnTileRows];
    float l_i[kKvarnTileRows];
    float acc[kKvarnTileRows];
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        m_i[r] = -CUDART_INF_F;
        l_i[r] = 0.0f;
        acc[r] = 0.0f;
    }

    const int pages_per_split = (packed_pages + kKvarnDecodeSplits - 1) / kKvarnDecodeSplits;
    const int lp0 = sp * pages_per_split;
    const int lp1 = min(packed_pages, lp0 + pages_per_split);

    for (int lp = lp0; lp < lp1; ++lp) {
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) { continue; }
        const std::size_t base =
            static_cast<std::size_t>(kv_head) +
            static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads);
        {
            const uint4* ks = reinterpret_cast<const uint4*>(k_codes + base * kKvarnKCodeBytes);
            uint4* kd = reinterpret_cast<uint4*>(sm.k_codes);
#pragma unroll
            for (int i = d; i < kKvarnKCodeBytes / 16; i += kKvarnAttnThreads) { kd[i] = ks[i]; }
            const uint4* vs = reinterpret_cast<const uint4*>(v_codes + base * kKvarnVCodeBytes);
            uint4* vd = reinterpret_cast<uint4*>(sm.v_codes);
#pragma unroll
            for (int i = d; i < kKvarnVCodeBytes / 16; i += kKvarnAttnThreads) { vd[i] = vs[i]; }
        }
        sm.s_col_k[d] = kvarn_scale_at(scales, layer, kv_head, phys, d, n_layers,
                                       n_heads_scale, n_pages_scale);
        sm.zp_k[d]    = kvarn_scale_at(scales, layer, kv_head, phys, 256 + d, n_layers,
                                       n_heads_scale, n_pages_scale);
        sm.s_col_v[d] = kvarn_scale_at(scales, layer, kv_head, phys, 576 + d, n_layers,
                                       n_heads_scale, n_pages_scale);
        if (d < kKvarnAttnG) {
            sm.s_row_k[d] = kvarn_scale_at(scales, layer, kv_head, phys, 512 + d, n_layers,
                                           n_heads_scale, n_pages_scale);
            sm.zp_v[d]    = kvarn_scale_at(scales, layer, kv_head, phys, 832 + d, n_layers,
                                           n_heads_scale, n_pages_scale);
            sm.s_row_v[d] = kvarn_scale_at(scales, layer, kv_head, phys, 1088 + d, n_layers,
                                           n_heads_scale, n_pages_scale);
        }
        __syncthreads();
        const int key_base = lp * kKvarnAttnG;

        for (int r = warp; r < rows; r += 8) {
            const float pos_r = sm.pos_r[r];
            float c_part = 0.0f;
            for (int d2 = lane; d2 < kKvarnAttnD; d2 += 32) {
                c_part += static_cast<float>(sm.q_rot[r][d2]) * sm.zp_k[d2];
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                c_part += __shfl_down_sync(0xffffffffu, c_part, offset);
            }
            c_part = __shfl_sync(0xffffffffu, c_part, 0);
            sm.c_bias[r] = c_part;
            const int row = lane >> 2;
            const int sub = lane & 3;
            for (int pass = 0; pass < kKvarnAttnG / 8; ++pass) {
                const int j   = pass * 8 + row;
                const int key = key_base + j;
                float sres    = 0.0f;
                if (key <= static_cast<int>(pos_r)) {
#pragma unroll 8
                    for (int ch = sub; ch < kKvarnAttnD; ch += 4) {
                        const std::uint8_t byte = sm.k_codes[ch * (kKvarnAttnG / 2) + (j >> 1)];
                        const float u =
                            static_cast<float>((j & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F));
                        sres += static_cast<float>(sm.q_rot[r][ch]) * sm.s_col_k[ch] * u;
                    }
                    sres += __shfl_down_sync(0xffffffffu, sres, 2);
                    sres += __shfl_down_sync(0xffffffffu, sres, 1);
                }
                if (sub == 0) {
                    sm.prob[r][j] = (key <= static_cast<int>(pos_r))
                                        ? (sm.s_row_k[j] * (sres + c_part) * scale)
                                        : -CUDART_INF_F;
                }
            }
        }
        __syncthreads();

        kvarn_dequant_v(sm.v_codes, scales, layer, kv_head, phys, n_layers, n_heads_scale,
                        n_pages_scale, sm.X);

#pragma unroll 1
        for (int r = 0; r < rows; ++r) {
            const float pos_r = sm.pos_r[r];
            if (d == 0) {
                float row_max = -CUDART_INF_F;
                for (int j = 0; j < kKvarnAttnG; ++j) {
                    if (key_base + j <= static_cast<int>(pos_r)) {
                        row_max = fmaxf(row_max, sm.prob[r][j]);
                    }
                }
                float sum = 0.0f;
                for (int j = 0; j < kKvarnAttnG; ++j) {
                    if (key_base + j > static_cast<int>(pos_r) || !(row_max > -1.0e30f)) {
                        sm.prob[r][j] = 0.0f;
                    } else {
                        sm.prob[r][j] = expf(sm.prob[r][j] - row_max);
                        sum += sm.prob[r][j];
                    }
                }
                sm.tile_max = row_max;
                sm.tile_sum = sum;
            }
            __syncthreads();
            const float new_m = sm.tile_max;
            const float mx    = fmaxf(m_i[r], new_m);
            const float alpha = (m_i[r] > -1.0e30f) ? expf(m_i[r] - mx) : 0.0f;
            const float beta  = (new_m > -1.0e30f) ? expf(new_m - mx) : 0.0f;
            acc[r] *= alpha;
            l_i[r]  = l_i[r] * alpha + sm.tile_sum * beta;
            m_i[r]  = mx;
            float pv = 0.0f;
            for (int j = 0; j < kKvarnAttnG; ++j) {
                pv += sm.prob[r][j] * sm.X[d * kKvarnAttnG + j];
            }
            acc[r] += pv * beta;
            __syncthreads();
        }
    }

    if (sp == kKvarnDecodeSplits - 1 && tail_count > 0 && tail_k != nullptr &&
        tail_v != nullptr) {
        const int key_base = packed_pages * kKvarnAttnG;
#pragma unroll 1
        for (int r = 0; r < rows; ++r) {
            const int tq_r = r / group;
            const int pos_r = positions[tq_r];
            const float qv =
                __bfloat162float(q[d + kKvarnAttnD * (q_head0 + (r % group) + q_heads * tq_r)]);
            for (int j = 0; j < tail_count; ++j) {
                float s = 0.0f;
                if (key_base + j <= pos_r) {
                    const float kv = __bfloat162float(
                        tail_k[j + kKvarnAttnG * (d + kKvarnAttnD * kv_head)]);
                    s = qv * kv * scale;
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    s += __shfl_down_sync(0xffffffffu, s, offset);
                }
                if ((d & 31) == 0) { sm.warp_s[d / 32] = s; }
                __syncthreads();
                float tot = (d < 8) ? sm.warp_s[d] : 0.0f;
                for (int offset = 4; offset > 0; offset >>= 1) {
                    tot += __shfl_down_sync(0x000000ffu, tot, offset);
                }
                if (d == 0) {
                    sm.prob[r][j] = (key_base + j <= pos_r) ? tot : -CUDART_INF_F;
                }
                __syncthreads();
            }
            if (d == 0) {
                float row_max = -CUDART_INF_F;
                for (int j = 0; j < tail_count; ++j) {
                    if (key_base + j <= pos_r) { row_max = fmaxf(row_max, sm.prob[r][j]); }
                }
                float sum = 0.0f;
                for (int j = 0; j < tail_count; ++j) {
                    if (key_base + j > pos_r || !(row_max > -1.0e30f)) {
                        sm.prob[r][j] = 0.0f;
                    } else {
                        sm.prob[r][j] = expf(sm.prob[r][j] - row_max);
                        sum += sm.prob[r][j];
                    }
                }
                sm.tile_max = row_max;
                sm.tile_sum = sum;
            }
            __syncthreads();
            const float new_m = sm.tile_max;
            const float mx    = fmaxf(m_i[r], new_m);
            const float alpha = (m_i[r] > -1.0e30f) ? expf(m_i[r] - mx) : 0.0f;
            const float beta  = (new_m > -1.0e30f) ? expf(new_m - mx) : 0.0f;
            acc[r] *= alpha;
            l_i[r]  = l_i[r] * alpha + sm.tile_sum * beta;
            m_i[r]  = mx;
            float pv = 0.0f;
            for (int j = 0; j < tail_count; ++j) {
                const float vv =
                    __bfloat162float(tail_v[d + kKvarnAttnD * (j + kKvarnAttnG * kv_head)]);
                pv += sm.prob[r][j] * vv;
            }
            acc[r] += pv * beta;
            __syncthreads();
        }
    }

#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const int tq_r     = r / group;
        const std::size_t slot =
            (static_cast<std::size_t>(sp) * kv_heads + kv_head) * tokens + tq_r;
        const std::size_t ml_idx = slot * kKvarnQBlockGroup;
        part_m[ml_idx + (r % group)] = m_i[r];
        part_l[ml_idx + (r % group)] = l_i[r];
        part_acc[slot * kKvarnQBlockGroup * kKvarnAttnD +
                 static_cast<std::size_t>(r % group) * kKvarnAttnD + d] = acc[r];
    }
}

inline __global__ void gqa_attention_kvarn_decode_merge_kernel(
    const float* part_m, const float* part_l, const float* part_acc,
    __nv_bfloat16* out, int q_heads, int kv_heads, int tokens) {
    const int kv_head = static_cast<int>(blockIdx.x);
    const int tq      = static_cast<int>(blockIdx.y);
    const int d       = static_cast<int>(threadIdx.x);
    if (kv_head >= kv_heads || tq >= tokens) { return; }
    const int group   = q_heads / kv_heads;
    const int q_head0  = kv_head * group;

#pragma unroll 1
    for (int g = 0; g < group; ++g) {
        auto ml_at = [&](int sIdx) {
            return (static_cast<std::size_t>(sIdx) * kv_heads + kv_head) * tokens * kKvarnQBlockGroup +
                   static_cast<std::size_t>(tq) * kKvarnQBlockGroup + g;
        };
        float gm = -CUDART_INF_F;
        for (int sIdx = 0; sIdx < kKvarnDecodeSplits; ++sIdx) {
            gm = fmaxf(gm, part_m[ml_at(sIdx)]);
        }
        if (!(gm > -1.0e30f)) {
            out[d + kKvarnAttnD * (q_head0 + g + q_heads * tq)] = __float2bfloat16(0.0f);
            continue;
        }
        float o       = 0.0f;
        float l_total = 0.0f;
        for (int sIdx = 0; sIdx < kKvarnDecodeSplits; ++sIdx) {
            const std::size_t mi = ml_at(sIdx);
            const float m_s = part_m[mi];
            const float l_s = part_l[mi];
            const float w   = (m_s > -1.0e30f) ? expf(m_s - gm) : 0.0f;
            o += w * part_acc[mi * kKvarnAttnD + d];
            l_total += w * l_s;
        }
        const float inv = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
        out[d + kKvarnAttnD * (q_head0 + g + q_heads * tq)] =
            __float2bfloat16(o * inv);
    }
}
