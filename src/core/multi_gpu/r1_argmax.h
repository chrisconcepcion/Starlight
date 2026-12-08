#pragma once
#include <cstddef>
#include <cstdint>

namespace starlight::multi_gpu {

struct R1RankBuffers {
    void*  send       = nullptr;
    void*  recv       = nullptr;
    float* conf_host  = nullptr;
    float* conf_dev   = nullptr;
};

void set_r1_prompt_tag(std::uint64_t tag);
std::uint64_t get_r1_prompt_tag();

void c_reset_pass();
int  c_pass();

void c_dump_bf16(const char* phase, int round, int lane, const void* dev_bf16, int n_elem,
                 void* vstream);
void c_advance_pass();

void r1_allreduce_argmax(void* comm, int rank, int world, const void* logits_bf16, int n_rows,
                         std::size_t T, const int* draft_vocab_ids, void* out_token_i32,
                         bool emit_conf, std::uint64_t step, const R1RankBuffers& bufs,
                         void* stream);

}
