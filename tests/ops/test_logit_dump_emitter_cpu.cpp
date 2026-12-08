#include "ops/wrapper/logit_dump.h"
#include "ops/launcher/argmax.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <sstream>
#include <string>
#include <vector>

using starlight::ops::LogitDumpRow;
using starlight::ops::logit_dump_line;
using starlight::ops::logit_dump_scan;

namespace {

int failures = 0;
void check(const char* name, bool cond) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) { ++failures; }
}

constexpr int kV = 8;

float bf16_exact(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    const std::uint32_t r = u & 0xFFFF0000u;
    float out;
    std::memcpy(&out, &r, 4);
    return out;
}
bool domain_honest(float f) { return bf16_exact(f) == f; }

struct ForkSpec {
    int fork_t;
    float ctrl_self, ctrl_alt, cand_self, cand_alt;
    bool trap_control;
};

std::string emit_arm(const ForkSpec& fs, bool control_arm) {
    std::ostringstream o;
    for (int t = 0; t < 6; ++t) {
        float col[kV];
        for (int i = 0; i < kV; ++i) col[i] = static_cast<float>(i) * 0.5f + 1.0f;
        if (t == fs.fork_t) {
            const float self = control_arm ? fs.ctrl_self : fs.cand_self;
            const float alt  = control_arm ? fs.ctrl_alt  : fs.cand_alt;
            col[2] = self;
            col[3] = alt;
        }
        for (int i = 0; i < kV; ++i) {
            if (!domain_honest(col[i])) {
                std::printf("  [FAIL] domain dishonesty: value %g not bf16-exact\n", col[i]);
                ++failures;
            }
        }
        LogitDumpRow r = logit_dump_scan(col, kV);
        if (control_arm && fs.trap_control) {
            r.rival_id = r.chosen_id; r.rival_z = r.chosen_z;
        }
        o << logit_dump_line(control_arm ? "control" : "candidate", t, r) << "\n";
    }
    return o.str();
}

bool file_of(const std::string& path, const std::string& body) {
    std::ofstream f(path);
    if (!f) return false;
    f << body;
    return true;
}

std::string census_path() {
    if (const char* env = getenv("ACT222_CENSUS_BIN"); env && env[0]) { return env; }
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::string dir(buf);
        dir = dir.substr(0, dir.rfind('/'));
        std::string cand = dir + "/act222_logit_census";
        if (access(cand.c_str(), X_OK) == 0) { return cand; }
    }
    return "act222_logit_census";
}

std::string run_census(const std::string& fa, const std::string& fb, int& rc) {
    std::string cmd = census_path() + " " + fa + " " + fb + " 2>&1";
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) { rc = -1; return "popen failed"; }
    char buf[512];
    while (fgets(buf, sizeof buf, p)) out += buf;
    rc = pclose(p);
    return out;
}

}

int main() {
    {
        float col[kV];
        for (int i = 0; i < kV; ++i) col[i] = 1.0f;
        auto r = logit_dump_scan(col, kV);
        check("scan: all-equal domain picks id 0, rival id 1 (NEVER a copy)",
              r.chosen_id == 0 && r.rival_id == 1 && r.chosen_z == r.rival_z);
        col[5] = 3.0f; col[6] = 2.0f;
        r = logit_dump_scan(col, kV);
        check("scan: unique max wins, rival is the DISTINCT second",
              r.chosen_id == 5 && r.rival_id == 6 && r.chosen_z == 3.0f && r.rival_z == 2.0f);
        col[0] = 3.0f;
        r = logit_dump_scan(col, kV);
        check("scan: tie prefers LOWER id (argmax.cuh grammar), rival still distinct",
              r.chosen_id == 0 && r.rival_id != 0 && r.rival_z == 3.0f);
        LogitDumpRow tr{7, 9.0f, 9, 9.0f};
        const std::string line = logit_dump_line("control", 3, tr);
        check("render: contract shape (token==top0.id, chosen==top0.z, rival second)",
              line.find("\"token\":7") != std::string::npos &&
              line.find("\"chosen_logit\":9") != std::string::npos &&
              line.find("{\"id\":7,\"z\":9},{\"id\":9,\"z\":9}") != std::string::npos);
    }

    const std::string dir = "/tmp/act223_";

    {
        const ForkSpec fs{-1, 0, 0, 0, 0, false};
        const std::string a = emit_arm(fs, true), b = emit_arm(fs, false);
        int rc = 0;
        if (file_of(dir + "a1.jsonl", a) && file_of(dir + "b1.jsonl", b)) {
            std::string out = run_census(dir + "a1.jsonl", dir + "b1.jsonl", rc);
            check("f1 round-trip: identical streams -> flips 0",
                  rc == 0 && out.find("flips 0") != std::string::npos);
        } else check("f1 files writable", false);
    }
    {
        const ForkSpec fs{3, 9.0f, 9.0f, 8.9375f, 9.0f, false};
        const std::string a = emit_arm(fs, true), b = emit_arm(fs, false);
        int rc = 0;
        if (file_of(dir + "a2.jsonl", a) && file_of(dir + "b2.jsonl", b)) {
            std::string out = run_census(dir + "a2.jsonl", dir + "b2.jsonl", rc);
            const bool coin_green = rc == 0 && out.find("flips 1 (first=3)") !=
                                        std::string::npos &&
                                    out.find("COIN-FLIP-CONSISTENT") != std::string::npos;
            check("f2b COIN-FLIP (activated per): exact bf16 tie fork now loads, "
                  "flips, and grades tie-explainable",
                  coin_green);
            if (!coin_green) std::printf("    [f2b census said] %s\n", out.c_str());
        } else check("f2b files writable", false);
    }
    {
        const ForkSpec fs{3, 9.0f, 8.0f, 8.0f, 9.0f, false};
        const std::string a = emit_arm(fs, true), b = emit_arm(fs, false);
        int rc = 0;
        if (file_of(dir + "a3.jsonl", a) && file_of(dir + "b3.jsonl", b)) {
            std::string out = run_census(dir + "a3.jsonl", dir + "b3.jsonl", rc);
            check("f3 round-trip: decisive bf16 fork -> 1 flip, NOT tie-explainable",
                  rc == 0 && out.find("flips 1 (first=3)") != std::string::npos &&
                      out.find("NOT tie-explainable") != std::string::npos);
        } else check("f3 files writable", false);
    }
    {
        const ForkSpec fs{3, 9.0f, 9.0f, 8.9375f, 9.0f, true};
        const std::string a = emit_arm(fs, true), b = emit_arm(fs, false);
        int rc = 0;
        if (file_of(dir + "a2t.jsonl", a) && file_of(dir + "b2t.jsonl", b)) {
            std::string out = run_census(dir + "a2t.jsonl", dir + "b2t.jsonl", rc);
            const bool convicted =
                rc != 0 || out.find("COIN-FLIP-CONSISTENT") == std::string::npos;
            check("CAN-FAIL: rival-as-copy trap CONVICTED (f2's coin-flip reading dies) — "
                  "rival-first is load-bearing, not cosmetic", convicted);
        } else check("can-fail files writable", false);
    }


    {
        using starlight::ops::logit_dump_window;
        using starlight::ops::LogitDumpRow;
        auto& W = logit_dump_window();
        float c0[kV]; for (int i = 0; i < kV; ++i) c0[i] = 1.0f + i; c0[2] = 9.0f; c0[3] = 9.0f;
        float c1[kV]; for (int i = 0; i < kV; ++i) c1[i] = 1.0f + i; c1[2] = 9.0f; c1[3] = 8.0f;
        float cr[kV]; for (int i = 0; i < kV; ++i) cr[i] = 2.0f;
        W.rows.clear();
        W.rows.push_back(logit_dump_scan(c0, kV));
        W.rows.push_back(logit_dump_scan(c1, kV));
        for (int j = 0; j < 3; ++j) W.rows.push_back(logit_dump_scan(cr, kV));
        W.staged = true;
        check("window: col0 tie picks LOWER id and rival is the DISTINCT equal-z twin",
              W.rows[0].chosen_id == 2 && W.rows[0].rival_id == 3 &&
              W.rows[0].chosen_z == W.rows[0].rival_z);
        long long t0 = 10;
        std::string path = "/tmp/act229_win.jsonl";
        std::remove(path.c_str());
        FILE* fp = std::fopen(path.c_str(), "w");
        const int wrote = starlight::ops::logit_dump_commit_to(fp, "candidate", t0, 2);
        std::fclose(fp);
        check("commit(2) of staged-5 writes EXACTLY 2 rows and clears the window",
              wrote == 2 && !logit_dump_window().staged);
        std::ifstream rf(path);
        std::string l1, l2;
        std::getline(rf, l1); std::getline(rf, l2);
        check("committed rows carry dense commit-time t and the tie row verbatim",
              l1.find("\"t\":10") != std::string::npos && l1.find("\"token\":2") != std::string::npos &&
              l1.find("{\"id\":2,\"z\":9},{\"id\":3,\"z\":9}") != std::string::npos &&
              l2.find("\"t\":11") != std::string::npos && l2.find("\"token\":2") != std::string::npos);
        check("commit without a staged window returns 0 (no phantom rows)",
              starlight::ops::logit_dump_commit_to(stdout, "x", t0, 3) == 0);
        W.rows.clear(); W.rows.push_back(logit_dump_scan(c1, kV)); W.staged = true;
        W.rows.clear(); W.rows.push_back(logit_dump_scan(c0, kV)); W.staged = true;
        fp = std::fopen(path.c_str(), "w");
        const int w2 = starlight::ops::logit_dump_commit_to(fp, "candidate", t0, 5);
        std::fclose(fp);
        check("replaced window commits only the NEW window's width (over-count clamped LOUD)",
              w2 == 1);
        {
            std::string d1 = l1, d2 = l2;
            std::string e1 = l1, e2 = l2;
            for (auto* s : {&d1, &d2}) {
                auto p = s->find("\"arm\":\"candidate\"");
                if (p != std::string::npos) s->replace(p, 17, "\"arm\":\"control\"");
            }
            for (auto* s : {&d1, &d2, &e1, &e2}) {
                auto q = s->find("\"t\":10");
                if (q != std::string::npos) s->replace(q, 6, "\"t\":0");
                q = s->find("\"t\":11");
                if (q != std::string::npos) s->replace(q, 6, "\"t\":1");
            }
            file_of(dir + "w_a.jsonl", l1 + "\n" + l2 + "\n");
            file_of(dir + "w_b.jsonl", l1 + "\n" + l2 + "\n");
            int rc = 0;
            std::string out = run_census(dir + "w_a.jsonl", dir + "w_b.jsonl", rc);
            check("window-path bytes meet the consumer's clock law (non-dense t REFUSED, "
                  "same lock as any emit path; post-935 grammar)",
                  rc != 0 && out.find("sparse/out-of-order") != std::string::npos);
            file_of(dir + "w_a.jsonl", d1 + "\n" + d2 + "\n");
            file_of(dir + "w_b.jsonl", e1 + "\n" + e2 + "\n");
            out = run_census(dir + "w_a.jsonl", dir + "w_b.jsonl", rc);
            check("window-path TIE rows are post-935 LEGAL input (census consumes, no "
                  "refusal; equality priced not rejected)",
                  rc == 0);
            std::string rev = d2;
            auto rp = rev.find("{\"id\":2,\"z\":9},{\"id\":3,\"z\":8}");
            bool shaped = rp != std::string::npos;
            if (shaped) rev.replace(rp, 29, "{\"id\":3,\"z\":8},{\"id\":2,\"z\":9}");
            std::string brev = e2;
            auto bp = brev.find("{\"id\":2,\"z\":9},{\"id\":3,\"z\":8}");
            if (bp != std::string::npos) brev.replace(bp, 29, "{\"id\":3,\"z\":8},{\"id\":2,\"z\":9}");
            file_of(dir + "w_a.jsonl", shaped ? (d1 + "\n" + rev + "\n") : (d1 + "\n" + d2 + "\n"));
            file_of(dir + "w_b.jsonl", shaped ? (e1 + "\n" + brev + "\n") : (e1 + "\n" + e2 + "\n"));
            out = run_census(dir + "w_a.jsonl", dir + "w_b.jsonl", rc);
            check("REAL ascending reversal through the same window path still dies on "
                  "'sorted descending' (lock intact, equality was never its target)",
                  shaped && rc != 0 &&
                      out.find("top must be sorted descending") != std::string::npos);
        }
    }

    {
        unsetenv("STARLIGHT_LOGIT_DUMP");
        starlight::Tensor null_tensor;
        starlight::ops::detail::argmax_logit_dump_maybe(null_tensor, null_tensor, 248077, nullptr);
        check("sampler entry, env unset: returns without touching tensors (cell alive = pass)",
              true);
        setenv("STARLIGHT_LOGIT_DUMP", "/tmp/should_never_open_after_readonce_245", 1);
        starlight::ops::detail::argmax_logit_dump_maybe(null_tensor, null_tensor, 248077, nullptr);
        unsetenv("STARLIGHT_LOGIT_DUMP");
        std::ifstream probe("/tmp/should_never_open_after_readonce_245");
        check("read-once trio: env arriving AFTER first call cannot arm the sampler entry "
              "(file never created)",
              !probe.good());
    }

    std::printf(failures == 0
                    ? "OK ACT223_LOGIT_DUMP_EMITTER (round-trip green x3, can-fail red x1, "
                      "domain bf16-exact throughout, [245] sampler-entry inert x2)\n"
                    : "FAIL ACT223_LOGIT_DUMP_EMITTER (%d)\n",
                failures);
    return failures == 0 ? 0 : 1;
}
