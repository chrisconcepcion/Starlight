#include <cstdio>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "tool_calls.h"

namespace tools = starlight::flash_next::tools;
using ojson = tools::ojson;

static int g_fail = 0, g_n = 0;
#define CHECK(cond, ...)                                                                           \
    do {                                                                                           \
        ++g_n;                                                                                     \
        if (!(cond)) {                                                                             \
            ++g_fail;                                                                              \
            std::printf("FAIL  line %d: %s\n", __LINE__, #cond);                                   \
            std::printf("      " __VA_ARGS__);                                                     \
            std::printf("\n");                                                                     \
        }                                                                                          \
    } while (0)

int main() {
    CHECK(tools::py_dumps(ojson::parse(R"({"b":1,"a":[1,2,{"c":null}],"s":"x\ny\"z\\ \u0001 é☃"})")) == "{\"b\": 1, \"a\": [1, 2, {\"c\": null}], \"s\": \"x\\ny\\\"z\\\\ \\u0001 é☃\"}",
          "%s", tools::py_dumps(ojson::parse(R"({"b":1,"a":[1,2,{"c":null}],"s":"x\ny\"z\\ \u0001 é☃"})")).c_str());
    CHECK(tools::py_dumps(ojson::parse("{}")) == "{}");
    CHECK(tools::py_dumps(ojson::parse("[]")) == "[]");
    CHECK(tools::py_dumps(ojson::parse(R"({"a":{},"b":[]})")) == R"({"a": {}, "b": []})");
    CHECK(tools::py_dumps(ojson::parse("[1.5, 0.5, 1e-05, true, false]")) == "[1.5, 0.5, 1e-05, true, false]", "%s", tools::py_dumps(ojson::parse("[1.5, 0.5, 1e-05, true, false]")).c_str());

    {
        auto a = tools::tool_args(ojson("{\"path\": \"a.txt\", \"offset\": 3, \"opts\": {\"x\": [1, 2]}, \"flag\": true, \"none\": null, \"txt\": \"naïve\"}"), "f");
        CHECK(a.size() == 6 && a[0] == std::make_pair(std::string("path"), std::string("a.txt")) && a[1].second == "3" && a[2].second == "{\"x\": [1, 2]}" && a[3].second == "true" && a[4].second == "null" && a[5].second == "naïve");
        CHECK(tools::tool_args(ojson(""), "f").empty());
        CHECK(tools::tool_args(ojson("  \n"), "f").empty());
        CHECK(tools::tool_args(ojson(nullptr), "f").empty());
        CHECK(tools::tool_args(ojson::parse(R"({"k":"v"})"), "f").size() == 1);
        bool threw = false;
        try { tools::tool_args(ojson("{not json"), "f"); } catch (const std::invalid_argument& e) { threw = std::string(e.what()).find("function 'f'") != std::string::npos; }
        CHECK(threw);
        threw = false;
        try { tools::tool_args(ojson("[1,2]"), "f"); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }

    {
        std::set<std::string> seen;
        std::vector<std::string> a, b;
        std::thread t1([&] { for (int i = 0; i < 2000; ++i) a.push_back(tools::new_call_id()); });
        std::thread t2([&] { for (int i = 0; i < 2000; ++i) b.push_back(tools::new_call_id()); });
        t1.join();
        t2.join();
        bool shape = true;
        for (const auto* v : {&a, &b})
            for (const auto& id : *v) {
                shape = shape && id.size() == 5 + 24 && id.rfind("call_", 0) == 0;
                for (std::size_t i = 5; i < id.size(); ++i) shape = shape && std::string("0123456789abcdef").find(id[i]) != std::string::npos;
                seen.insert(id);
            }
        CHECK(shape);
        CHECK(seen.size() == 4000, "distinct ids: %zu", seen.size());
    }

    std::printf("%s (%d checks, %d failed)\n", g_fail ? "FAILED" : "OK", g_n, g_fail);
    return g_fail ? 1 : 0;
}
