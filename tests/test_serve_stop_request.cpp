#include "serve/stop_request.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#ifndef STARLIGHT_SOURCE_DIR
#define STARLIGHT_SOURCE_DIR "."
#endif

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

std::string slurp(const std::string& relative) {
    std::ifstream in(std::string(STARLIGHT_SOURCE_DIR) + "/" + relative);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

}

int main() {
    using namespace starlight::serve;

    check(!process_stop_requested(), "the stop flag is false when the process starts (no request may see a difference before a signal arrives)");
    request_process_stop();
    check(process_stop_requested(), "request_process_stop() sets the flag");
    request_process_stop();
    check(process_stop_requested(), "asking twice is the same as asking once (a second SIGTERM must not clear or toggle it)");
    clear_process_stop_for_tests();
    check(!process_stop_requested(), "clear_process_stop_for_tests() puts the flag down");

    bool seen_by_thread = false;
    request_process_stop();
    std::thread reader([&] { seen_by_thread = process_stop_requested(); });
    reader.join();
    check(seen_by_thread, "a thread other than the one that set the flag sees it");
    clear_process_stop_for_tests();

    const std::string service = slurp("src/serve/generation_service.cpp");
    check(!service.empty(), "src/serve/generation_service.cpp can be read from the source tree");
    check(service.find("process_stop_requested()") != std::string::npos,
          "GenerationService::run adds process_stop_requested() to the cancellation view of every request (without it a stop waits for every answer to be written)");
    check(service.find("#include \"serve/stop_request.h\"") != std::string::npos, "generation_service.cpp includes the flag's header");
    const std::string server = slurp("apps/serve/main.cpp");
    check(!server.empty(), "apps/serve/main.cpp can be read from the source tree");
    check(server.find("request_process_stop()") != std::string::npos, "the signal handler of apps/serve/main.cpp raises the flag (a handler that only closes the socket waits for every answer)");
    const std::size_t handler = server.find("void handle_signal(int)");
    check(handler != std::string::npos && server.find("request_process_stop()", handler) != std::string::npos &&
              server.find("request_process_stop()", handler) < server.find("server->stop()", handler),
          "the handler raises the flag BEFORE it closes the socket (the requests in flight must see the stop as soon as the listener is gone)");

    if (failures == 0) { std::printf("serve stop request: all checks passed\n"); }
    return failures == 0 ? 0 : 1;
}
