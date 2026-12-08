#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "chat_template.h"
#include "serve_image.h"
#include "serve_job.h"

namespace starlight::flash_next::serve {

struct HttpConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string model_id = "qwen3.8-flash-next";
    int max_ctx = 131072;
    int default_max_tokens = 4096;
    std::string api_keys_file;
    std::string admin_key;
    std::string api_key;
    ImageEncoder encode_image;
    int max_images = 8;
    std::function<std::string(const std::vector<chat::Msg>&, const std::vector<std::string>&, bool, const std::string&, bool)> render = [](const std::vector<chat::Msg>& m, const std::vector<std::string>& tools, bool thinking, const std::string& effort, bool preserve) {
        return chat::render(m, tools, thinking, effort, preserve);
    };
};

class HttpServer {
public:
    HttpServer(HttpConfig cfg, JobQueue& queue);
    ~HttpServer();
    bool start();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
