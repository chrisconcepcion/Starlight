#pragma once

#include <httplib.h>

#ifndef _WIN32
#include <sys/socket.h>
#endif

namespace starlight::serve {

inline void exclusive_socket_options(socket_t sock) {
#ifdef _WIN32
    httplib::default_socket_options(sock);
#else
    int opt = 1;
    ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&opt), sizeof(opt));
#endif
}

}
