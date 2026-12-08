#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: %s <fixtures-dir> [qgemm-cell-binary]\n", argv[0]);
        return 1;
    }
    char self[512];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) { std::printf("FAIL q4-areg self-exe\n"); return 1; }
    self[n] = '\0';
    std::string cell = argc > 2 ? argv[2] : std::string(self).substr(0, std::string(self).rfind('/')) + "/starlight-hip-cell-qgemm-wmma";
    if (access(cell.c_str(), X_OK) != 0) {
        std::printf("SKIP q4-areg (qgemm cell binary not found: %s)\n", cell.c_str());
        return 77;
    }

    const pid_t pid = fork();
    if (pid == 0) {
        setenv("STARLIGHT_HIP_QGEMM_AREG", "1", 1);
        execl(cell.c_str(), cell.c_str(), argv[1], nullptr);
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::printf("FAIL q4-areg (qgemm cell rc=%d under STARLIGHT_HIP_QGEMM_AREG=1)\n",
                    WIFEXITED(st) ? WEXITSTATUS(st) : -1);
        return 1;
    }
    std::printf("PASS q4-areg\n");
    return 0;
}
