#!/usr/bin/env python3
import os
import re
import struct
import sys

N_EMBD = 8


def main():
    out = sys.stdout.buffer
    inp = sys.stdin.buffer
    pre_mode = "--pre" in sys.argv[1:]
    out.write(b"READY %d 1 16%s\n" % (N_EMBD, b" PRE" if pre_mode else b""))
    out.flush()
    log = os.environ.get("FAKE_VISION_LOG")
    while True:
        line = inp.readline()
        if not line or line.startswith(b"QUIT"):
            return 0
        m = re.match(rb"(ENC|PRE) (\d+)\n", line)
        if not m or (m.group(1) == b"PRE" and not pre_mode):
            out.write(b"ERR bad request line\n")
            out.flush()
            return 1
        is_pre = m.group(1) == b"PRE"
        payload = inp.read(int(m.group(2)))
        if payload.startswith(b"DIE"):
            os._exit(3)
        if payload.startswith(b"BAD"):
            out.write(b"ERR the picture could not be decoded (fake)\n")
            out.flush()
            continue
        g = re.match(rb"GRID (\d+)x(\d+)", payload)
        if not g:
            out.write(b"ERR not a fake picture\n")
            out.flush()
            continue
        nx, ny = int(g.group(1)), int(g.group(2))
        n = nx * ny
        if is_pre:
            H, W = 32 * ny, 32 * nx
            if log:
                with open(log + ".pre", "a") as f:
                    f.write(payload.decode(errors="replace") + "\n")
            floats = struct.pack("<%df" % (3 * H * W), *[((k * 7) % 251) / 251.0 for k in range(3 * H * W)])
            if payload.startswith(b"GRID 2x2 LIES"):
                out.write(b"PREOK %d %d %d %d 1.5\n" % (nx, ny, H, W + 32))
                out.flush()
                continue
            out.write(b"PREOK %d %d %d %d 1.5\n" % (nx, ny, H, W))
            if payload.startswith(b"GRID 9x9 CUT"):
                out.write(floats[: len(floats) // 2])
                out.flush()
                os._exit(4)
            out.write(floats)
            out.flush()
            continue
        rows = b"".join(struct.pack("<8f", *[i + e / 100.0 for e in range(N_EMBD)]) for i in range(n))
        if log:
            with open(log, "a") as f:
                f.write(payload.decode(errors="replace") + "\n")
        if payload.startswith(b"GRID 9x9 CUT"):
            out.write(b"OK %d %d %d %d %d 1\n" % (n, nx, ny, N_EMBD, max(nx, ny)))
            out.write(rows[: len(rows) // 2])
            out.flush()
            os._exit(4)
        out.write(b"OK %d %d %d %d %d 1\n" % (n, nx, ny, N_EMBD, max(nx, ny)))
        out.write(rows)
        out.flush()


if __name__ == "__main__":
    sys.exit(main())
