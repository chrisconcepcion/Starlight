package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"time"
)

const qsaveRestartCode = 75

var qsaveMaxStarts = 6

var qsaveRestartRe = regexp.MustCompile(`(?m)^flash_next: qsave guard \((?:early|late)\): RESTART.*$`)

var qsaveKfdWait = 15 * time.Second

func fileSize(path string) int64 {
	if fi, err := os.Stat(path); err == nil {
		return fi.Size()
	}
	return 0
}

func qsaveRestartLine(logPath string, from int64) string {
	f, err := os.Open(logPath)
	if err != nil {
		return ""
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return ""
	}
	start := from
	if fi.Size()-start > 1<<20 {
		start = fi.Size() - 1<<20
	}
	if start > 0 {
		_, _ = f.Seek(start, io.SeekStart)
	}
	b, _ := io.ReadAll(f)
	if m := qsaveRestartRe.Find(b); m != nil {
		s := string(m)
		if len(s) > 600 {
			s = s[:600]
		}
		return s
	}
	return ""
}

func waitKFDGone(pid int, limit time.Duration) {
	p := filepath.Join(kfdRoot, "sys/class/kfd/kfd/proc", strconv.Itoa(pid))
	deadline := time.Now().Add(limit)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(p); err != nil {
			return
		}
		time.Sleep(200 * time.Millisecond)
	}
}

func (e *Engine) qsaveRestart(cmd *exec.Cmd, werr error, logPath string, from int64, attempt int, c EngineCfg, spawn func(int, *os.File) (*exec.Cmd, error)) (*exec.Cmd, *os.File, int64) {
	var ee *exec.ExitError
	if !errors.As(werr, &ee) || ee.ExitCode() != qsaveRestartCode || attempt >= qsaveMaxStarts {
		return nil, nil, 0
	}
	line := qsaveRestartLine(logPath, from)
	if line == "" || chipFaultInLog(logPath, kfdRoot) != nil {
		return nil, nil, 0
	}
	waitKFDGone(cmd.Process.Pid, qsaveKfdWait)
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.state == "stopped" || e.cmd != cmd {
		return nil, nil, 0
	}
	lf, err := os.OpenFile(logPath, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return nil, nil, 0
	}
	fmt.Fprintf(lf, "[launcher] the engine's start-up check ended start %d on purpose (exit %d): %s\n[launcher] starting the engine again: start %d of at most %d (the memory it needs is placed anew at every start; this is normal, about 1 start in 20)\n",
		attempt, qsaveRestartCode, line, attempt+1, qsaveMaxStarts)
	nfrom := fileSize(logPath)
	nc, err := spawn(attempt+1, lf)
	if err != nil {
		fmt.Fprintf(lf, "[launcher] could not start the engine again: %v\n", err)
		lf.Close()
		return nil, nil, 0
	}
	e.cmd, e.pid, e.err, e.starts = nc, nc.Process.Pid, "", attempt+1
	go e.waitReady(nc, c)
	e.lg.write(Event{Time: time.Now(), ID: "engine", Kind: "restart", Detail: fmt.Sprintf("the engine's start-up check ended start %d on purpose (exit %d); started it again (start %d of at most %d): %s", attempt, qsaveRestartCode, attempt+1, qsaveMaxStarts, line)})
	return nc, lf, nfrom
}
