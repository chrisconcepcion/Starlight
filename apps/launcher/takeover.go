package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

var (
	buildOnce sync.Once
	buildSum  string
)

func buildID() string {
	buildOnce.Do(func() {
		buildSum = "unknown"
		f, err := os.Open("/proc/self/exe")
		if err != nil {
			return
		}
		defer f.Close()
		h := sha256.New()
		if _, err := io.Copy(h, f); err != nil {
			return
		}
		buildSum = hex.EncodeToString(h.Sum(nil))[:16]
	})
	return buildSum
}

type pingReply struct {
	Launcher string `json:"launcher"`
	PID      int    `json:"pid"`
	Build    string `json:"build"`
}

func getPing(addr string) (pingReply, bool) {
	var p pingReply
	resp, err := (&http.Client{Timeout: 3 * time.Second}).Get(pageURL(addr) + "api/ping")
	if err != nil {
		return p, false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(resp.Body, 1<<16)).Decode(&p) != nil {
		return p, false
	}
	return p, p.Launcher == "starlight-launcher"
}

func launcherWorking(addr string) (working, known bool) {
	resp, err := (&http.Client{Timeout: 5 * time.Second}).Get(pageURL(addr) + "api/state")
	if err != nil {
		return true, false
	}
	defer resp.Body.Close()
	var s struct {
		Engine struct {
			State string `json:"state"`
		} `json:"engine"`
		BenchRunning bool `json:"bench_running"`
	}
	if resp.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(resp.Body, 64<<20)).Decode(&s) != nil {
		return true, false
	}
	st := strings.ToLower(s.Engine.State)
	return st == "starting" || st == "ready" || st == "stopping" || s.BenchRunning, true
}

func askToQuit(addr string) error {
	req, err := http.NewRequest(http.MethodPost, pageURL(addr)+"api/quit", strings.NewReader("{}"))
	if err != nil {
		return err
	}
	req.Header.Set("X-Launcher", "1")
	req.Header.Set("Content-Type", "application/json")
	resp, err := (&http.Client{Timeout: 5 * time.Second}).Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<16))
	if resp.StatusCode != http.StatusOK {
		return &net.OpError{Op: "quit", Err: io.ErrUnexpectedEOF}
	}
	return nil
}

func takeOver(addr string, wait time.Duration) (ln net.Listener, outcome string) {
	mine := buildID()
	if mine == "unknown" {
		return nil, "same"
	}
	if p, ok := getPing(addr); ok && p.Build == mine {
		return nil, "same"
	}
	if working, known := launcherWorking(addr); working || !known {
		return nil, "busy"
	}
	if err := askToQuit(addr); err != nil {
		return nil, "busy"
	}
	deadline := time.Now().Add(wait)
	for {
		if l, err := net.Listen("tcp", addr); err == nil {
			return l, "replaced"
		}
		if time.Now().After(deadline) {
			return nil, "stuck"
		}
		time.Sleep(120 * time.Millisecond)
	}
}
