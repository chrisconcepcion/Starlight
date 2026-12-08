package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type eventLog struct {
	mu  sync.Mutex
	dir string
}

func newEventLog(dir string) *eventLog {
	if dir == "" {
		home, _ := os.UserHomeDir()
		dir = filepath.Join(home, ".local", "state", "starlight-launcher")
	}
	_ = os.MkdirAll(dir, 0o755)
	return &eventLog{dir: dir}
}

func (l *eventLog) write(e Event) {
	l.mu.Lock()
	defer l.mu.Unlock()
	f, err := os.OpenFile(filepath.Join(l.dir, "events.jsonl"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	b, _ := json.Marshal(e)
	_, _ = f.Write(append(b, '\n'))
}

type Engine struct {
	mu         sync.Mutex
	st         *store
	lg         *eventLog
	cmd        *exec.Cmd
	pid        int
	state      string
	err        string
	started    time.Time
	logPath    string
	idx        *md5Index
	args       []string
	done       chan struct{}
	keysOn     bool
	keysDigest string
	adminKey   string
	freeAfter  string
	fault      *chipFault
	starts     int
	mem        memProbe
	ramGiBSent string
}

func newEngine(st *store, lg *eventLog) *Engine {
	return &Engine{st: st, lg: lg, state: "stopped"}
}

func redactArgs(args []string) []string {
	out := append([]string{}, args...)
	for i := 0; i+1 < len(out); i++ {
		if out[i] == "--api-key" || out[i] == "--admin-key" {
			out[i+1] = "***"
		}
	}
	return out
}

func portBusy(port int) bool {
	l, err := net.Listen("tcp", "127.0.0.1:"+strconv.Itoa(port))
	if err == nil {
		_ = l.Close()
		return false
	}
	return listening(port)
}

func listening(port int) bool {
	want := fmt.Sprintf(":%04X", port)
	readable := false
	for _, f := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		b, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		readable = true
		for _, ln := range strings.Split(string(b), "\n") {
			fs := strings.Fields(ln)
			if len(fs) > 3 && fs[3] == "0A" && strings.HasSuffix(fs[1], want) {
				return true
			}
		}
	}
	return !readable
}

func (e *Engine) Start() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.state == "starting" || e.state == "ready" {
		return fmt.Errorf("the engine this launcher started is already %s (pid %d)", e.state, e.pid)
	}
	c := e.st.get().Engine
	if c.Bin == "" {
		return errors.New("no engine program chosen: pick one in the \"Engine program\" list on the page (a file called starlight-serve..., next to the launcher or in ~/artifacts_bin)")
	}
	if fi, err := os.Stat(c.Bin); err != nil || fi.IsDir() || fi.Mode()&0o111 == 0 {
		return fmt.Errorf("engine binary %q is missing or not executable", c.Bin)
	}
	if c.Model == "" {
		return errors.New("no model chosen: pick one in the \"Model\" list on the page")
	}
	if fi, err := os.Stat(c.Model); err != nil || fi.IsDir() {
		return fmt.Errorf("model file %q is missing", c.Model)
	}
	if p := strings.TrimSpace(c.ExpertsGguf); p != "" {
		if fi, err := os.Stat(p); err != nil || fi.IsDir() {
			return fmt.Errorf("experts file %q is missing", p)
		}
	}
	v, err := checkFile(e.idx, c.Model, false)
	if err != nil {
		return err
	}
	if binTarget := targetOfBin(c.Bin); binTarget != "" {
		want := makerOfTarget(binTarget)
		for _, g := range detectGPUsForCheck() {
			if want != "" && g.Vendor != want {
				continue
			}
			if g.Target != "" && g.Target != binTarget {
				engs := scanEngines(engineDirs(e.st.get()), engineVendor)
				if swapped := c.fitArch(v.M, engs, []GPU{g}); swapped != "" {
					cfg := e.st.get()
					cfg.Engine.Bin = c.Bin
					_ = e.st.set(cfg)
					break
				}
				return fmt.Errorf("this engine program was built for %s cards, but the active card is %s: choose the %s engine program on the page", binTarget, g.Target, g.Target)
			}
		}
	}
	if c.Spec == "dflash2" && c.Sidecar == "" {
		c.Sidecar = resolveDrafter(e.st.get().ModelDirs, v.M, engineVendor(c.Bin))
	}
	if c.LoopPasses > 1 && strings.TrimSpace(c.LoopAdapter) == "" {
		c.LoopAdapter = resolveLoopAdapter(e.st.get().ModelDirs, c.Model)
	}
	if err := checkRun(c, v.M, c.Bin); err != nil {
		return err
	}
	if c.Model, err = startPath(c.Model, e.lg.dir); err != nil {
		return err
	}
	if portBusy(c.Port) {
		return fmt.Errorf("port %d is already in use (by something this launcher did not start); pick another engine port", c.Port)
	}
	if vendorOfEngine(c.Bin) == "amd" {
		if msg := kfdLockedMessage(); msg != "" {
			return errors.New(msg)
		}
	}
	caps := readCaps(c.Bin)
	if c, err = e.withPeople(c, v.M.Family, caps); err != nil {
		return err
	}
	var env []string
	e.args, env = buildCommand(c, v.M.Family, engineVendor(c.Bin), caps)
	e.ramGiBSent = ""
	if got, ok := argAfter(e.args, "--ram-gib"); ok {
		e.ramGiBSent = got
	}
	env = appendEnvOnce(env, v.M.envFor(c.KVDtype)...)
	env = append(env, libPathEnv(c.Bin, os.Environ())...)
	stamp := time.Now().Format("20060102-150405")
	e.logPath = filepath.Join(e.lg.dir, "engine-"+stamp+".log")
	e.freeAfter = ""
	lf, err := os.Create(e.logPath)
	if err != nil {
		return err
	}
	bin, argv, scopeNote := scopedCommand(c, e.args)
	fmt.Fprintf(lf, "launcher: %s\n", scopeNote)
	qsaveOn := vendorOfEngine(c.Bin) == "amd"
	spawn := func(attempt int, out *os.File) (*exec.Cmd, error) {
		penv := env
		if qsaveOn {
			penv = append(append([]string{}, env...), "STARLIGHT_FN_QSAVE_ATTEMPT="+strconv.Itoa(attempt))
		}
		cmd := exec.Command(bin, argv...)
		if len(penv) > 0 {
			cmd.Env = append(os.Environ(), penv...)
		}
		cmd.Stdout, cmd.Stderr = out, out
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		return cmd, cmd.Start()
	}
	cmd, err := spawn(1, lf)
	if err != nil {
		lf.Close()
		return err
	}
	e.cmd, e.pid, e.state, e.err, e.started, e.fault, e.starts = cmd, cmd.Process.Pid, "starting", "", time.Now(), nil, 1
	done := make(chan struct{})
	e.done = done
	logPath := e.logPath
	first := cmd
	from0 := fileSize(logPath)
	go func() {
		cmd, attempt, from := first, 1, from0
		var werr error
		for {
			werr = cmd.Wait()
			lf.Close()
			nc, nlf, nfrom := e.qsaveRestart(cmd, werr, logPath, from, attempt, c, spawn)
			if nc == nil {
				break
			}
			cmd, lf, from, attempt = nc, nlf, nfrom, attempt+1
		}
		e.mu.Lock()
		if e.cmd == cmd {
			if e.state != "stopped" {
				e.state = "failed"
				e.err = "the engine exited"
				if werr != nil {
					e.err += ": " + werr.Error()
				}
				if why := explainExit(logPath); why != "" {
					e.err = why
				}
				e.fault = chipFaultInLog(logPath, kfdRoot)
			}
			e.cmd = nil
		}
		e.mu.Unlock()
		close(done)
	}()
	go e.waitReady(first, c)
	return nil
}

var (
	unknownArgRe    = regexp.MustCompile(`unknown argument: (--[A-Za-z0-9-]+)`)
	unknownFormatRe = regexp.MustCompile(`unknown tensor format: ([A-Za-z0-9_]+)`)
)

func explainExit(logPath string) string {
	f, err := os.Open(logPath)
	if err != nil {
		return ""
	}
	defer f.Close()
	buf := make([]byte, 16<<10)
	n, _ := io.ReadFull(f, buf)
	if m := unknownArgRe.FindSubmatch(buf[:n]); m != nil {
		return fmt.Sprintf("this engine program does not know the setting %s (it is an older or experimental build). Choose the latest engine program in the list above, or switch that setting off.", m[1])
	}
	if m := unknownFormatRe.FindSubmatch(buf[:n]); m != nil {
		return fmt.Sprintf("this engine program cannot read %s tensors (it was built without them), so it cannot open this model. Choose the latest engine program in the list above.", m[1])
	}
	if cf := chipFaultInLog(logPath, kfdRoot); cf != nil {
		return cf.Plain()
	}
	return ""
}

func (e *Engine) waitReady(cmd *exec.Cmd, c EngineCfg) {
	url := fmt.Sprintf("http://127.0.0.1:%d/v1/models", c.Port)
	deadline := time.Now().Add(20 * time.Minute)
	for time.Now().Before(deadline) {
		time.Sleep(time.Second)
		e.mu.Lock()
		alive := e.cmd == cmd
		e.mu.Unlock()
		if !alive {
			return
		}
		req, _ := http.NewRequest(http.MethodGet, url, nil)
		if c.APIKey != "" {
			req.Header.Set("Authorization", "Bearer "+c.APIKey)
		}
		resp, err := (&http.Client{Timeout: 3 * time.Second}).Do(req)
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				e.mu.Lock()
				if e.cmd == cmd {
					e.state = "ready"
				}
				e.mu.Unlock()
				return
			}
		}
	}
	e.mu.Lock()
	if e.cmd == cmd && e.state == "starting" {
		e.state, e.err = "failed", "the engine did not answer within 20 minutes"
	}
	e.mu.Unlock()
}

func (e *Engine) Stop() {
	e.mu.Lock()
	cmd, done, pid := e.cmd, e.done, e.pid
	if cmd != nil {
		e.state = "stopped"
		e.ramGiBSent = ""
	}
	e.mu.Unlock()
	if cmd == nil || pid <= 0 {
		return
	}
	_ = syscall.Kill(pid, syscall.SIGTERM)
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		_ = syscall.Kill(pid, syscall.SIGKILL)
		<-done
	}
}

var measuredRe = regexp.MustCompile(`free-after-startup=([0-9.]+ [KMG]iB)`)

func (e *Engine) RamGiBSent() string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.ramGiBSent
}

func (e *Engine) Busy() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.state == "starting" || e.state == "ready"
}

func (e *Engine) Status() obj {
	e.mu.Lock()
	defer e.mu.Unlock()
	o := obj{"state": e.state, "pid": e.pid, "error": e.err, "log": e.logPath, "args": redactArgs(e.args)}
	if !e.started.IsZero() {
		o["uptime_s"] = int(time.Since(e.started).Seconds())
	}
	if e.starts > 1 {
		o["restarts"] = e.starts - 1
	}
	if e.fault != nil {
		o["chip_fault"] = obj{"card": e.fault.Card, "node": e.fault.Node, "address": e.fault.Addr, "reason": e.fault.Reason, "message": e.fault.Plain()}
	}
	{
		live := 0
		if e.cmd != nil {
			live = e.pid
		}
		f := e.mem.facts(live, e.st.get().Engine)
		sum, warn := memWords(f)
		o["memory"] = obj{"summary": sum, "warning": warn, "swapping": f.SwapInMiBs >= 64 || f.PSI >= 25, "scoped": f.Scoped, "engine_swap_gib": f.EngineSwapGiB, "engine_locked_gib": f.EngineLockedGiB,
			"engine_stopped_ms": f.EngineStoppedMs, "swap_in_mib_s": f.SwapInMiBs, "avail_gib": f.AvailGiB, "swap_used_gib": f.SwapUsedGiB}
	}
	if e.logPath != "" {
		o["log_tail"] = tailLines(e.logPath, 40)
		if e.freeAfter == "" {
			e.freeAfter = findInHead(e.logPath, measuredRe, 2<<20)
		}
		if e.freeAfter != "" {
			o["free_vram_after_startup"] = e.freeAfter
		}
	}
	return o
}

func findInHead(path string, re *regexp.Regexp, limit int64) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(io.LimitReader(f, limit))
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		if m := re.FindStringSubmatch(sc.Text()); m != nil {
			return m[1]
		}
	}
	return ""
}

func tailLines(path string, n int) []string {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	if fi, err := f.Stat(); err == nil && fi.Size() > 64<<10 {
		_, _ = f.Seek(fi.Size()-64<<10, 0)
	}
	var lines []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		lines = append(lines, strings.TrimRight(sc.Text(), "\r"))
		if len(lines) > n {
			lines = lines[1:]
		}
	}
	return lines
}
