package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

var noSwapScopeArgs = []string{"--user", "--scope", "--quiet", "-p", "MemorySwapMax=0", "--"}

const noSwapProbeScript = `cat /sys/fs/cgroup"$(sed -n 's/^0:://p' /proc/self/cgroup)"/memory.swap.max`

func (c EngineCfg) noSwapOn() bool { return c.NoSwap == nil || *c.NoSwap }

func noSwapProbe() (path, why string) {
	p, err := exec.LookPath("systemd-run")
	if err != nil {
		return "", "systemd-run is not installed"
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	args := append(append([]string{}, noSwapScopeArgs...), "sh", "-c", noSwapProbeScript)
	out, err := exec.CommandContext(ctx, p, args...).CombinedOutput()
	got := strings.TrimSpace(string(out))
	if i := strings.IndexByte(got, '\n'); i >= 0 {
		got = got[:i]
	}
	if err != nil {
		if got == "" {
			got = err.Error()
		}
		return "", "systemd-run could not start a user scope: " + got
	}
	if got != "0" {
		return "", "the user manager does not hand out the memory controller (a scope reads memory.swap.max " + strconv.Quote(got) + ")"
	}
	return p, ""
}

func scopedCommand(c EngineCfg, args []string) (bin string, argv []string, note string) {
	if !c.noSwapOn() {
		return c.Bin, args, "the engine is started as it is (the switch \"Keep the engine's memory out of swap\" is off): the kernel can swap its memory out when the PC is short of RAM"
	}
	sr, why := noSwapProbe()
	if sr == "" {
		return c.Bin, args, "the engine is started WITHOUT the no-swap scope (" + why + "): the kernel can swap its memory out when the PC is short of RAM"
	}
	argv = append(append(scopeArgsFor(c), c.Bin), args...)
	if ceil := declaredCeiling(c); ceil != "" {
		return sr, argv, fmt.Sprintf("the engine is started in a systemd scope with MemorySwapMax=0 and MemoryMax=%sG: none of its memory can go to swap, and it cannot pass the declared allowance of %s GiB (apps/launcher/ram_rows.json)", ceil, ceil)
	}
	return sr, argv, "the engine is started in a systemd scope with MemorySwapMax=0: none of its memory can go to swap"
}

func scopeArgsFor(c EngineCfg) []string {
	args := append([]string{}, noSwapScopeArgs[:len(noSwapScopeArgs)-1]...)
	if ceil := declaredCeiling(c); ceil != "" {
		args = append(args, "-p", "MemoryMax="+ceil+"G")
	}
	return append(args, "--")
}

type memFacts struct {
	TotalGiB, AvailGiB, SwapTotalGiB, SwapUsedGiB float64
	SwapInMiBs, SwapOutMiBs                       float64
	PSI                                           float64
	EngineRunning, Scoped                         bool
	EngineRSSGiB, EngineSwapGiB, EngineLockedGiB  float64
	EngineStoppedMs                               int64
	RAMGiB                                        float64
	OthersGiB                                     float64
}

func memWords(f memFacts) (summary, warning string) {
	summary = fmt.Sprintf("this PC has %.1f GiB RAM (%.1f GiB available) and %.1f of %.1f GiB swap in use", f.TotalGiB, f.AvailGiB, f.SwapUsedGiB, f.SwapTotalGiB)
	if f.EngineRunning {
		summary += fmt.Sprintf("; the engine holds %.1f GiB (%.1f GiB locked, %.1f GiB in swap)", f.EngineRSSGiB, f.EngineLockedGiB, f.EngineSwapGiB)
		if f.Scoped {
			summary += "; its memory cannot go to swap"
		} else {
			summary += "; its memory can go to swap"
		}
		if f.EngineStoppedMs >= 0 {
			summary += fmt.Sprintf("; the driver has kept its card jobs stopped %s ms in all", commas(f.EngineStoppedMs))
		}
	}
	var w []string
	swapping := f.SwapInMiBs >= 64 || f.PSI >= 25
	if swapping {
		rate := ""
		if f.SwapInMiBs >= 0 {
			rate = fmt.Sprintf(" (%.0f MiB/s are being read back from swap)", f.SwapInMiBs)
		}
		switch {
		case f.EngineRunning && f.Scoped:
			w = append(w, "This PC is swapping right now"+rate+". The engine's own memory cannot go to swap, so the engine is not slowed by it; other programs are. Close some programs, or lower the RAM given to the engine.")
		case f.EngineRunning:
			w = append(w, "This PC is swapping right now"+rate+". The engine's memory can be swapped out too, and while it is read back the card stops (turns of minutes). Switch on \"Keep the engine's memory out of swap\", close some programs, or lower the RAM given to the engine.")
		default:
			w = append(w, "This PC is swapping right now"+rate+". Close some programs before you start the engine, or lower the RAM given to it.")
		}
	}
	if f.RAMGiB > 0 && f.TotalGiB > 0 && f.TotalGiB-f.RAMGiB < 8 {
		w = append(w, fmt.Sprintf("The engine is given %.0f of this PC's %.1f GiB, so only %.1f GiB are left for everything else, and the PC will swap whenever it needs more. About %.0f GiB leaves room.", f.RAMGiB, f.TotalGiB, f.TotalGiB-f.RAMGiB, f.TotalGiB-12))
	}
	if f.EngineRunning && !f.Scoped && f.EngineSwapGiB >= 1 {
		w = append(w, fmt.Sprintf("%.1f GiB of the engine's memory is in swap: the next request waits for it to come back.", f.EngineSwapGiB))
	}
	return summary, strings.Join(w, " ")
}

func commas(v int64) string {
	s := strconv.FormatInt(v, 10)
	neg := strings.HasPrefix(s, "-")
	if neg {
		s = s[1:]
	}
	var b strings.Builder
	for i, r := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(r)
	}
	if neg {
		return "-" + b.String()
	}
	return b.String()
}

type memProbe struct {
	mu      sync.Mutex
	at      time.Time
	in, out int64
}

func kbField(text, key string) float64 {
	for _, ln := range strings.Split(text, "\n") {
		if strings.HasPrefix(ln, key) {
			f := strings.Fields(ln[len(key):])
			if len(f) > 0 {
				if v, err := strconv.ParseFloat(f[0], 64); err == nil {
					return v / 1048576
				}
			}
		}
	}
	return -1
}

func counterField(text, key string) int64 {
	for _, ln := range strings.Split(text, "\n") {
		f := strings.Fields(ln)
		if len(f) == 2 && f[0] == key {
			if v, err := strconv.ParseInt(f[1], 10, 64); err == nil {
				return v
			}
		}
	}
	return -1
}

func psiSomeAvg10(text string) float64 {
	i := strings.Index(text, "some avg10=")
	if i < 0 {
		return -1
	}
	rest := text[i+len("some avg10="):]
	if j := strings.IndexByte(rest, ' '); j >= 0 {
		rest = rest[:j]
	}
	v, err := strconv.ParseFloat(rest, 64)
	if err != nil {
		return -1
	}
	return v
}

func readText(p string) string {
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	return string(b)
}

func keptStoppedMs(pid int) int64 {
	ms, any := int64(0), false
	ps, _ := filepath.Glob("/sys/class/kfd/kfd/proc/" + strconv.Itoa(pid) + "/stats_*/evicted_ms")
	for _, p := range ps {
		if v, err := strconv.ParseInt(strings.TrimSpace(readText(p)), 10, 64); err == nil {
			ms += v
			any = true
		}
	}
	if !any {
		return -1
	}
	return ms
}

func cgroupNoSwap(pid int) bool {
	cg := readText("/proc/" + strconv.Itoa(pid) + "/cgroup")
	for _, ln := range strings.Split(cg, "\n") {
		if strings.HasPrefix(ln, "0::") {
			return strings.TrimSpace(readText("/sys/fs/cgroup"+strings.TrimSpace(ln[3:])+"/memory.swap.max")) == "0"
		}
	}
	return false
}

func (m *memProbe) facts(pid int, c EngineCfg) memFacts {
	f := memFacts{SwapInMiBs: -1, SwapOutMiBs: -1, EngineStoppedMs: -1}
	mi := readText("/proc/meminfo")
	f.TotalGiB, f.AvailGiB = kbField(mi, "MemTotal:"), kbField(mi, "MemAvailable:")
	f.SwapTotalGiB = kbField(mi, "SwapTotal:")
	if free := kbField(mi, "SwapFree:"); f.SwapTotalGiB >= 0 && free >= 0 {
		f.SwapUsedGiB = f.SwapTotalGiB - free
	}
	f.PSI = psiSomeAvg10(readText("/proc/pressure/memory"))
	vm := readText("/proc/vmstat")
	in, out, now := counterField(vm, "pswpin"), counterField(vm, "pswpout"), time.Now()
	m.mu.Lock()
	if !m.at.IsZero() && in >= 0 && now.Sub(m.at) >= 500*time.Millisecond {
		secs := now.Sub(m.at).Seconds()
		f.SwapInMiBs = float64(in-m.in) * 4 / 1024 / secs
		f.SwapOutMiBs = float64(out-m.out) * 4 / 1024 / secs
	}
	if m.at.IsZero() || now.Sub(m.at) >= time.Second {
		m.at, m.in, m.out = now, in, out
	}
	m.mu.Unlock()
	f.OthersGiB = -1
	if anon := kbField(mi, "AnonPages:"); anon >= 0 {
		f.OthersGiB = anon
		if sh := kbField(mi, "Shmem:"); sh > 0 {
			f.OthersGiB += sh
		}
	}
	if ram := ramNumberFor(c); ram != "auto" {
		if v, err := strconv.ParseFloat(ram, 64); err == nil && v > 0 && ramBoxUsed(c) {
			f.RAMGiB = v
		}
	}
	if pid > 0 {
		if st := readText("/proc/" + strconv.Itoa(pid) + "/status"); st != "" {
			f.EngineRunning = true
			f.EngineRSSGiB, f.EngineSwapGiB, f.EngineLockedGiB = max(kbField(st, "VmRSS:"), 0), max(kbField(st, "VmSwap:"), 0), max(kbField(st, "VmLck:"), 0)
			if a := kbField(st, "RssAnon:"); a > 0 && f.OthersGiB >= 0 {
				f.OthersGiB = max(f.OthersGiB-a, 0)
			}
			f.EngineStoppedMs = keptStoppedMs(pid)
			f.Scoped = cgroupNoSwap(pid)
		}
	}
	return f
}
