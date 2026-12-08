package main

import (
	"context"
	"debug/elf"
	"encoding/json"
	"fmt"
	"os/exec"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type GPU struct {
	Index   int    `json:"index"`
	Vendor  string `json:"vendor"`
	Name    string `json:"name"`
	TotalMB int    `json:"total_mb"`
	UsedMB  int    `json:"used_mb"`
	Target  string `json:"target,omitempty"`
}

type cmdRunner func(name string, args ...string) ([]byte, error)

func runCmd(name string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	return exec.CommandContext(ctx, name, args...).Output()
}

func parseNvidiaSMI(out []byte) []GPU {
	var gs []GPU
	for _, line := range strings.Split(string(out), "\n") {
		f := strings.Split(strings.TrimSpace(line), ",")
		if len(f) < 4 {
			continue
		}
		idx, err := strconv.Atoi(strings.TrimSpace(f[0]))
		if err != nil {
			continue
		}
		total, _ := strconv.Atoi(strings.TrimSpace(f[len(f)-2]))
		used, uerr := strconv.Atoi(strings.TrimSpace(f[len(f)-1]))
		if uerr != nil {
			used = -1
		}
		gs = append(gs, GPU{Index: idx, Vendor: "nvidia", Name: strings.TrimSpace(strings.Join(f[1:len(f)-2], ",")), TotalMB: total, UsedMB: used})
	}
	return gs
}

var cardKeyRe = regexp.MustCompile(`^card(\d+)$`)

func parseRocmSMI(out []byte) []GPU {
	var root map[string]map[string]any
	if err := json.Unmarshal(out, &root); err != nil {
		return nil
	}
	num := func(v any) int {
		switch x := v.(type) {
		case string:
			n, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
			if err == nil {
				return int(n / (1 << 20))
			}
		case float64:
			return int(x / (1 << 20))
		}
		return -1
	}
	var gs []GPU
	for k, v := range root {
		m := cardKeyRe.FindStringSubmatch(k)
		if m == nil {
			continue
		}
		idx, _ := strconv.Atoi(m[1])
		name := ""
		for _, key := range []string{"Card Series", "Card series", "Card Model", "Card model", "Card SKU"} {
			if s, ok := v[key].(string); ok && strings.TrimSpace(s) != "" {
				name = strings.TrimSpace(s)
				break
			}
		}
		if name == "" {
			name = "AMD card " + m[1]
		}
		g := GPU{Index: idx, Vendor: "amd", Name: name, TotalMB: -1, UsedMB: -1}
		for key, val := range v {
			lk := strings.ToLower(key)
			switch {
			case strings.Contains(lk, "vram total used"):
				g.UsedMB = num(val)
			case strings.Contains(lk, "vram total memory"):
				g.TotalMB = num(val)
			}
		}
		if g.TotalMB < 0 {
			g.TotalMB = 0
		}
		gs = append(gs, g)
	}
	sort.Slice(gs, func(i, j int) bool { return gs[i].Index < gs[j].Index })
	return gs
}

func detectGPUs(run cmdRunner) []GPU {
	var gs []GPU
	if out, err := run("nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"); err == nil {
		gs = append(gs, parseNvidiaSMI(out)...)
	}
	if out, err := run("rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"); err == nil {
		gs = append(gs, parseRocmSMI(out)...)
	}
	return gs
}

type gpuCache struct {
	mu   sync.Mutex
	at   time.Time
	list []GPU
	busy bool
	run  cmdRunner
	here bool
}

func (c *gpuCache) get() []GPU {
	c.mu.Lock()
	if c.run == nil {
		c.run, c.here = runCmd, true
	}
	if (c.list == nil || time.Since(c.at) > 15*time.Second) && !c.busy {
		c.busy = true
		run, here := c.run, c.here
		done := make(chan struct{})
		go func() {
			var l []GPU
			if here {
				l = detectGPUsHere(run)
			} else {
				l = detectGPUs(run)
			}
			if l == nil {
				l = []GPU{}
			}
			c.mu.Lock()
			c.list, c.at, c.busy = l, time.Now(), false
			c.mu.Unlock()
			close(done)
		}()
		c.mu.Unlock()
		select {
		case <-done:
		case <-time.After(1500 * time.Millisecond):
		}
		c.mu.Lock()
	}
	out := append([]GPU{}, c.list...)
	c.mu.Unlock()
	return out
}

func engineVendor(bin string) string { return engineVendorHook(bin) }

var engineVendorHook = elfVendor

func elfVendor(bin string) string {
	f, err := elf.Open(bin)
	if err != nil {
		return ""
	}
	defer f.Close()
	libs, err := f.ImportedLibraries()
	if err != nil {
		return ""
	}
	for _, l := range libs {
		switch {
		case strings.HasPrefix(l, "libamdhip64") || strings.HasPrefix(l, "libhsa-runtime64"):
			return "amd"
		case strings.HasPrefix(l, "libcudart") || strings.HasPrefix(l, "libcuda.") || strings.HasPrefix(l, "libcublas"):
			return "nvidia"
		}
	}
	return ""
}

func checkDevices(ids []int) error {
	if len(ids) > 16 {
		return fmt.Errorf("at most 16 cards")
	}
	seen := map[int]bool{}
	for _, d := range ids {
		if d < 0 || d > 63 {
			return fmt.Errorf("card numbers are 0..63")
		}
		if seen[d] {
			return fmt.Errorf("card %d is listed twice", d)
		}
		seen[d] = true
	}
	return nil
}
