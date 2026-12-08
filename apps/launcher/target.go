package main

import (
	"path/filepath"
	"regexp"
	"sync"
)

const (
	targetRDNA4     = "hip72"
	targetRDNA3     = "hip"
	targetBlackwell = "nv_cuda120a"
)

var engineTargetRe = regexp.MustCompile(`^(?:flash_next_gen|starlight_serve)_(?:[A-Za-z0-9]+_)*?(hip72|nv_cuda120a|hip)_`)

func targetOfEngineName(name string) string {
	if m := engineTargetRe.FindStringSubmatch(name); m != nil {
		return m[1]
	}
	return ""
}

func is16GiBCardStart(target string) bool {
	switch target {
	case targetRDNA4, targetBlackwell:
		return true
	}
	return false
}

func targetOfBin(bin string) string {
	if bin == "" {
		return ""
	}
	return targetOfEngineName(filepath.Base(bin))
}

func targetOfGfx(v int64) string {
	switch v {
	case 120001:
		return targetRDNA4
	case 110000:
		return targetRDNA3
	}
	return ""
}

func targetFits(engine, card string) bool {
	return engine == "" || card == "" || engine == card
}

func targetName(t string) string {
	switch t {
	case targetRDNA4:
		return "RX 9070 XT"
	case targetBlackwell:
		return "NVIDIA Blackwell"
	}
	return t
}

var machineGPUs struct {
	mu sync.RWMutex
	f  func() []GPU
}

func setMachineGPUs(f func() []GPU) {
	machineGPUs.mu.Lock()
	machineGPUs.f = f
	machineGPUs.mu.Unlock()
}

func machineTarget(vendor string) string {
	machineGPUs.mu.RLock()
	f := machineGPUs.f
	machineGPUs.mu.RUnlock()
	if f == nil {
		return ""
	}
	return commonTarget(f(), vendor)
}

func commonTarget(gpus []GPU, vendor string) string {
	t := ""
	for _, g := range gpus {
		if g.Vendor != vendor {
			continue
		}
		if g.Target == "" || (t != "" && t != g.Target) {
			return ""
		}
		t = g.Target
	}
	return t
}
