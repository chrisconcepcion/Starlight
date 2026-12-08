package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

var amdIDsFiles = []string{"/usr/share/libdrm/amdgpu.ids", "/opt/amdgpu/share/libdrm/amdgpu.ids"}

func readTrim(p string) string {
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func kfdProps(p string) map[string]int64 {
	m := map[string]int64{}
	b, err := os.ReadFile(p)
	if err != nil {
		return m
	}
	for _, ln := range strings.Split(string(b), "\n") {
		f := strings.Fields(ln)
		if len(f) == 2 {
			if v, err := strconv.ParseInt(f[1], 10, 64); err == nil {
				m[f[0]] = v
			}
		}
	}
	return m
}

func amdName(root string, device int64, rev string) string {
	want := fmt.Sprintf("%04x,", device)
	r := strings.ToLower(strings.TrimPrefix(strings.TrimSpace(rev), "0x"))
	best := ""
	for _, f := range amdIDsFiles {
		b, err := os.ReadFile(filepath.Join(root, f))
		if err != nil {
			continue
		}
		for _, ln := range strings.Split(string(b), "\n") {
			if !strings.HasPrefix(strings.ToLower(ln), want) {
				continue
			}
			parts := strings.SplitN(ln, ",", 3)
			if len(parts) < 3 {
				continue
			}
			name := strings.TrimSpace(parts[2])
			if strings.ToLower(strings.TrimSpace(parts[1])) == r {
				return name
			}
			if best == "" {
				best = name
			}
		}
		if best != "" {
			return best
		}
	}
	return best
}

var nodeNumRe = regexp.MustCompile(`/(\d+)$`)

func nodeNum(p string) int {
	m := nodeNumRe.FindStringSubmatch(p)
	if m == nil {
		return -1
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

func amdFromSysfs(root string) []GPU {
	nodes, _ := filepath.Glob(filepath.Join(root, "sys/class/kfd/kfd/topology/nodes/*"))
	sort.Slice(nodes, func(i, j int) bool { return nodeNum(nodes[i]) < nodeNum(nodes[j]) })
	var gs []GPU
	for _, n := range nodes {
		if nodeNum(n) < 0 {
			continue
		}
		p := kfdProps(filepath.Join(n, "properties"))
		if p["simd_count"] == 0 {
			continue
		}
		g := GPU{Index: len(gs), Vendor: "amd", TotalMB: 0, UsedMB: -1, Target: targetOfGfx(p["gfx_target_version"])}
		dev := filepath.Join(root, "sys/class/drm", fmt.Sprintf("renderD%d", p["drm_render_minor"]), "device")
		g.Name = readTrim(filepath.Join(dev, "product_name"))
		if g.Name == "" {
			g.Name = amdName(root, p["device_id"], readTrim(filepath.Join(dev, "revision")))
		}
		if g.Name == "" {
			g.Name = fmt.Sprintf("AMD card %04x", p["device_id"])
		}
		banks, _ := filepath.Glob(filepath.Join(n, "mem_banks/*/properties"))
		for _, b := range banks {
			if bp := kfdProps(b); bp["heap_type"] == 1 {
				g.TotalMB += int(bp["size_in_bytes"] >> 20)
			}
		}
		if v, err := strconv.ParseInt(readTrim(filepath.Join(dev, "mem_info_vram_used")), 10, 64); err == nil {
			g.UsedMB = int(v >> 20)
		}
		gs = append(gs, g)
	}
	return gs
}

func amdTargetsFromSysfs(root string) []string {
	var out []string
	for _, g := range amdFromSysfs(root) {
		out = append(out, g.Target)
	}
	return out
}

func withTargets(gs []GPU, root string) []GPU {
	var amd []int
	for i, g := range gs {
		if g.Vendor == "amd" && g.Target == "" {
			amd = append(amd, i)
		}
	}
	if len(amd) == 0 {
		return gs
	}
	ts := amdTargetsFromSysfs(root)
	if len(ts) != len(amd) {
		return gs
	}
	out := append([]GPU{}, gs...)
	for k, i := range amd {
		out[i].Target = ts[k]
	}
	return out
}

func detectGPUsHere(run cmdRunner) []GPU {
	gs := detectGPUs(run)
	for _, g := range gs {
		if g.Vendor == "amd" {
			return withTargets(gs, "/")
		}
	}
	return append(gs, amdFromSysfs("/")...)
}
