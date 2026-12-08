package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

type EngineFile struct {
	Path     string    `json:"path"`
	Label    string    `json:"label"`
	Family   string    `json:"family"`
	Vendor   string    `json:"vendor"`
	Target   string    `json:"target,omitempty"`
	Modified time.Time `json:"modified"`
	SizeMB   float64   `json:"size_mb"`
	Release  bool      `json:"release"`
	Fits     bool      `json:"fits"`
	Latest   bool      `json:"latest"`
}

var (
	engineNameRe  = regexp.MustCompile(`^starlight[-_]serve`)
	shaTailRe     = regexp.MustCompile(`_[0-9a-f]{16}$`)
	releaseWordRe = regexp.MustCompile(`^(?:amd|nv)?star(?:light)?[0-9]+$`)
)

func needsOf(family, vendor string) []string {
	seen := map[string]bool{}
	var out []string
	for _, m := range supportedCatalog.all() {
		if m.Family != family || (vendor != "" && m.Vendor != "" && m.Vendor != vendor) {
			continue
		}
		for _, n := range m.Needs {
			if !seen[n] {
				seen[n] = true
				out = append(out, n)
			}
		}
	}
	sort.Strings(out)
	return out
}

func missingFormats(path string, needs []string) []string {
	if len(needs) == 0 {
		return nil
	}
	t, ok := fileTokens(path, scanTokens())
	if !ok {
		return nil
	}
	var out []string
	for _, n := range needs {
		if !t[n] {
			out = append(out, n)
		}
	}
	return out
}

func fitsAll(path string, needs []string) bool {
	if len(needs) == 0 {
		return true
	}
	t, ok := fileTokens(path, scanTokens())
	if !ok {
		return false
	}
	for _, n := range needs {
		if !t[n] {
			return false
		}
	}
	return true
}

func isReleaseName(name string) bool {
	for _, w := range strings.Split(strings.TrimSuffix(name, ".bin"), "_") {
		if releaseWordRe.MatchString(w) {
			return true
		}
	}
	return false
}

func engineLabel(name string) string {
	if families["flash"].EngineRe.MatchString(name) {
		n := strings.TrimSuffix(strings.TrimPrefix(name, "flash_next_gen_"), ".bin")
		if i := strings.LastIndex(n, "_"); i >= 0 && len(n)-i-1 >= 8 {
			n = n[:i+1] + n[i+1:i+9]
		}
		return "Flash " + strings.ReplaceAll(n, "_", " ")
	}
	n := strings.TrimSuffix(name, ".bin")
	n = strings.TrimPrefix(n, "starlight_serve")
	n = strings.TrimPrefix(n, "starlight-serve")
	n = shaTailRe.ReplaceAllString(n, "")
	n = strings.Trim(strings.ReplaceAll(n, "_", " "), " -")
	if n == "" {
		return "starlight-serve"
	}
	return n
}

func engineDirs(c Config) []string {
	var d []string
	if exe, err := os.Executable(); err == nil {
		d = append(d, filepath.Dir(exe))
	}
	if home, err := os.UserHomeDir(); err == nil {
		d = append(d, filepath.Join(home, "artifacts_bin"))
	}
	if p, err := exec.LookPath("starlight-serve"); err == nil {
		d = append(d, filepath.Dir(p))
	}
	d = append(d, c.EngineDirs...)
	seen := map[string]bool{}
	out := d[:0]
	for _, x := range d {
		if x = filepath.Clean(x); !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

func vendorRank(v string) int {
	switch v {
	case "amd":
		return 0
	case "nvidia":
		return 1
	}
	return 2
}

func scanEngines(dirs []string, vendorOf func(string) string) []EngineFile {
	seen := map[string]bool{}
	named := map[string]bool{}
	var out []EngineFile
	for _, d := range dirs {
		ents, err := os.ReadDir(d)
		if err != nil {
			continue
		}
		for _, e := range ents {
			fam := familyOfEngine(e.Name())
			if fam == "" {
				continue
			}
			p := filepath.Join(d, e.Name())
			fi, err := os.Stat(p)
			if err != nil || !fi.Mode().IsRegular() || fi.Mode()&0o111 == 0 || fi.Size() < 1<<20 || seen[p] {
				continue
			}
			seen[p] = true
			if id := fmt.Sprintf("%s/%d", e.Name(), fi.Size()); named[id] {
				continue
			} else {
				named[id] = true
			}
			v := vendorOf(p)
			out = append(out, EngineFile{Path: p, Label: engineLabel(e.Name()), Family: fam, Vendor: v, Target: targetOfEngineName(e.Name()), Modified: fi.ModTime(), SizeMB: float64(fi.Size()) / (1 << 20), Release: isReleaseName(e.Name()),
				Fits: fitsAll(p, needsOf(fam, v))})
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		if a, b := out[i].Family, out[j].Family; a != b {
			return a > b
		}
		if a, b := vendorRank(out[i].Vendor), vendorRank(out[j].Vendor); a != b {
			return a < b
		}
		if a, b := out[i].Fits, out[j].Fits; a != b {
			return a
		}
		if a, b := out[i].Release, out[j].Release; a != b {
			return a
		}
		if !out[i].Modified.Equal(out[j].Modified) {
			return out[i].Modified.After(out[j].Modified)
		}
		return out[i].Path < out[j].Path
	})
	first := map[string]bool{}
	for i := range out {
		if k := out[i].Family + "/" + out[i].Vendor + "/" + out[i].Target; !first[k] {
			first[k], out[i].Latest = true, true
		}
	}
	return out
}

func capPerMaker(list []EngineFile, n int) []EngineFile {
	count := map[string]int{}
	out := []EngineFile{}
	for _, e := range list {
		k := e.Family + "/" + e.Vendor + "/" + e.Target
		if count[k]++; count[k] <= n {
			out = append(out, e)
		}
	}
	return out
}

func pickEngine(list []EngineFile, gpus []GPU) string { return pickEngineFor(list, gpus, "27b") }

func pickEngineFor(list []EngineFile, gpus []GPU, family string) string {
	makers := map[string]bool{}
	for _, g := range gpus {
		makers[g.Vendor] = true
	}
	if len(makers) != 1 {
		return ""
	}
	for _, e := range list {
		if e.Family == family && makers[e.Vendor] && targetFitsAny(e.Target, gpus) {
			return e.Path
		}
	}
	return ""
}

func targetFitsAny(target string, gpus []GPU) bool {
	for _, g := range gpus {
		if targetFits(target, g.Target) {
			return true
		}
	}
	return len(gpus) == 0
}

func engineOfFamily(list []EngineFile, family, vendor string) string {
	return engineOfFamilyFor(list, family, vendor, "")
}

func engineOfFamilyFor(list []EngineFile, family, vendor, target string) string {
	if target == "" && vendor != "" {
		target = machineTarget(vendor)
	}
	if target != "" {
		for _, e := range list {
			if e.Family == family && (vendor == "" || e.Vendor == vendor) && e.Target == target {
				return e.Path
			}
		}
	}
	for _, e := range list {
		if e.Family == family && (vendor == "" || e.Vendor == vendor) && targetFits(e.Target, target) {
			return e.Path
		}
	}
	return ""
}

type engineCache struct {
	mu   sync.Mutex
	have bool
	at   time.Time
	key  string
	list []EngineFile
	vend func(string) string
}

func (c *engineCache) get(dirs []string) []EngineFile {
	key := strings.Join(dirs, "\x00")
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.have || c.key != key || time.Since(c.at) > 10*time.Second {
		v := c.vend
		if v == nil {
			v = engineVendor
		}
		c.list, c.key, c.at, c.have = scanEngines(dirs, v), key, time.Now(), true
	}
	return append([]EngineFile{}, c.list...)
}
