package main

import (
	_ "embed"
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

//go:embed drafters.json
var drafterJSON []byte

const defaultDrafterFile = "qwen38_27b_dflash2_zlab_q4g64_pruned.sidecar.json"

type drafterKnown struct {
	File   string `json:"file"`
	Label  string `json:"label"`
	Note   string `json:"note"`
	SameAs string `json:"same_as,omitempty"`
}

type Drafter struct {
	Path        string  `json:"path"`
	File        string  `json:"file"`
	Label       string  `json:"label"`
	Note        string  `json:"note,omitempty"`
	SizeMB      float64 `json:"size_mb"`
	Picked      bool    `json:"picked"`
	Known       bool    `json:"known"`
	Recommended bool    `json:"recommended,omitempty"`
	Build       string  `json:"build,omitempty"`
	Missing     bool    `json:"missing,omitempty"`
}

func drafterAlts(file string) []string {
	var out []string
	for _, k := range knownDrafters() {
		if k.SameAs == file {
			out = append(out, k.File)
		}
	}
	return out
}

func canonicalDrafterFile(file string) string {
	for _, k := range knownDrafters() {
		if k.File == file && k.SameAs != "" {
			return k.SameAs
		}
	}
	return file
}

func knownDrafters() []drafterKnown {
	var f struct {
		Drafters []drafterKnown `json:"drafters"`
	}
	if err := json.Unmarshal(drafterJSON, &f); err != nil {
		panic("built-in drafters.json: " + err.Error())
	}
	return f.Drafters
}

func drafterLabel(file string) string {
	s := strings.TrimSuffix(file, ".sidecar.json")
	s = strings.TrimPrefix(strings.TrimPrefix(s, "qwen38_27b_dflash2_"), "zlab_")
	s = strings.ReplaceAll(strings.ReplaceAll(s, "_pruned", ""), "_", " ")
	if s == "" {
		return file
	}
	return s
}

func drafterRunnable(jsonPath string) (size int64, ok bool) {
	fi, err := os.Stat(strings.TrimSuffix(jsonPath, ".json") + ".bin")
	if err != nil || fi.IsDir() {
		return 0, false
	}
	return fi.Size(), true
}

func drafterFiles(dirs []string) map[string]Drafter {
	known := map[string]int{}
	kl := knownDrafters()
	for i, k := range kl {
		known[k.File] = i
	}
	var all []Drafter
	seen := map[string]bool{}
	for _, d := range dirs {
		base := filepath.Clean(d)
		_ = filepath.WalkDir(base, func(p string, de fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if de.IsDir() {
				if rel, _ := filepath.Rel(base, p); strings.Count(rel, string(filepath.Separator)) >= 2 || de.Name() == "emu" {
					return filepath.SkipDir
				}
				return nil
			}
			file := de.Name()
			if !strings.HasSuffix(file, ".sidecar.json") || strings.Contains(file, ".partial") || seen[p] {
				return nil
			}
			size, ok := drafterRunnable(p)
			if !ok {
				return nil
			}
			seen[p] = true
			x := Drafter{Path: p, File: file, Label: drafterLabel(file), SizeMB: float64(size) / (1 << 20)}
			if i, isKnown := known[file]; isKnown {
				x.Label, x.Note, x.Known = kl[i].Label, kl[i].Note, true
			}
			all = append(all, x)
			return nil
		})
	}
	sort.SliceStable(all, func(i, j int) bool {
		ui, uj := strings.Contains(all[i].Path, "upload"), strings.Contains(all[j].Path, "upload")
		if ui != uj {
			return !ui
		}
		return all[i].Path < all[j].Path
	})
	out := map[string]Drafter{}
	for _, x := range all {
		if _, have := out[x.File]; !have {
			out[x.File] = x
		}
	}
	return out
}

func listDrafters(dirs []string, m *Supported, vendor string) []Drafter {
	have := drafterFiles(dirs)
	var rules []DrafterRule
	if m != nil {
		rules = m.drafterRules()
	} else {
		rules = []DrafterRule{{File: defaultDrafterFile, Recommended: true}}
	}
	out := []Drafter{}
	pick := ""
	if m != nil {
		pick = m.drafterFile(vendor)
	} else {
		pick = defaultDrafterFile
	}
	add := func(r DrafterRule) {
		if !r.forVendor(vendor) {
			return
		}
		d, ok := have[r.File]
		if !ok {
			for _, alt := range drafterAlts(r.File) {
				if x, found := have[alt]; found {
					d, ok = x, true
					d.Build, d.File = x.File, r.File
					break
				}
			}
		}
		if !ok {
			return
		}
		for _, x := range out {
			if x.File == d.File {
				return
			}
		}
		d.Recommended, d.Picked = r.Recommended, r.File == pick
		out = append(out, d)
	}
	for _, r := range rules {
		if r.File == pick {
			add(r)
		}
	}
	for _, r := range rules {
		add(r)
	}
	return out
}

func missingDrafters(dirs []string, m *Supported, vendor string) []Drafter {
	have := listDrafters(dirs, m, vendor)
	var rules []DrafterRule
	if m != nil {
		rules = m.drafterRules()
	} else {
		rules = []DrafterRule{{File: defaultDrafterFile, Recommended: true}}
	}
	known := map[string]drafterKnown{}
	for _, k := range knownDrafters() {
		known[k.File] = k
	}
	out := []Drafter{}
	for _, r := range rules {
		if !r.forVendor(vendor) {
			continue
		}
		skip := false
		for _, h := range have {
			if h.File == r.File {
				skip = true
			}
		}
		if skip {
			continue
		}
		d := Drafter{File: r.File, Label: drafterLabel(r.File), Recommended: r.Recommended, Missing: true}
		if k, ok := known[r.File]; ok {
			d.Label, d.Note, d.Known = k.Label, k.Note, true
		}
		out = append(out, d)
	}
	return out
}

func noDrafterMessage(m *Supported, vendor string) string {
	rules := []DrafterRule{{File: defaultDrafterFile, Recommended: true}}
	if m != nil {
		rules = m.drafterRules()
	}
	var names []string
	for _, r := range rules {
		if r.forVendor(vendor) {
			names = append(names, r.File)
		}
	}
	msg := "DFlash2 needs a drafter file and none that fits this model is in the model folders"
	if len(names) > 0 {
		msg += ": put " + strings.Join(names, " or ") + " (and the .sidecar.bin beside it) in a model folder"
	}
	if m == nil || m.allowsSpec("mtp") {
		return msg + ", or choose MTP in Speed"
	}
	return msg + ", or choose another speed"
}

func drafterFor(m *Supported, vendor string) string {
	if m == nil {
		return defaultDrafterFile
	}
	return m.drafterFile(vendor)
}

func resolveDrafter(dirs []string, m *Supported, vendor string) string {
	l := listDrafters(dirs, m, vendor)
	if len(l) == 0 {
		return ""
	}
	return l[0].Path
}
