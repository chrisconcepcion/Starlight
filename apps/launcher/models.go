package main

import (
	"crypto/md5"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

type ModelInfo struct {
	Path         string              `json:"path"`
	Label        string              `json:"label"`
	MD5          string              `json:"md5"`
	SizeGB       float64             `json:"size_gb"`
	ID           string              `json:"id"`
	Group        string              `json:"group"`
	Original     string              `json:"original"`
	Family       string              `json:"family"`
	Title        string              `json:"title"`
	Verified     bool                `json:"verified"`
	Vendor       string              `json:"vendor"`
	MinCards     int                 `json:"min_cards"`
	CardsBy      map[string][]int    `json:"cards_by,omitempty"`
	Targets      []string            `json:"targets,omitempty"`
	KV           []string            `json:"kv"`
	KVVendor     map[string][]string `json:"kv_vendor,omitempty"`
	Spec         []string            `json:"spec"`
	Note         string              `json:"note"`
	Needs        []string            `json:"needs,omitempty"`
	Drafter      string              `json:"drafter,omitempty"`
	Largest      []Largest           `json:"largest,omitempty"`
	SpecNote     string              `json:"spec_note,omitempty"`
	EffortNote   string              `json:"effort_note,omitempty"`
	Hidden       bool                `json:"hidden,omitempty"`
	TwoCardChats bool                `json:"two_card_chats,omitempty"`
	AblOf        string              `json:"abl_of,omitempty"`
}

type md5Index struct {
	mu      sync.Mutex
	file    string
	cache   map[string]string
	pending map[string]bool
	sem     chan struct{}
}

func newMD5Index(dir string) *md5Index {
	m := &md5Index{file: filepath.Join(dir, "md5cache.json"), cache: map[string]string{}, pending: map[string]bool{}, sem: make(chan struct{}, 1)}
	if b, err := os.ReadFile(m.file); err == nil {
		_ = json.Unmarshal(b, &m.cache)
	}
	return m
}

func fileKey(path string, fi fs.FileInfo) string {
	return fmt.Sprintf("%s|%d|%d", path, fi.Size(), fi.ModTime().UnixNano())
}

func (m *md5Index) lookup(path string, fi fs.FileInfo, compute bool) string {
	key := fileKey(path, fi)
	m.mu.Lock()
	defer m.mu.Unlock()
	if v, ok := m.cache[key]; ok {
		return v
	}
	if b, err := os.ReadFile(path + ".md5"); err == nil {
		f := strings.Fields(string(b))
		if len(f) > 0 && len(f[0]) == 32 {
			if sfi, err := os.Stat(path + ".md5"); err == nil && !sfi.ModTime().Before(fi.ModTime()) {
				m.cache[key] = strings.ToLower(f[0])
				return m.cache[key]
			}
		}
	}
	if compute && !m.pending[key] {
		m.pending[key] = true
		go func() {
			m.sem <- struct{}{}
			defer func() { <-m.sem }()
			sum := hashFile(path)
			m.mu.Lock()
			delete(m.pending, key)
			if sum != "" {
				m.cache[key] = sum
				b, _ := json.Marshal(m.cache)
				_ = os.WriteFile(m.file, b, 0o644)
			}
			m.mu.Unlock()
		}()
	}
	return ""
}

func (m *md5Index) pendingN() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.pending)
}

func hashFile(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := md5.New()
	if _, err := io.CopyBuffer(h, f, make([]byte, 4<<20)); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

func labelFor(title, sum string) string {
	if len(sum) >= 8 {
		return fmt.Sprintf("%s (%s)", title, sum[:8])
	}
	return title + " (md5 not computed)"
}

func scanModels(dirs []string, idx *md5Index, selected string) []ModelInfo {
	out, _ := scanModelsHidden(dirs, idx, selected)
	return out
}

func scanModelsHidden(dirs []string, idx *md5Index, selected string) ([]ModelInfo, int) {
	out := []ModelInfo{}
	hidden := 0
	type found struct {
		p  string
		fi fs.FileInfo
	}
	var all []found
	walkModelFiles(dirs, func(p string, fi fs.FileInfo) { all = append(all, found{p, fi}) })
	var order []string
	byReal := map[string][]int{}
	for i, f := range all {
		r := realFile(f.p)
		if _, seen := byReal[r]; !seen {
			order = append(order, r)
		}
		if f.p == selected {
			byReal[r] = append([]int{i}, byReal[r]...)
		} else {
			byReal[r] = append(byReal[r], i)
		}
	}
	for _, r := range order {
		listed := false
		for k, i := range byReal[r] {
			p, fi := all[i].p, all[i].fi
			sum := idx.lookup(p, fi, p == selected || (k == 0 && supportedCatalog.sizeCandidate(p, fi.Size())))
			v := supportedCatalog.match(p, fi.Size(), sum)
			if v.M == nil {
				continue
			}
			m := v.M
			out = append(out, ModelInfo{
				Path: p, Label: labelFor(m.Title, sum), MD5: sum, SizeGB: float64(fi.Size()) / (1 << 30),
				ID: m.ID, Group: m.Group, Original: families[m.Family].Original, Family: m.Family, Title: m.Title, Verified: v.Verified, Vendor: m.Vendor, MinCards: m.cards(), CardsBy: m.CardsBy, Targets: append([]string{}, m.Targets...),
				KV: append([]string{}, m.KV...), KVVendor: m.KVVendor, Spec: append([]string{}, m.Spec...), Note: m.Note, Needs: append([]string{}, m.Needs...), Drafter: m.Drafter,
				Largest: append([]Largest{}, m.Largest...), SpecNote: m.SpecNote, EffortNote: m.EffortNote, Hidden: m.hiddenOnThisMachine(), AblOf: m.AblOf,
				TwoCardChats: m.twoCardChats("nvidia"),
			})
			listed = true
			break
		}
		if !listed {
			hidden++
		}
	}
	sortModels(out)
	return out, hidden
}

type MissingModel struct {
	ID       string   `json:"id"`
	Group    string   `json:"group"`
	Original string   `json:"original"`
	Family   string   `json:"family"`
	Title    string   `json:"title"`
	File     string   `json:"file"`
	MD5      string   `json:"md5"`
	SizeGB   float64  `json:"size_gb"`
	Vendor   string   `json:"vendor"`
	MinCards int      `json:"min_cards"`
	Targets  []string `json:"targets,omitempty"`
	AblOf    string   `json:"abl_of,omitempty"`
	Hidden   bool     `json:"hidden,omitempty"`
}

func missingModels(found []ModelInfo) []MissingModel {
	all := supportedCatalog.all()
	byID := map[string]Supported{}
	for _, e := range all {
		byID[e.ID] = e
	}
	have := map[string]bool{}
	for _, m := range found {
		have[m.ID] = true
		for _, h := range byID[m.ID].MD5 {
			have["md5:"+h] = true
		}
	}
	var order []ModelInfo
	byTitle := map[string]MissingModel{}
	for _, e := range all {
		if e.Hidden || have[e.ID] || len(e.Files) == 0 {
			continue
		}
		dup := false
		for _, h := range e.MD5 {
			if have["md5:"+h] {
				dup = true
			}
		}
		if dup {
			continue
		}
		md5 := ""
		if len(e.MD5) > 0 && len(e.MD5[0]) >= 8 {
			md5 = e.MD5[0][:8]
		}
		mm := MissingModel{ID: e.ID, Group: e.Group, Original: families[e.Family].Original, Family: e.Family, Title: e.Title, File: e.Files[0], MD5: md5,
			SizeGB: float64(e.Size) / (1 << 30), Vendor: e.Vendor, MinCards: e.cards(), Targets: append([]string{}, e.Targets...), AblOf: e.AblOf}
		byTitle[e.ID] = mm
		order = append(order, ModelInfo{ID: e.ID, Group: e.Group, Title: e.Title, AblOf: e.AblOf, Label: e.Files[0]})
	}
	sortModels(order)
	out := []MissingModel{}
	for _, o := range order {
		out = append(out, byTitle[o.ID])
	}
	return out
}

func findDrafter(dirs []string, name string) string {
	if name == "" {
		return ""
	}
	for _, p := range scanDrafters(dirs) {
		if filepath.Base(p) == name {
			return p
		}
	}
	return ""
}

func scanDrafters(dirs []string) []string {
	out := []string{}
	seen := map[string]bool{}
	for _, d := range dirs {
		base := filepath.Clean(d)
		_ = filepath.WalkDir(base, func(p string, de fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if de.IsDir() {
				if rel, _ := filepath.Rel(base, p); strings.Count(rel, string(filepath.Separator)) >= 2 {
					return filepath.SkipDir
				}
				return nil
			}
			if strings.HasSuffix(p, ".sidecar.json") && !seen[p] {
				seen[p] = true
				out = append(out, p)
			}
			return nil
		})
	}
	sort.Strings(out)
	return out
}

func scanLoopAdapters(dirs []string) []string {
	out := []string{}
	seen := map[string]bool{}
	for _, d := range dirs {
		base := filepath.Clean(d)
		_ = filepath.WalkDir(base, func(p string, de fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if de.IsDir() {
				if rel, _ := filepath.Rel(base, p); strings.Count(rel, string(filepath.Separator)) >= 2 {
					return filepath.SkipDir
				}
				return nil
			}
			if filepath.Base(p) == "ckpt_final.safetensors" && !seen[p] {
				seen[p] = true
				out = append(out, p)
			}
			return nil
		})
	}
	sort.Strings(out)
	return out
}

func resolveLoopAdapter(dirs []string, modelPath string) string {
	if adapters := scanLoopAdapters(dirs); len(adapters) > 0 {
		return adapters[0]
	}
	if modelPath != "" {
		dir := filepath.Dir(modelPath)
		for _, cand := range []string{
			filepath.Join(dir, "ckpt_final.safetensors"),
			filepath.Join(dir, "looped_qwen3_8_flash_next", "ckpt_final.safetensors"),
			filepath.Join(filepath.Dir(dir), "looped_qwen3_8_flash_next", "ckpt_final.safetensors"),
		} {
			if isFile(cand) {
				return cand
			}
		}
	}
	return ""
}
