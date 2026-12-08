package main

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

var capTokens = []string{oneProgramToken, "--embed-host", "--no-embed-host", "--car\x00", "--spec-keep-p\x00", stochEnvName, "--kv-host-tier\x00", "--pending-timeout-ms\x00", "--reasoning-effort\x00", "--vision-max-tokens\x00", "--max-concurrency\x00", "--idle-lane-ttl-s\x00", "--tp2\x00", "--pp-device\x00", "--loop-adapter\x00", "--loop-passes\x00", "--loop-cd-omega\x00", "--drafter loop1 needs", d2OneLaneToken, d2PicturesToken, d2PicturesOneCardToken, pictureChatsToken, "--check-serves\x00", "--api-keys-file\x00", "--admin-key\x00", "repetition_penalty"}

func scanTokens() []string {
	seen := map[string]bool{}
	var out []string
	for _, t := range capTokens {
		if !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	for _, m := range supportedCatalog.all() {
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

type scanRec struct {
	Size   int64    `json:"size"`
	Mtime  int64    `json:"mtime"`
	Looked []string `json:"looked"`
	Found  []string `json:"found"`
}

var scanState struct {
	mu   sync.Mutex
	recs map[string]scanRec
	file string
}

func scanCacheAt(path string) {
	scanState.mu.Lock()
	defer scanState.mu.Unlock()
	scanState.file, scanState.recs = path, map[string]scanRec{}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &scanState.recs)
	}
}

func scanSave() {
	if scanState.file == "" {
		return
	}
	b, err := json.Marshal(scanState.recs)
	if err != nil {
		return
	}
	tmp := scanState.file + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, scanState.file)
	}
}

func subset(want, have []string) bool {
	h := map[string]bool{}
	for _, x := range have {
		h[x] = true
	}
	for _, w := range want {
		if !h[w] {
			return false
		}
	}
	return true
}

func fileTokens(path string, want []string) (found map[string]bool, ok bool) {
	fi, err := os.Stat(path)
	if err != nil || !fi.Mode().IsRegular() {
		return nil, false
	}
	scanState.mu.Lock()
	defer scanState.mu.Unlock()
	if scanState.recs == nil {
		scanState.recs = map[string]scanRec{}
	}
	key := filepath.Clean(path)
	if r, hit := scanState.recs[key]; hit && r.Size == fi.Size() && r.Mtime == fi.ModTime().UnixNano() && subset(want, r.Looked) {
		return toSet(r.Found), true
	}
	ask := append([]string{}, want...)
	if r, hit := scanState.recs[key]; hit && r.Size == fi.Size() && r.Mtime == fi.ModTime().UnixNano() {
		ask = append(ask, r.Looked...)
	}
	ask = uniq(ask)
	got, err := scanFile(path, ask)
	if err != nil {
		return nil, false
	}
	var fnd []string
	for _, a := range ask {
		if got[a] {
			fnd = append(fnd, a)
		}
	}
	scanState.recs[key] = scanRec{Size: fi.Size(), Mtime: fi.ModTime().UnixNano(), Looked: ask, Found: fnd}
	scanSave()
	return toSet(fnd), true
}

func toSet(l []string) map[string]bool {
	m := make(map[string]bool, len(l))
	for _, x := range l {
		m[x] = true
	}
	return m
}

func uniq(l []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, x := range l {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	sort.Strings(out)
	return out
}

func scanFile(path string, names []string) (map[string]bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	found := map[string]bool{}
	need := make([][]byte, 0, len(names))
	longest := 1
	for _, n := range names {
		need = append(need, []byte(n))
		if len(n) > longest {
			longest = len(n)
		}
	}
	buf := make([]byte, 4<<20)
	keep := 0
	for len(found) < len(names) {
		n, rerr := f.Read(buf[keep:])
		if n > 0 {
			chunk := buf[:keep+n]
			for i, nd := range need {
				if !found[names[i]] && bytes.Contains(chunk, nd) {
					found[names[i]] = true
				}
			}
			keep = longest - 1
			if keep > len(chunk) {
				keep = len(chunk)
			}
			copy(buf, chunk[len(chunk)-keep:])
		}
		if rerr != nil {
			if rerr != io.EOF {
				return nil, rerr
			}
			break
		}
	}
	return found, nil
}
