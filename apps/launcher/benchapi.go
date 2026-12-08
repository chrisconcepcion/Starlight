package main

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

func samplingRefused() obj {
	out := obj{}
	for _, fam := range []string{"27b", "flash"} {
		l := []string{}
		for _, n := range []string{"min_p", "frequency_penalty", "repetition_penalty"} {
			if !samplingTakes(fam, n, 0.5) {
				l = append(l, n)
			}
		}
		out[fam] = l
	}
	return out
}

func samplingRefusedFor(c Config) obj {
	out := samplingRefused()
	if fam := engineFamily(c); fam != "" {
		l := []string{}
		refuses := programRefuses(c)
		for _, n := range []string{"min_p", "frequency_penalty", "repetition_penalty"} {
			if _, refused := refuses[n]; refused {
				l = append(l, n)
			}
		}
		out[fam] = l
	}
	return out
}

func samplingNoneFor(c Config) obj {
	out := obj{"27b": []string{}, "flash": []string{}}
	if fam := engineFamily(c); fam != "" {
		out[fam] = programHasNone(c)
	}
	return out
}

func (u *UI) benchState(w http.ResponseWriter, r *http.Request) {
	jsonOut(w, u.bench.Snapshot())
}

func (u *UI) benchStart(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Label    string      `json:"label"`
		Bench    BenchCfg    `json:"bench"`
		Sampling SamplingCfg `json:"sampling"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<18))
	if err := json.Unmarshal(b, &body); err != nil {
		writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error(), "json")
		return
	}
	if len(body.Label) > 60 {
		body.Label = body.Label[:60]
	}
	patch := cfgPatch{Bench: &body.Bench, Sampling: &body.Sampling}
	c := u.st.get()
	if err := patch.apply(&c, u.skinsDir(), nil, u.idx); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error(), "invalid")
		return
	}
	if err := u.st.set(c); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "save")
		return
	}
	m, err := u.bench.Start(strings.TrimSpace(body.Label), c.Bench, c.Sampling)
	if err != nil {
		writeErr(w, http.StatusConflict, err.Error(), "bench")
		return
	}
	jsonOut(w, obj{"ok": true, "id": m.ID})
}

func (u *UI) benchStop(w http.ResponseWriter, r *http.Request) {
	jsonOut(w, obj{"ok": true, "stopped": u.bench.Stop()})
}

func (u *UI) benchDelete(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ID string `json:"id"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<12))
	_ = json.Unmarshal(b, &body)
	if err := u.bench.Delete(body.ID); err != nil {
		writeErr(w, http.StatusConflict, err.Error(), "bench")
		return
	}
	jsonOut(w, obj{"ok": true})
}

func (u *UI) benchCompare(w http.ResponseWriter, r *http.Request) {
	var body struct {
		A string `json:"a"`
		B string `json:"b"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<12))
	_ = json.Unmarshal(b, &body)
	text, err := u.bench.Compare(body.A, body.B)
	if err != nil {
		writeErr(w, http.StatusConflict, err.Error(), "bench")
		return
	}
	jsonOut(w, obj{"ok": true, "text": text})
}

func (u *UI) benchFile(w http.ResponseWriter, r *http.Request) {
	parts := strings.Split(strings.TrimPrefix(r.URL.Path, "/launcher/bench/"), "/")
	if len(parts) != 2 || !runIDRe.MatchString(parts[0]) {
		http.NotFound(w, r)
		return
	}
	types := map[string]string{"results.json": "application/json", "progress.log": "text/plain; charset=utf-8", "meta.json": "application/json"}
	ct, ok := types[parts[1]]
	if !ok {
		http.NotFound(w, r)
		return
	}
	f, err := os.Open(filepath.Join(u.bench.dir, parts[0], parts[1]))
	if err != nil {
		http.NotFound(w, r)
		return
	}
	defer f.Close()
	w.Header().Set("Content-Type", ct)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Disposition", `attachment; filename="`+parts[0]+"-"+parts[1]+`"`)
	_, _ = io.Copy(w, f)
}
