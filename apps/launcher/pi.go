package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

const piProviderName = "starlight-launcher"

//go:embed ext/pi_setup.js
var piSetupTemplate string

func piDisplayName(modelID string) string {
	id := strings.ToLower(modelID)
	switch {
	case strings.Contains(id, "flash"):
		return "Qwen3.8 Flash Next"
	case strings.Contains(id, "27b"):
		return "Qwen3.8 27B"
	}
	return modelID
}

func piReserveTokens(window int) int {
	r := (window/8 + 1023) / 1024 * 1024
	if r < 16384 {
		r = 16384
	}
	if r > 32768 {
		r = 32768
	}
	return r
}

func piProviderEntry(baseURL string, e EngineCfg, name string, maxTokens int, key string) obj {
	if maxTokens <= 0 {
		maxTokens = e.MaxContext / 3
		if maxTokens > 32768 {
			maxTokens = 32768
		}
	}
	if name == "" {
		name = piDisplayName(e.ModelID) + " (Starlight launcher)"
	}
	return obj{
		"baseUrl": baseURL,
		"api":     "openai-completions",
		"apiKey":  key,
		"compat":  obj{"supportsDeveloperRole": false, "supportsReasoningEffort": false, "thinkingFormat": "qwen"},
		"models": []any{obj{
			"id": e.ModelID, "name": name, "reasoning": true, "input": []any{"text"},
			"contextWindow": e.MaxContext, "maxTokens": maxTokens,
			"cost": obj{"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
		}},
	}
}

func writePiSettings(path string, reserve int) (prev int, changed bool, err error) {
	root := obj{}
	var orig []byte
	mode := os.FileMode(0o644)
	if b, e := os.ReadFile(path); e == nil {
		orig = b
		if fi, e := os.Stat(path); e == nil {
			mode = fi.Mode().Perm()
		}
		dec := json.NewDecoder(bytes.NewReader(b))
		dec.UseNumber()
		if e := dec.Decode(&root); e != nil || root == nil {
			return 0, false, fmt.Errorf("%s is not valid JSON, left untouched", path)
		}
	} else if !os.IsNotExist(e) {
		return 0, false, e
	}
	comp := asObj(root["compaction"])
	if comp == nil {
		comp = obj{}
	}
	if n, ok := comp["reserveTokens"].(json.Number); ok {
		v, _ := n.Int64()
		prev = int(v)
	}
	if prev == reserve {
		return prev, false, nil
	}
	comp["reserveTokens"] = reserve
	root["compaction"] = comp
	out, e := json.MarshalIndent(root, "", "  ")
	if e != nil {
		return prev, false, e
	}
	if e := os.MkdirAll(filepath.Dir(path), 0o700); e != nil {
		return prev, false, e
	}
	if orig != nil {
		if e := os.WriteFile(path+".bak-"+time.Now().Format("20060102-150405"), orig, 0o600); e != nil {
			return prev, false, e
		}
	}
	tmp := path + ".tmp"
	if e := os.WriteFile(tmp, append(out, '\n'), mode); e != nil {
		return prev, false, e
	}
	return prev, true, os.Rename(tmp, path)
}

func (u *UI) piStatus(c Config) obj {
	e := c.Engine
	st := obj{"dir": u.piDir, "window": e.MaxContext, "reserve_wanted": piReserveTokens(e.MaxContext), "extension": u.extStatus(), "reserve": 0}
	models := obj{"present": false, "ok": false}
	if b, err := os.ReadFile(filepath.Join(u.piDir, "models.json")); err == nil {
		var root obj
		if json.Unmarshal(b, &root) == nil {
			if p := asObj(asObj(root["providers"])[piProviderName]); p != nil {
				models["present"] = true
				if ms := asList(p["models"]); len(ms) > 0 {
					m := asObj(ms[0])
					win, _ := m["contextWindow"].(float64)
					models["window"] = int(win)
					models["id"] = str(m["id"])
					models["ok"] = int(win) == e.MaxContext && m["reasoning"] == true && asObj(p["compat"])["thinkingFormat"] == "qwen" && str(m["id"]) == e.ModelID
				}
			}
		}
	}
	st["models"] = models
	if b, err := os.ReadFile(filepath.Join(u.piDir, "settings.json")); err == nil {
		var root obj
		if json.Unmarshal(b, &root) == nil {
			if v, ok := asObj(root["compaction"])["reserveTokens"].(float64); ok {
				st["reserve"] = int(v)
			}
		}
	}
	return st
}

func (u *UI) piSetup(w http.ResponseWriter, r *http.Request) {
	var body struct {
		MaxTokens int    `json:"max_tokens"`
		Name      string `json:"name"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<16))
	_ = json.Unmarshal(b, &body)
	c := u.st.get()
	e := c.Engine
	e.APIKey = c.localKey()
	steps := []obj{}
	ok := true
	add := func(step string, err error, detail string) {
		s := obj{"step": step, "ok": err == nil, "detail": detail}
		if err != nil {
			s["detail"] = err.Error()
			ok = false
		}
		steps = append(steps, s)
	}
	base := piLocalBase(r, c)
	if err := writePiModels(filepath.Join(u.piDir, "models.json"), piProviderName, base, e, body.Name, body.MaxTokens); err != nil {
		add("models.json", err, "")
	} else {
		add("models.json", nil, fmt.Sprintf("provider %s: window %s, reasoning on, Qwen's thinking format", piProviderName, thousands(e.MaxContext)))
	}
	reserve := piReserveTokens(e.MaxContext)
	if prev, changed, err := writePiSettings(filepath.Join(u.piDir, "settings.json"), reserve); err != nil {
		add("settings.json", err, "")
	} else if !changed {
		add("settings.json", nil, fmt.Sprintf("compaction.reserveTokens already %s", thousands(reserve)))
	} else if prev > 0 {
		add("settings.json", nil, fmt.Sprintf("compaction.reserveTokens %s (was %s)", thousands(reserve), thousands(prev)))
	} else {
		add("settings.json", nil, fmt.Sprintf("compaction.reserveTokens %s", thousands(reserve)))
	}
	if already, backup, err := u.installExt(); err != nil {
		add("extension", err, "")
	} else if already {
		add("extension", nil, "repair extension already installed")
	} else if backup != "" {
		add("extension", nil, "repair extension installed (the old file is kept as "+filepath.Base(backup)+")")
	} else {
		add("extension", nil, "repair extension installed")
	}
	jsonOut(w, obj{"ok": ok, "steps": steps, "dir": u.piDir, "base_url": base, "pi": u.piStatus(c)})
}

func piLocalBase(r *http.Request, c Config) string {
	if r.Host != "" && piHostRE.MatchString(r.Host) {
		return "http://" + r.Host + "/v1"
	}
	return "http://" + hostPort(c.Listen) + "/v1"
}

func thousands(n int) string {
	s := fmt.Sprint(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

var piHostRE = regexp.MustCompile(`^[A-Za-z0-9.\-\[\]:]{1,255}$`)

func (u *UI) piSetupScript(w http.ResponseWriter, r *http.Request) {
	c := u.st.get()
	host := r.Host
	if _, _, err := net.SplitHostPort(host); err != nil || !piHostRE.MatchString(host) {
		host = hostPort(c.Listen)
	}
	e := c.Engine
	base := "http://" + host + "/v1"
	sum := sha256.Sum256(repairExt)
	cfg := obj{
		"provider": piProviderName, "legacy": legacyProviderName, "base": base,
		"entry":   piProviderEntry(base, e, "", 0, "starlight-local"),
		"reserve": piReserveTokens(e.MaxContext), "ext_name": extName,
		"ext_url": "http://" + host + "/pi/repair_compaction.js", "ext_sha256": hex.EncodeToString(sum[:]),
		"key_needed": c.keyNeeded(),
	}
	js, _ := json.Marshal(cfg)
	w.Header().Set("Content-Type", "text/javascript; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write([]byte(strings.Replace(piSetupTemplate, "__CONFIG__", string(js), 1)))
}

func (u *UI) piExtensionFile(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/javascript; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(repairExt)
}
