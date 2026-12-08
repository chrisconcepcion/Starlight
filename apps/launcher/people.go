package main

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"
)

type Person struct {
	Name    string `json:"name"`
	Key     string `json:"key"`
	Window  int    `json:"window"`
	Chats   int    `json:"chats"`
	Created string `json:"created"`
}

type PeopleKeys struct {
	Master string `json:"master"`
	Admin  string `json:"admin"`
}

const (
	ownerID        = "owner"
	maxPeople      = 64
	maxPersonChats = 8
	keyPrefix      = "starlight_"
)

var reservedNames = []string{"root", "admin", "master", "keyed", "owner"}

func (p Person) ID() string {
	sum := sha256.Sum256([]byte(p.Key))
	return hex.EncodeToString(sum[:4])
}

func newSecret() (string, error) {
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return keyPrefix + hex.EncodeToString(b[:]), nil
}

func keyTail(key string) string {
	if len(key) <= 4 {
		return ""
	}
	return "…" + key[len(key)-4:]
}

func (c Config) masterKey() string {
	if c.Engine.APIKey != "" {
		return c.Engine.APIKey
	}
	return c.PeopleKeys.Master
}

func (c Config) localKey() string {
	if c.Engine.APIKey != "" {
		return c.Engine.APIKey
	}
	if len(c.People) > 0 {
		return c.PeopleKeys.Master
	}
	return ""
}

func (c Config) keyNeeded() bool { return c.Engine.APIKey != "" || len(c.People) > 0 }

func cleanName(s string) (string, error) {
	n := strings.TrimSpace(s)
	if n == "" {
		return "", errors.New("give the person a name")
	}
	if utf8.RuneCountInString(n) > 40 {
		return "", errors.New("the name is longer than 40 characters")
	}
	for _, r := range n {
		if unicode.IsControl(r) {
			return "", errors.New("the name has a character that cannot be shown")
		}
	}
	for _, r := range reservedNames {
		if strings.EqualFold(n, r) {
			return "", fmt.Errorf("%q is a name the engine uses for its own keys: choose another", n)
		}
	}
	return n, nil
}

func checkShare(window, chats int) error {
	if window != 0 && (window < 1024 || window > 1<<22) {
		return errors.New("the longest chat is a number of tokens from 1,024 up, or empty for the window of the chats")
	}
	if chats < 1 || chats > maxPersonChats {
		return fmt.Errorf("chats at once is from 1 to %d", maxPersonChats)
	}
	return nil
}

func (p Person) windowOf(win int) int {
	if p.Window > 0 {
		return p.Window
	}
	return win
}

func (p Person) poolOf(win int) int {
	n := p.Chats
	if n < 1 {
		n = 1
	}
	return n * p.windowOf(win)
}

type keyRecord struct {
	Key        string `json:"key"`
	User       string `json:"user"`
	PoolTokens int    `json:"pool_tokens"`
	MaxContext int    `json:"max_context"`
	CreatedAt  int64  `json:"created_at"`
}

func keysFileBytes(c Config, win int) []byte {
	recs := make([]keyRecord, 0, len(c.People))
	for _, p := range c.People {
		var created int64
		if t, err := time.Parse(time.RFC3339, p.Created); err == nil {
			created = t.Unix()
		} else {
			created = time.Now().Unix()
		}
		recs = append(recs, keyRecord{Key: p.Key, User: p.Name, PoolTokens: p.poolOf(win), MaxContext: p.Window, CreatedAt: created})
	}
	b, _ := json.MarshalIndent(recs, "", "  ")
	return append(b, '\n')
}

func peopleDir(st *store, logDir string) string {
	if st.path != "" {
		return filepath.Join(filepath.Dir(st.path), "people")
	}
	return filepath.Join(logDir, "people")
}

func writeKeysFile(dir string, data []byte) (string, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	_ = os.Chmod(dir, 0o700)
	path := filepath.Join(dir, "keys.json")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, path); err != nil {
		return "", err
	}
	return path, nil
}

func keysDigest(c Config, win int) string {
	if len(c.People) == 0 {
		return ""
	}
	sum := sha256.Sum256(append(keysFileBytes(c, win), []byte(c.masterKey())...))
	return hex.EncodeToString(sum[:8])
}

func (s *store) ensureKeys() (Config, error) {
	return s.update(func(c *Config) error {
		if len(c.People) == 0 {
			return nil
		}
		if c.PeopleKeys.Master == "" && c.Engine.APIKey == "" {
			k, err := newSecret()
			if err != nil {
				return err
			}
			c.PeopleKeys.Master = k
		}
		if c.PeopleKeys.Admin == "" {
			k, err := newSecret()
			if err != nil {
				return err
			}
			c.PeopleKeys.Admin = k
		}
		return nil
	})
}

func (s *store) update(fn func(*Config) error) (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	c := s.cfg
	c.People = append([]Person(nil), c.People...)
	if err := fn(&c); err != nil {
		return s.cfg, err
	}
	s.cfg = c
	if s.path == "" {
		return c, nil
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return c, err
	}
	b, _ := json.MarshalIndent(c, "", "  ")
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return c, err
	}
	return c, os.Rename(tmp, s.path)
}

func (e *Engine) withPeople(c EngineCfg, family string, caps engineCaps) (EngineCfg, error) {
	e.keysOn, e.keysDigest, e.adminKey = false, "", ""
	cfg, err := e.st.ensureKeys()
	if err != nil {
		return c, err
	}
	if len(cfg.People) == 0 || !caps.Keys || (family == "flash" && !caps.MaxConc) {
		return c, nil
	}
	win := c.windowSent(caps)
	data := keysFileBytes(cfg, win)
	path, err := writeKeysFile(peopleDir(e.st, e.lg.dir), data)
	if err != nil {
		return c, fmt.Errorf("the keys of the people could not be written: %w", err)
	}
	c.KeysFile, c.AdminKey = path, cfg.PeopleKeys.Admin
	if c.APIKey == "" {
		c.APIKey = cfg.PeopleKeys.Master
	}
	e.keysOn, e.keysDigest, e.adminKey = true, keysDigest(cfg, win), cfg.PeopleKeys.Admin
	return c, nil
}

func requestKey(r *http.Request) string {
	if v := r.Header.Get("Authorization"); len(v) > 7 && strings.EqualFold(v[:7], "Bearer ") {
		return strings.TrimSpace(v[7:])
	}
	return strings.TrimSpace(r.Header.Get("x-api-key"))
}

func sameKey(a, b string) bool {
	return a != "" && len(a) == len(b) && subtle.ConstantTimeCompare([]byte(a), []byte(b)) == 1
}

func whoIs(c Config, r *http.Request) string {
	k := requestKey(r)
	if k == "" {
		return ""
	}
	if sameKey(k, c.masterKey()) {
		return ownerID
	}
	for _, p := range c.People {
		if sameKey(k, p.Key) {
			return p.ID()
		}
	}
	return ""
}

func whoLabel(c Config, r *http.Request) string {
	k := requestKey(r)
	if k == "" {
		return ""
	}
	if sameKey(k, c.masterKey()) {
		return ownerID
	}
	for _, p := range c.People {
		if sameKey(k, p.Key) {
			return p.Name
		}
	}
	return ""
}

func inferencePath(r *http.Request) bool {
	if r.Method != http.MethodPost {
		return false
	}
	switch r.URL.Path {
	case "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses":
		return true
	}
	return false
}

type tally struct {
	Running int `json:"running"`
	Served  int `json:"served"`
	Full    int `json:"full"`
}

type peopleTracker struct {
	mu sync.Mutex
	by map[string]*tally
}

func (t *peopleTracker) begin(id string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.by == nil {
		t.by = map[string]*tally{}
	}
	if t.by[id] == nil {
		t.by[id] = &tally{}
	}
	t.by[id].Running++
}

func (t *peopleTracker) end(id string, status int) {
	t.mu.Lock()
	defer t.mu.Unlock()
	y := t.by[id]
	if y == nil {
		return
	}
	if y.Running > 0 {
		y.Running--
	}
	switch {
	case status >= 200 && status < 400:
		y.Served++
	case status == http.StatusTooManyRequests:
		y.Full++
	}
}

func (t *peopleTracker) get(id string) tally {
	t.mu.Lock()
	defer t.mu.Unlock()
	if y := t.by[id]; y != nil {
		return *y
	}
	return tally{}
}

type codeWriter struct {
	http.ResponseWriter
	code int
}

func (w *codeWriter) WriteHeader(c int) {
	if w.code == 0 {
		w.code = c
	}
	w.ResponseWriter.WriteHeader(c)
}

func (w *codeWriter) Write(b []byte) (int, error) {
	if w.code == 0 {
		w.code = http.StatusOK
	}
	return w.ResponseWriter.Write(b)
}

func (w *codeWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *codeWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *codeWriter) status() int {
	if w.code == 0 {
		return http.StatusOK
	}
	return w.code
}

func (e *Engine) heldTokens(port int) map[string]int {
	e.mu.Lock()
	on, admin, ready := e.keysOn, e.adminKey, e.state == "ready"
	e.mu.Unlock()
	if !on || !ready || admin == "" {
		return nil
	}
	req, err := http.NewRequest(http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/v1/admin/keys", port), nil)
	if err != nil {
		return nil
	}
	req.Header.Set("Authorization", "Bearer "+admin)
	resp, err := (&http.Client{Timeout: time.Second}).Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	var body struct {
		Keys []struct {
			Key      string `json:"key"`
			InFlight int    `json:"in_flight_tokens"`
		} `json:"keys"`
	}
	if json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&body) != nil {
		return nil
	}
	out := map[string]int{}
	for _, k := range body.Keys {
		out[k.Key] = k.InFlight
	}
	return out
}

func (u *UI) peopleView(c Config, win int) []obj {
	held := u.eng.heldTokens(c.Engine.Port)
	out := make([]obj, 0, len(c.People))
	for _, p := range sortedPeople(c.People) {
		t := u.px.people.get(p.ID())
		v := obj{"id": p.ID(), "name": p.Name, "chats": p.Chats, "window": p.Window, "window_used": p.windowOf(win), "pool": p.poolOf(win), "tail": keyTail(p.Key),
			"running": t.Running, "served": t.Served, "full": t.Full}
		if held != nil {
			v["held"] = held[p.Key]
		}
		out = append(out, v)
	}
	return out
}

func (u *UI) peopleInfo(c Config, caps engineCaps, family string) obj {
	win := c.Engine.windowSent(caps)
	u.eng.mu.Lock()
	on, digest, live := u.eng.keysOn, u.eng.keysDigest, u.eng.state == "starting" || u.eng.state == "ready"
	u.eng.mu.Unlock()
	supported := caps.Keys && (family != "flash" || caps.MaxConc)
	now := ""
	if supported {
		now = keysDigest(c, win)
	}
	o := obj{"program": c.Engine.Bin != "", "supported": supported, "keys_on": on, "restart": live && now != digest, "owner_tail": "", "owner": u.px.people.get(ownerID), "max_chats": maxPersonChats}
	if len(c.People) > 0 {
		o["owner_tail"] = keyTail(c.masterKey())
	}
	return o
}

func (u *UI) people(w http.ResponseWriter, r *http.Request) {
	var b struct {
		Op     string `json:"op"`
		ID     string `json:"id"`
		Name   string `json:"name"`
		Window int    `json:"window"`
		Chats  int    `json:"chats"`
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 1<<16))
	if err := json.Unmarshal(bytes.TrimSpace(raw), &b); err != nil {
		writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error(), "json")
		return
	}
	find := func(c *Config) int {
		for i, p := range c.People {
			if p.ID() == b.ID {
				return i
			}
		}
		return -1
	}
	switch b.Op {
	case "key":
		c := u.st.get()
		for _, p := range c.People {
			if p.ID() == b.ID {
				jsonOut(w, obj{"ok": true, "key": p.Key})
				return
			}
		}
		writeErr(w, http.StatusNotFound, "there is no such person", "people")
	case "owner_key":
		c, err := u.st.ensureKeys()
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "people")
			return
		}
		if k := c.masterKey(); k != "" {
			jsonOut(w, obj{"ok": true, "key": k})
			return
		}
		writeErr(w, http.StatusNotFound, "there is no key yet: add a person first", "people")
	case "add":
		name, err := cleanName(b.Name)
		if err == nil {
			if b.Chats == 0 {
				b.Chats = 1
			}
			err = checkShare(b.Window, b.Chats)
		}
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error(), "people")
			return
		}
		var made Person
		_, err = u.st.update(func(c *Config) error {
			if len(c.People) >= maxPeople {
				return fmt.Errorf("there are already %d people", maxPeople)
			}
			for _, p := range c.People {
				if strings.EqualFold(p.Name, name) {
					return fmt.Errorf("there is already a %q", name)
				}
			}
			k, err := newSecret()
			if err != nil {
				return err
			}
			made = Person{Name: name, Key: k, Window: b.Window, Chats: b.Chats, Created: time.Now().Format(time.RFC3339)}
			c.People = append(c.People, made)
			return nil
		})
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error(), "people")
			return
		}
		if _, err := u.st.ensureKeys(); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "people")
			return
		}
		jsonOut(w, obj{"ok": true, "id": made.ID()})
	case "edit":
		err := error(nil)
		var name string
		if b.Name != "" {
			name, err = cleanName(b.Name)
		}
		if err == nil {
			err = checkShare(b.Window, b.Chats)
		}
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error(), "people")
			return
		}
		_, err = u.st.update(func(c *Config) error {
			i := find(c)
			if i < 0 {
				return errors.New("there is no such person")
			}
			if name != "" {
				for j, p := range c.People {
					if j != i && strings.EqualFold(p.Name, name) {
						return fmt.Errorf("there is already a %q", name)
					}
				}
				c.People[i].Name = name
			}
			c.People[i].Window, c.People[i].Chats = b.Window, b.Chats
			return nil
		})
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error(), "people")
			return
		}
		jsonOut(w, obj{"ok": true})
	case "remove":
		_, err := u.st.update(func(c *Config) error {
			i := find(c)
			if i < 0 {
				return errors.New("there is no such person")
			}
			c.People = append(c.People[:i], c.People[i+1:]...)
			return nil
		})
		if err != nil {
			writeErr(w, http.StatusBadRequest, err.Error(), "people")
			return
		}
		jsonOut(w, obj{"ok": true})
	default:
		writeErr(w, http.StatusBadRequest, "unknown operation", "people")
	}
}

func sortedPeople(ps []Person) []Person {
	out := append([]Person(nil), ps...)
	sort.Slice(out, func(i, j int) bool { return strings.ToLower(out[i].Name) < strings.ToLower(out[j].Name) })
	return out
}
