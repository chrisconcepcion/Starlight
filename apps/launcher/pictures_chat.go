package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"hash/maphash"
	"image"
	"io"
	"net/http"
	"strings"
	"sync"
)

type pictureLimits struct {
	Each  int
	Count int
	Total int
}

const (
	pictureFlashCount = 8
	picture27BTotal   = 32768
)

func pictureLimitsFor(c Config) pictureLimits {
	if !c.Engine.Vision {
		return pictureLimits{}
	}
	if engineFamily(c) == "flash" {
		return pictureLimits{Count: pictureFlashCount}
	}
	return pictureLimits{Each: picture27BBudget, Total: picture27BTotal}
}

func (l pictureLimits) step() int {
	n := l.Count
	if n == 0 && l.Total > 0 && l.Each > 0 {
		n = l.Total / l.Each
	}
	return max(1, n/2)
}

const pictureLeftOut = "[a picture sent earlier in this conversation was left out here: it no longer fits the window of this start or the pictures one request can hold]"

const pictureLeftOutWindow = pictureLeftOut

const (
	windowRoom        = 256 + 32
	pictureNoteTokens = 40
)

func (l pictureLimits) windowStep(window int) int {
	s := l.step()
	if l.Each > 0 && window > 0 {
		s = min(s, max(1, window/l.Each/2))
	}
	return s
}

func pictureCosts(parts []map[string]any, each int) []int {
	out := make([]int, len(parts))
	for i, p := range parts {
		out[i] = pictureCost(partURL(p), each)
		if out[i] <= 0 {
			out[i] = 1024
		}
	}
	return out
}

func windowCut(cost []int, n, w, step int) int {
	over := n - (w - windowRoom)
	if over <= 0 || len(cost) < 2 {
		return 0
	}
	need, freed := 0, 0
	for need < len(cost)-1 && freed < over {
		freed += max(1, cost[need]-pictureNoteTokens)
		need++
	}
	if freed < over {
		return 0
	}
	return min((need+step-1)/step*step, len(cost)-1)
}

func isPicturePart(part map[string]any) bool { return part["type"] == "image_url" }

func pictureParts(req obj) []map[string]any {
	var out []map[string]any
	msgs, _ := req["messages"].([]any)
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		parts, _ := mm["content"].([]any)
		for _, p := range parts {
			if part, _ := p.(map[string]any); part != nil && isPicturePart(part) {
				out = append(out, part)
			}
		}
	}
	return out
}

func partURL(part map[string]any) string {
	switch iu := part["image_url"].(type) {
	case map[string]any:
		u, _ := iu["url"].(string)
		return u
	case string:
		return iu
	}
	return ""
}

func leaveOut(part map[string]any, note string) {
	for k := range part {
		delete(part, k)
	}
	part["type"] = "text"
	part["text"] = note
}

func pictureRefusedNote(reason string) string {
	return "[a picture was left out here to get past the engine's refusal: " + shorten(reason, 160) + "]"
}

func pictureSize(url string) (w, h int, ok bool) {
	rest, found := strings.CutPrefix(url, "data:")
	if !found {
		return 0, 0, false
	}
	head, b64, found := strings.Cut(rest, ",")
	if !found || !strings.HasSuffix(head, ";base64") {
		return 0, 0, false
	}
	try := func(s string) (int, int, bool) {
		raw, err := base64.StdEncoding.DecodeString(s)
		if err != nil {
			return 0, 0, false
		}
		cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
		if err != nil {
			return 0, 0, false
		}
		return cfg.Width, cfg.Height, true
	}
	if len(b64) > 1<<19 {
		if w, h, ok := try(b64[:1<<19]); ok {
			return w, h, true
		}
	}
	return try(b64)
}

func pictureCost(url string, each int) int {
	w, h, ok := pictureSize(url)
	if !ok {
		return each
	}
	n := pictureTokens(w, h)
	if each > 0 && n > each {
		n = each
	}
	return n
}

func pictureCut(cost []int, lim pictureLimits) int {
	n := len(cost)
	sum := 0
	for _, c := range cost {
		sum += c
	}
	need := 0
	for need < n-1 && ((lim.Count > 0 && n-need > lim.Count) || (lim.Total > 0 && sum > lim.Total)) {
		sum -= cost[need]
		need++
	}
	if need == 0 {
		return 0
	}
	step := lim.step()
	return min((need+step-1)/step*step, n-1)
}

func limitPictures(req obj, lim pictureLimits) int {
	if lim.Count <= 0 && lim.Total <= 0 {
		return 0
	}
	parts := pictureParts(req)
	if len(parts) < 2 {
		return 0
	}
	cost := make([]int, len(parts))
	if lim.Total > 0 {
		for i, p := range parts {
			cost[i] = pictureCost(partURL(p), lim.Each)
		}
	}
	cut := pictureCut(cost, lim)
	for _, p := range parts[:cut] {
		leaveOut(p, pictureLeftOut)
	}
	return cut
}

func keepNewestPictures(req obj, keep int, note string) int {
	parts := pictureParts(req)
	for i := 0; i < len(parts)-keep; i++ {
		leaveOut(parts[i], note)
	}
	return len(parts)
}

func refusalText(body []byte) string {
	var e struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(body, &e) == nil && e.Error.Message != "" {
		return e.Error.Message
	}
	return string(body)
}

func pictureLadder(n int) []int {
	var out []int
	for k := n / 2; k >= 1; k /= 2 {
		out = append(out, k)
	}
	return append(out, 0)
}

func pictureRefusal(body []byte) bool {
	var e struct {
		Error struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	text, code := string(body), ""
	if json.Unmarshal(body, &e) == nil && (e.Error.Message != "" || e.Error.Code != "") {
		text, code = e.Error.Message, e.Error.Code
	}
	if code == "context_length_exceeded" {
		return false
	}
	if strings.HasPrefix(code, "media_") {
		return true
	}
	text = strings.ToLower(text)
	for _, w := range []string{"picture", "image", "vision", "media", "pixel", "photo"} {
		if strings.Contains(text, w) {
			return true
		}
	}
	return false
}

func windowRefusal(body []byte, req obj) (n, w int, ok bool) {
	if n, _, w, ok = parseOverflow(body); ok {
		return n, w, true
	}
	if n, w, ok = parsePromptTooLong(body); ok {
		return n, w, true
	}
	if need, limit, kok := parseKeyOverflow(body); kok {
		asked := engineDefaultMaxTokens
		if _, v, has := maxTokensOf(req); has && v > 0 {
			asked = v
		}
		if n = need - asked; n > 0 {
			return n, limit, true
		}
	}
	return 0, 0, false
}

type pictureShield struct {
	base  http.RoundTripper
	stats *Stats
	cfg   func() Config
}

func withBody(r *http.Request, b []byte) *http.Request {
	c := r.Clone(r.Context())
	c.Body = io.NopCloser(bytes.NewReader(b))
	c.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(b)), nil }
	c.ContentLength = int64(len(b))
	return c
}

type joined struct {
	io.Reader
	io.Closer
}

func (s *pictureShield) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.Method != http.MethodPost || !strings.HasSuffix(r.URL.Path, "/chat/completions") || r.Body == nil || r.Body == http.NoBody {
		return s.base.RoundTrip(r)
	}
	body, err := io.ReadAll(r.Body)
	_ = r.Body.Close()
	if err != nil {
		return nil, err
	}
	resp, err := s.base.RoundTrip(withBody(r, body))
	if err != nil || resp.StatusCode != http.StatusBadRequest || !bytes.Contains(body, []byte(`"image_url"`)) {
		return resp, err
	}
	first, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	if !pictureRefusal(first) {
		if r2, err2, took := s.cutForWindow(r, body, first, resp); took {
			return r2, err2
		}
		resp.Body = joined{io.MultiReader(bytes.NewReader(first), resp.Body), resp.Body}
		return resp, nil
	}
	_ = resp.Body.Close()
	req, derr := decodeJSON(body)
	if derr != nil {
		resp.Body = io.NopCloser(bytes.NewReader(first))
		return resp, nil
	}
	held := len(pictureParts(req))
	last, note := first, pictureRefusedNote(refusalText(first))
	for _, keep := range pictureLadder(held) {
		keepNewestPictures(req, keep, note)
		nb, _ := json.Marshal(req)
		s.stats.count("picture_retry")
		resp, err = s.base.RoundTrip(withBody(r, nb))
		if err != nil {
			return nil, err
		}
		if resp.StatusCode != http.StatusBadRequest {
			s.stats.event("", "pictures_refused_then_fewer", fmt.Sprintf("the engine refused a request with %d picture(s) (%s); it took the same chat with the newest %d", held, shorten(string(first), 140), keep))
			resp.Header.Set("X-Starlight-Pictures", fmt.Sprintf("kept %d of %d", keep, held))
			return resp, nil
		}
		last, _ = io.ReadAll(io.LimitReader(resp.Body, 1<<16))
		if !pictureRefusal(last) {
			resp.Body = joined{io.MultiReader(bytes.NewReader(last), resp.Body), resp.Body}
			return resp, nil
		}
		_ = resp.Body.Close()
	}
	s.stats.count("picture_refused_all")
	resp.Body = io.NopCloser(bytes.NewReader(last))
	return resp, nil
}

func (s *pictureShield) cutForWindow(r *http.Request, body, first []byte, resp *http.Response) (*http.Response, error, bool) {
	req, derr := decodeJSON(body)
	if derr != nil || s.cfg == nil {
		return nil, nil, false
	}
	n, w, ok := windowRefusal(first, req)
	if !ok {
		return nil, nil, false
	}
	lim := pictureLimitsFor(s.cfg())
	if lim.Total <= 0 {
		return nil, nil, false
	}
	parts := pictureParts(req)
	held := len(parts)
	cut := windowCut(pictureCosts(parts, lim.Each), n, w, lim.windowStep(w))
	if cut == 0 {
		return nil, nil, false
	}
	_ = resp.Body.Close()
	for try := 0; ; try++ {
		for _, p := range parts[:cut] {
			leaveOut(p, pictureLeftOutWindow)
		}
		nb, _ := json.Marshal(req)
		s.stats.count("picture_window_cut")
		rr, err := s.base.RoundTrip(withBody(r, nb))
		if err != nil {
			return nil, err, true
		}
		if rr.StatusCode != http.StatusBadRequest {
			kept := len(pictureParts(req))
			s.stats.event("", "pictures_left_out_for_window", fmt.Sprintf("the engine refused a request of %d prompt tokens with %d picture(s) for its window of %d; it took the same chat with the newest %d", n, held, w, kept))
			rr.Header.Set("X-Starlight-Pictures", fmt.Sprintf("kept %d of %d (the window)", kept, held))
			return rr, nil, true
		}
		next, _ := io.ReadAll(io.LimitReader(rr.Body, 1<<16))
		n2, w2, ok2 := windowRefusal(next, req)
		parts = pictureParts(req)
		if ok2 && try < 3 && len(parts) >= 2 {
			if cut = windowCut(pictureCosts(parts, lim.Each), n2, w2, lim.windowStep(w2)); cut > 0 {
				_ = rr.Body.Close()
				continue
			}
		}
		rr.Body = joined{io.MultiReader(bytes.NewReader(next), rr.Body), rr.Body}
		return rr, nil, true
	}
}

func shorten(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}

type urlCache struct {
	mu   sync.Mutex
	seed maphash.Seed
	m    map[uint64]string
	used int
	max  int
}

func newURLCache(max int) *urlCache {
	return &urlCache{seed: maphash.MakeSeed(), m: map[uint64]string{}, max: max}
}

func (c *urlCache) key(url string, budget int) uint64 {
	return maphash.String(c.seed, url) + uint64(budget)*0x9E3779B97F4A7C15
}

func (c *urlCache) get(k uint64) (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	v, ok := c.m[k]
	return v, ok
}

func (c *urlCache) put(k uint64, v string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if old, ok := c.m[k]; ok {
		c.used -= len(old)
	}
	for kk, vv := range c.m {
		if c.used+len(v) <= c.max {
			break
		}
		if kk != k {
			c.used -= len(vv)
			delete(c.m, kk)
		}
	}
	c.m[k] = v
	c.used += len(v)
}

var fitCache = newURLCache(256 << 20)
