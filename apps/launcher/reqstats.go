package main

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	reqKeep      = 200
	reqFirstRead = 8 << 20
	reqSummaryN  = 20
)

type reqRec struct {
	Seq     int      `json:"seq"`
	Time    string   `json:"time"`
	Session string   `json:"session"`
	Source  string   `json:"source"`
	ID      string   `json:"id"`
	Who     string   `json:"who,omitempty"`
	Finish  string   `json:"finish,omitempty"`
	Prompt  int      `json:"prompt"`
	Cached  int      `json:"cached"`
	Gen     int      `json:"gen"`
	TTFTms  *float64 `json:"ttft_ms"`
	Prefill *float64 `json:"prefill_tps"`
	Decode  *float64 `json:"decode_tps"`
	WallS   *float64 `json:"wall_s"`
	Spec    string   `json:"spec,omitempty"`
	PerRnd  *float64 `json:"tok_per_round"`
	Accept  *float64 `json:"accept_pct"`
}

func fptr(v float64) *float64 { return &v }

var reqDoneRe = regexp.MustCompile(`\[req (\d+)\] done(?: key=(.*?))? finish=(\S+)(?: tool_calls=\d+)? prompt=(\d+) gen=(\d+) cache=(\d+)(?: reuse=\S+)? ttft=(\d+)ms prefill=(\S+) decode=(\S+) wall=([0-9.]+)s speculative=(.*)$`)
var reqStampRe = regexp.MustCompile(`^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)\]`)

func rateOf(s string) *float64 {
	s = strings.TrimSuffix(s, "tok/s")
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return nil
	}
	return fptr(v)
}

func parseDoneLine(line string) (reqRec, bool) {
	m := reqDoneRe.FindStringSubmatch(line)
	if m == nil {
		return reqRec{}, false
	}
	var r reqRec
	r.Source, r.ID, r.Who, r.Finish = "log", "req "+m[1], m[2], m[3]
	r.Prompt, _ = strconv.Atoi(m[4])
	r.Gen, _ = strconv.Atoi(m[5])
	r.Cached, _ = strconv.Atoi(m[6])
	if v, err := strconv.ParseFloat(m[7], 64); err == nil {
		r.TTFTms = fptr(v)
	}
	r.Prefill, r.Decode = rateOf(m[8]), rateOf(m[9])
	if v, err := strconv.ParseFloat(m[10], 64); err == nil {
		r.WallS = fptr(v)
	}
	f := strings.Fields(m[11])
	if len(f) > 0 && f[0] != "off" {
		r.Spec = f[0]
		for _, x := range f[1:] {
			switch {
			case strings.HasSuffix(x, "tok/round"):
				if v, err := strconv.ParseFloat(strings.TrimSuffix(x, "tok/round"), 64); err == nil {
					r.PerRnd = fptr(v)
				}
			case strings.HasPrefix(x, "(") && strings.HasSuffix(x, "%)"):
				if v, err := strconv.ParseFloat(strings.TrimSuffix(strings.TrimPrefix(x, "("), "%)"), 64); err == nil {
					r.Accept = fptr(v)
				}
			}
		}
	}
	if s := reqStampRe.FindStringSubmatch(line); s != nil {
		layout := "2006-01-02 15:04:05"
		if strings.Contains(s[1], ".") {
			layout = "2006-01-02 15:04:05.000"
		}
		if t, err := time.ParseInLocation(layout, s[1], time.Local); err == nil {
			r.Time = t.Format(time.RFC3339)
		}
	}
	return r, true
}

func answerRec(usage obj, who string, at time.Time) (reqRec, bool) {
	x := asObj(usage["x_starlight"])
	if x == nil {
		return reqRec{}, false
	}
	var r reqRec
	r.Source, r.Session, r.Who, r.Time = "answer", "answers", who, at.Format(time.RFC3339)
	r.Prompt, _ = intOf(usage["prompt_tokens"])
	r.Gen, _ = intOf(usage["completion_tokens"])
	if d := asObj(usage["prompt_tokens_details"]); d != nil {
		r.Cached, _ = intOf(d["cached_tokens"])
	}
	num := func(k string) (float64, bool) {
		switch v := x[k].(type) {
		case float64:
			return v, true
		case json.Number:
			f, err := v.Float64()
			return f, err == nil
		}
		return 0, false
	}
	pre, hasPre := num("prefill_ms")
	if hasPre {
		r.TTFTms = fptr(pre)
		if computed := r.Prompt - r.Cached; pre > 0 && computed > 0 {
			r.Prefill = fptr(float64(computed) / (pre / 1000))
		}
	}
	if v, ok := num("decode_tok_s"); ok && v > 0 {
		r.Decode = fptr(v)
	}
	if dec, ok := num("decode_ms"); ok && hasPre {
		r.WallS = fptr((pre + dec) / 1000)
	}
	if prop, ok := num("spec_proposed"); ok && prop > 0 {
		r.Spec = "mtp"
		if acc, ok := num("spec_accepted"); ok {
			r.Accept = fptr(100 * acc / prop)
		}
	}
	return r, true
}

type reqTail struct {
	mu     sync.Mutex
	dir    string
	path   string
	off    int64
	carry  string
	fi     os.FileInfo
	file   *os.File
	closed bool
	recs   []reqRec
	seq    int
}

func newReqTail(dir string) *reqTail { return &reqTail{dir: dir} }

func (t *reqTail) close() {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.closed = true
	if t.file != nil {
		_ = t.file.Close()
		t.file = nil
	}
	t.fi = nil
}

func (t *reqTail) addLocked(r reqRec) {
	t.seq++
	r.Seq = t.seq
	t.recs = append(t.recs, r)
	if len(t.recs) > reqKeep {
		t.recs = append([]reqRec{}, t.recs[len(t.recs)-reqKeep:]...)
	}
}

func (t *reqTail) answer(usage obj, who string) {
	if t == nil || usage == nil {
		return
	}
	r, ok := answerRec(usage, who, time.Now())
	if !ok {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return
	}
	r.ID = "answer " + strconv.Itoa(t.seq+1)
	t.addLocked(r)
}

func newestEngineLog(dir string) string {
	list, _ := filepath.Glob(filepath.Join(dir, "engine-*.log"))
	if len(list) == 0 {
		return ""
	}
	sort.Strings(list)
	return list[len(list)-1]
}

func (t *reqTail) poll() {
	if t == nil || t.dir == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return
	}
	p := newestEngineLog(t.dir)
	if p == "" {
		return
	}
	if p != t.path {
		t.path, t.off, t.carry = p, 0, ""
	}
	f, err := os.Open(p)
	if err != nil {
		return
	}
	fi, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return
	}
	if !keepReqLogOpen() {
		defer f.Close()
	}
	size := fi.Size()
	if size < t.off || (t.fi != nil && !os.SameFile(t.fi, fi)) {
		t.off, t.carry = 0, ""
	}
	previous := t.file
	t.file, t.fi = nil, fi
	if keepReqLogOpen() {
		t.file = f
	}
	if previous != nil {
		_ = previous.Close()
	}
	skipFirst := false
	if t.off == 0 && size > reqFirstRead {
		t.off, skipFirst = size-reqFirstRead, true
	}
	if size == t.off {
		return
	}
	if _, err := f.Seek(t.off, io.SeekStart); err != nil {
		return
	}
	b, err := io.ReadAll(io.LimitReader(f, size-t.off))
	if err != nil {
		return
	}
	t.off += int64(len(b))
	text := t.carry + string(b)
	lines := strings.Split(text, "\n")
	t.carry = lines[len(lines)-1]
	lines = lines[:len(lines)-1]
	if skipFirst && len(lines) > 0 {
		lines = lines[1:]
	}
	session := strings.TrimSuffix(filepath.Base(p), ".log")
	for _, ln := range lines {
		if r, ok := parseDoneLine(ln); ok {
			r.Session = session
			t.addLocked(r)
		}
	}
}

type reqView struct {
	Items   []reqRec `json:"items"`
	Last    int      `json:"last"`
	Summary obj      `json:"summary"`
}

func (t *reqTail) view(since int) reqView {
	v := reqView{Items: []reqRec{}, Summary: obj{"n": 0}}
	if t == nil {
		return v
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	v.Last = t.seq
	for _, r := range t.recs {
		if r.Seq > since {
			v.Items = append(v.Items, r)
		}
	}
	last := t.recs
	if len(last) > reqSummaryN {
		last = last[len(last)-reqSummaryN:]
	}
	v.Summary = summarizeReqs(last)
	return v
}

func medianPtr(xs []float64) *float64 {
	if len(xs) == 0 {
		return nil
	}
	s := append([]float64{}, xs...)
	sort.Float64s(s)
	m := s[len(s)/2]
	if len(s)%2 == 0 {
		m = (s[len(s)/2-1] + s[len(s)/2]) / 2
	}
	return &m
}

func summarizeReqs(recs []reqRec) obj {
	var dec, ttft, acc []float64
	for _, r := range recs {
		if r.Decode != nil {
			dec = append(dec, *r.Decode)
		}
		if r.TTFTms != nil {
			ttft = append(ttft, *r.TTFTms)
		}
		if r.Accept != nil {
			acc = append(acc, *r.Accept)
		}
	}
	o := obj{"n": len(recs), "decode_tps_median": medianPtr(dec), "ttft_ms_median": medianPtr(ttft)}
	if len(acc) > 0 {
		var s float64
		for _, a := range acc {
			s += a
		}
		o["accept_pct_mean"] = s / float64(len(acc))
		o["accept_n"] = len(acc)
	}
	return o
}

func (u *UI) requests(w http.ResponseWriter, r *http.Request) {
	if !u.hostOK(r) {
		writeErr(w, http.StatusForbidden, "the launcher only shows this to localhost", "host")
		return
	}
	since, _ := strconv.Atoi(r.URL.Query().Get("since"))
	u.stats.reqs.poll()
	jsonOut(w, u.stats.reqs.view(since))
}
