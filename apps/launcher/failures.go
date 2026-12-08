package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	failKeep    = 500
	failFileMax = 64 << 20
	clipHead    = 6000
	clipTail    = 2000
)

type Failure struct {
	Seq       int64     `json:"seq"`
	Time      time.Time `json:"time"`
	ID        string    `json:"id"`
	Kind      string    `json:"kind"`
	Detail    string    `json:"detail"`
	Outcome   string    `json:"outcome"`
	Attempt   int       `json:"attempt"`
	Class     string    `json:"class"`
	Stream    bool      `json:"stream"`
	Model     string    `json:"model"`
	Finish    string    `json:"finish"`
	Tokens    obj       `json:"tokens,omitempty"`
	Params    obj       `json:"params,omitempty"`
	Content   string    `json:"content"`
	Reasoning string    `json:"reasoning"`
	ToolCalls string    `json:"tool_calls"`
	Clipped   bool      `json:"clipped,omitempty"`
	Sharp     bool      `json:"sharp,omitempty"`
	StepOff   bool      `json:"step_off,omitempty"`
	StepDown  bool      `json:"step_down,omitempty"`
	Asked     string    `json:"asked,omitempty"`
}

type failLog struct {
	mu     sync.Mutex
	path   string
	seq    int64
	recent []Failure
	all    map[string]int
	run    map[string]int
	start  time.Time
}

func newFailLog(dir string) *failLog {
	if dir == "" {
		return nil
	}
	_ = os.MkdirAll(dir, 0o755)
	fl := &failLog{path: filepath.Join(dir, "failures.jsonl"), all: map[string]int{}, run: map[string]int{}, start: time.Now()}
	f, err := os.Open(fl.path)
	if err != nil {
		return fl
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	for sc.Scan() {
		var x Failure
		if json.Unmarshal(sc.Bytes(), &x) != nil {
			continue
		}
		fl.all[x.Kind]++
		if x.Seq > fl.seq {
			fl.seq = x.Seq
		}
		fl.recent = append(fl.recent, x)
		if len(fl.recent) > 2*failKeep {
			fl.recent = append([]Failure(nil), fl.recent[len(fl.recent)-failKeep:]...)
		}
	}
	if len(fl.recent) > failKeep {
		fl.recent = fl.recent[len(fl.recent)-failKeep:]
	}
	return fl
}

func (fl *failLog) snapshot() []Failure {
	if fl == nil {
		return nil
	}
	fl.mu.Lock()
	defer fl.mu.Unlock()
	return append([]Failure(nil), fl.recent...)
}

func (fl *failLog) add(x Failure) {
	if fl == nil {
		return
	}
	fl.mu.Lock()
	defer fl.mu.Unlock()
	fl.seq++
	x.Seq = fl.seq
	fl.all[x.Kind]++
	fl.run[x.Kind]++
	fl.recent = append(fl.recent, x)
	if len(fl.recent) > failKeep {
		fl.recent = fl.recent[len(fl.recent)-failKeep:]
	}
	if st, err := os.Stat(fl.path); err == nil && st.Size() > failFileMax {
		_ = os.Rename(fl.path, fl.path+".1")
	}
	f, err := os.OpenFile(fl.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	b, _ := json.Marshal(x)
	_, _ = f.Write(append(b, '\n'))
}

func (fl *failLog) list(kind string, limit int) obj {
	if fl == nil {
		return obj{"records": []Failure{}, "counts_all": obj{}, "counts_run": obj{}}
	}
	if limit <= 0 || limit > failKeep {
		limit = 100
	}
	fl.mu.Lock()
	defer fl.mu.Unlock()
	out := make([]Failure, 0, limit)
	for i := len(fl.recent) - 1; i >= 0 && len(out) < limit; i-- {
		if kind == "" || fl.recent[i].Kind == kind {
			out = append(out, fl.recent[i])
		}
	}
	ca, cr := obj{}, obj{}
	for k, v := range fl.all {
		ca[k] = v
	}
	for k, v := range fl.run {
		cr[k] = v
	}
	return obj{"records": out, "counts_all": ca, "counts_run": cr, "since": fl.start, "file": fl.path}
}

func clipMiddle(s string) (string, bool) {
	if len(s) <= clipHead+clipTail+80 {
		return s, false
	}
	h, t := clipHead, len(s)-clipTail
	for h > 0 && !utf8.RuneStart(s[h]) {
		h--
	}
	for t < len(s) && !utf8.RuneStart(s[t]) {
		t++
	}
	return s[:h] + "\n\n[... " + strconv.Itoa(t-h) + " characters left out ...]\n\n" + s[t:], true
}

var failParamKeys = []string{"temperature", "top_p", "top_k", "min_p", "max_tokens", "max_completion_tokens", "seed", "repetition_penalty",
	"presence_penalty", "frequency_penalty", "enable_thinking", "reasoning_effort"}

func failParams(req obj) obj {
	p := obj{}
	for _, k := range failParamKeys {
		if v, ok := req[k]; ok {
			p[k] = v
		}
	}
	p["messages"] = len(asList(req["messages"]))
	if n := len(asList(req["tools"])); n > 0 {
		p["tools"] = n
	}
	return p
}

func (cc *chatCtx) fail(is *issue, comp, req obj, attempt int) {
	if cc.p.stats.fails == nil {
		return
	}
	f := &Failure{Time: time.Now(), ID: cc.id, Kind: is.kind, Detail: is.detail, Attempt: attempt, Class: cc.cls, Stream: cc.stream,
		Model: str(req["model"]), Finish: compFinish(comp), Params: failParams(req), Sharp: cc.sharp, StepDown: cc.stepped, StepOff: cc.steppedOff}
	var c1, c2, c3 bool
	f.Content, c1 = clipMiddle(compContent(comp))
	f.Reasoning, c2 = clipMiddle(compReasoning(comp))
	if calls := compToolCalls(comp); len(calls) > 0 {
		b, _ := json.Marshal(calls)
		f.ToolCalls, c3 = clipMiddle(string(b))
	}
	f.Clipped = c1 || c2 || c3
	if u := asObj(comp["usage"]); u != nil {
		f.Tokens = obj{}
		for _, k := range []string{"prompt_tokens", "completion_tokens"} {
			if v, ok := u[k]; ok {
				f.Tokens[k] = v
			}
		}
	}
	cc.fails = append(cc.fails, f)
	if attempt == 1 {
		captureFailedRequest(cc.id, is.kind, req)
	}
}

func (f *Failure) askedWords() string {
	if f.Asked == "" {
		return ""
	}
	return " " + f.Asked
}

func (cc *chatCtx) settle() {
	if cc.p.stats.fails == nil {
		return
	}
	for i, f := range cc.fails {
		later := false
		for _, g := range cc.fails[i+1:] {
			if g.Kind == f.Kind {
				later = true
				break
			}
		}
		switch {
		case later:
			f.Outcome = "asked again" + f.askedWords() + "; the next answer was bad too"
		case cc.ended == endedCancelled:
			f.Outcome = "not repaired: " + endedCancelled
		case cc.endedErr != "":
			f.Outcome = fmt.Sprintf("not repaired: %s; the reply was ended with an error so that the client asks again, not passed on as a finished answer", cc.endedErr)
		case cc.reaskWhy != "" && f.Kind == "loop":
			f.Outcome = fmt.Sprintf("not repaired: %s; the repeating part was cut off and the text before it was sent on", cc.reaskWhy)
		case cc.gaveUp[f.Kind] && f.Kind == "loop" && !strings.Contains(f.Detail, "tool call"):
			f.Outcome = fmt.Sprintf("not repaired: the re-asks are used up; the repeating part was cut off and the text before it was sent on (%d tries)", f.Attempt)
		case cc.gaveUp[f.Kind] && f.Kind == "toolmarkup" && cc.sentOnGone:
			f.Outcome = fmt.Sprintf("not repaired: the re-asks are used up, the answer was sent on as it was (%d tries); the broken tool-call text is left out of the chat's later requests", f.Attempt)
		case cc.gaveUp[f.Kind]:
			f.Outcome = fmt.Sprintf("not repaired: the re-asks are used up, the answer was sent on as it was (%d tries)", f.Attempt)
		case f.Kind == "engine_interrupted":
			f.Outcome = "the engine stopped answering; nothing to repair"
		case f.Kind == "engine_error":
			f.Outcome = "the engine's own error message was passed on as it was; nothing to repair"
		case cc.ended != "":
			f.Outcome = "not repaired: " + cc.ended
		default:
			f.Outcome = "repaired: asked again" + f.askedWords() + " and the next answer was good"
		}
		cc.p.stats.fails.add(*f)
	}
	cc.fails = nil
}

func (u *UI) failures(w http.ResponseWriter, r *http.Request) {
	if !u.hostOK(r) {
		writeErr(w, http.StatusForbidden, "the launcher only shows this to localhost", "host")
		return
	}
	n, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	jsonOut(w, u.stats.fails.list(r.URL.Query().Get("kind"), n))
}

func (u *UI) failuresFile(w http.ResponseWriter, r *http.Request) {
	if !u.hostOK(r) || u.stats.fails == nil {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Content-Disposition", `attachment; filename="starlight-failures.jsonl"`)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	http.ServeFile(w, r, u.stats.fails.path)
}
