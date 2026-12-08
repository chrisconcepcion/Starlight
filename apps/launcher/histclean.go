package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	taintMin  = 200
	taintKeep = 400
)

type taintEntry struct {
	kind  string
	n     int
	full  [32]byte
	exact bool
	head  string
	tail  string
	seen  bool
	key   [32]byte
	keep  string
}

type taintBook struct {
	mu    sync.Mutex
	byKey map[[32]byte][]*taintEntry
	order []*taintEntry
	path  string
}

func newTaintBook(dir string) *taintBook {
	b := &taintBook{byKey: map[[32]byte][]*taintEntry{}}
	if dir == "" {
		return b
	}
	_ = os.MkdirAll(dir, 0o755)
	b.path = filepath.Join(dir, "tainted.jsonl")
	b.load()
	return b
}

type taintLine struct {
	Time string `json:"time"`
	Kind string `json:"kind"`
	N    int    `json:"n"`
	Key  string `json:"key"`
	Full string `json:"full"`
	Keep string `json:"keep,omitempty"`
}

func (b *taintBook) load() {
	f, err := os.Open(b.path)
	if err != nil {
		return
	}
	var lines []taintLine
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<16), 1<<20)
	for sc.Scan() {
		var l taintLine
		if json.Unmarshal(sc.Bytes(), &l) == nil && l.N >= taintMin {
			lines = append(lines, l)
		}
	}
	f.Close()
	rewrite := len(lines) > 2*taintKeep
	if len(lines) > taintKeep {
		lines = lines[len(lines)-taintKeep:]
	}
	for _, l := range lines {
		k, e1 := hex.DecodeString(l.Key)
		h, e2 := hex.DecodeString(l.Full)
		if e1 != nil || e2 != nil || len(k) != 32 || len(h) != 32 {
			continue
		}
		e := &taintEntry{kind: l.Kind, n: l.N, exact: true, keep: l.Keep}
		copy(e.key[:], k)
		copy(e.full[:], h)
		b.insertLocked(e)
	}
	if rewrite {
		tmp := b.path + ".new"
		if g, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600); err == nil {
			for _, l := range lines {
				bs, _ := json.Marshal(l)
				_, _ = g.Write(append(bs, '\n'))
			}
			g.Close()
			_ = os.Rename(tmp, b.path)
		}
	}
}

func (b *taintBook) insertLocked(e *taintEntry) {
	for _, o := range b.byKey[e.key] {
		if o.kind == e.kind && o.n == e.n && o.exact == e.exact && o.full == e.full && o.head == e.head && o.tail == e.tail {
			if e.keep != "" {
				o.keep = e.keep
			}
			return
		}
	}
	b.byKey[e.key] = append(b.byKey[e.key], e)
	b.order = append(b.order, e)
	for len(b.order) > taintKeep {
		old := b.order[0]
		b.order = b.order[1:]
		list := b.byKey[old.key]
		for i, o := range list {
			if o == old {
				list = append(list[:i:i], list[i+1:]...)
				break
			}
		}
		if len(list) == 0 {
			delete(b.byKey, old.key)
		} else {
			b.byKey[old.key] = list
		}
	}
}

func trimmedKey(ns string) [32]byte { return sha256.Sum256([]byte(ns[:taintMin])) }

func (b *taintBook) add(kind, text string) { b.addKeep(kind, text, "") }

func (b *taintBook) addKeep(kind, text, keep string) {
	if b == nil {
		return
	}
	ns := strings.TrimSpace(text)
	if len(ns) < taintMin {
		return
	}
	e := &taintEntry{kind: kind, n: len(ns), full: sha256.Sum256([]byte(ns)), exact: true, key: trimmedKey(ns), keep: keep}
	b.mu.Lock()
	b.insertLocked(e)
	path := b.path
	b.mu.Unlock()
	if path == "" {
		return
	}
	if f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600); err == nil {
		bs, _ := json.Marshal(taintLine{Time: time.Now().Format(time.RFC3339), Kind: kind, N: e.n, Key: hex.EncodeToString(e.key[:]), Full: hex.EncodeToString(e.full[:]), Keep: keep})
		_, _ = f.Write(append(bs, '\n'))
		f.Close()
	}
}

var clipMarkRe = regexp.MustCompile(`\n\n\[\.\.\. (\d+) characters left out \.\.\.\]\n\n`)

func (b *taintBook) addRecorded(kind, rec string) {
	if b == nil {
		return
	}
	loc := clipMarkRe.FindStringSubmatchIndex(rec)
	if loc == nil {
		b.mu.Lock()
		defer b.mu.Unlock()
		ns := strings.TrimSpace(rec)
		if len(ns) >= taintMin {
			b.insertLocked(&taintEntry{kind: kind, n: len(ns), full: sha256.Sum256([]byte(ns)), exact: true, key: trimmedKey(ns)})
		}
		return
	}
	omitted, _ := strconv.Atoi(rec[loc[2]:loc[3]])
	head := strings.TrimLeft(rec[:loc[0]], " \t\r\n")
	tail := strings.TrimRight(rec[loc[1]:], " \t\r\n")
	if len(head) < taintMin || omitted <= 0 || len(tail) == 0 {
		return
	}
	e := &taintEntry{kind: kind, n: len(head) + omitted + len(tail), head: head, tail: tail, key: trimmedKey(head)}
	b.mu.Lock()
	b.insertLocked(e)
	b.mu.Unlock()
}

func (b *taintBook) fromFailures(recs []Failure) int {
	n := 0
	for _, f := range recs {
		if !f.Stream || f.Attempt != 1 || f.Kind == "loop" || f.Class == "summarize" || f.Kind == "engine_interrupted" || f.Kind == "engine_error" {
			continue
		}
		if !strings.HasPrefix(f.Outcome, "repaired") && !strings.HasPrefix(f.Outcome, "asked again") {
			continue
		}
		if len(strings.TrimSpace(f.Reasoning)) >= taintMin {
			b.addRecorded("reasoning", f.Reasoning)
			n++
		}
		if len(strings.TrimSpace(f.Content)) >= taintMin {
			b.addRecorded("content", f.Content)
			n++
		}
	}
	return n
}

func (b *taintBook) strip(kind, s string) (rest string, cut int, e *taintEntry) {
	ns := strings.TrimSpace(s)
	if len(ns) < taintMin {
		return s, 0, nil
	}
	key := trimmedKey(ns)
	b.mu.Lock()
	cands := append([]*taintEntry(nil), b.byKey[key]...)
	b.mu.Unlock()
	for _, c := range cands {
		if c.kind != kind || len(ns) < c.n {
			continue
		}
		if c.exact {
			if sha256.Sum256([]byte(ns[:c.n])) != c.full {
				continue
			}
		} else if ns[:len(c.head)] != c.head || ns[c.n-len(c.tail):c.n] != c.tail {
			continue
		}
		return strings.TrimSpace(ns[c.n:]), c.n, c
	}
	return s, 0, nil
}

func (b *taintBook) clean(req obj) (messages, bytesCut int, fresh []*taintEntry) {
	if b == nil {
		return
	}
	first := func(e *taintEntry) {
		b.mu.Lock()
		if !e.seen {
			e.seen = true
			fresh = append(fresh, e)
		}
		b.mu.Unlock()
	}
	list := asList(req["messages"])
	kept := make([]any, 0, len(list))
	for _, m := range list {
		mo := asObj(m)
		if mo == nil || str(mo["role"]) != "assistant" {
			kept = append(kept, m)
			continue
		}
		changed := false
		for _, field := range []string{"reasoning_content", "reasoning", "reasoning_text"} {
			s, ok := mo[field].(string)
			if !ok || s == "" {
				continue
			}
			for {
				rest, n, e := b.strip("reasoning", s)
				if n == 0 {
					break
				}
				replaced := e != nil && e.keep != ""
				if replaced {
					if rest != "" {
						rest = e.keep + "\n\n" + rest
					} else {
						rest = e.keep
					}
					n -= min(n, len(e.keep))
				}
				if rest == "" {
					delete(mo, field)
				} else {
					mo[field] = rest
				}
				bytesCut += n
				changed = true
				first(e)
				if replaced || rest == "" {
					break
				}
				s = rest
			}
		}
		switch c := mo["content"].(type) {
		case string:
			for {
				rest, n, e := b.strip("content", c)
				if n == 0 {
					break
				}
				mo["content"] = rest
				bytesCut += n
				changed = true
				first(e)
				c = rest
			}
		case []any:
			for _, part := range c {
				po := asObj(part)
				if po == nil || (str(po["type"]) != "text" && po["type"] != nil) {
					continue
				}
				if s, ok := po["text"].(string); ok && s != "" {
					for {
						rest, n, e := b.strip("content", s)
						if n == 0 {
							break
						}
						po["text"] = rest
						bytesCut += n
						changed = true
						first(e)
						s = rest
					}
					break
				}
			}
		}
		if changed {
			messages++
			if emptiedAssistant(mo) {
				continue
			}
		}
		kept = append(kept, m)
	}
	if len(kept) != len(list) {
		req["messages"] = kept
	}
	return
}

func emptiedAssistant(mo obj) bool {
	if len(asList(mo["tool_calls"])) > 0 || mo["function_call"] != nil {
		return false
	}
	for _, f := range []string{"reasoning_content", "reasoning", "reasoning_text"} {
		if s, ok := mo[f].(string); ok && !blank(s) {
			return false
		}
	}
	switch c := mo["content"].(type) {
	case nil:
		return true
	case string:
		return blank(c)
	case []any:
		for _, part := range c {
			po := asObj(part)
			if po == nil || (str(po["type"]) != "text" && po["type"] != nil) || !blank(str(po["text"])) {
				return false
			}
		}
		return true
	}
	return false
}

func (cc *chatCtx) leaveOutSentOn(comp obj, ch string) {
	tb := cc.p.stats.taints
	var kind, text string
	switch ch {
	case "answer":
		kind, text = "content", compContent(comp)
	case "thinking":
		kind, text = "reasoning", compReasoning(comp)
	default:
		return
	}
	tb.add(kind, text)
	if cc.cfg.HistoryClean && len(strings.TrimSpace(text)) >= taintMin {
		cc.sentOnGone = true
		cc.p.stats.count("sent_on_toolmarkup_left_out")
	}
}

func (cc *chatCtx) leaveOut(st *streamState, hold bool, keep string) {
	if hold {
		return
	}
	tb := cc.p.stats.taints
	for _, name := range []string{"reasoning", "content"} {
		c := st.chans[name]
		n := c.sent
		if n > len(c.det.text) {
			n = len(c.det.text)
		}
		if name == "reasoning" && keep != "" {
			tb.addKeep(name, string(c.det.text[:n]), keep)
			continue
		}
		tb.add(name, string(c.det.text[:n]))
	}
}

func (cc *chatCtx) cleanHistory(req obj) {
	msgs, n, fresh := cc.p.stats.taints.clean(req)
	if msgs == 0 {
		return
	}
	cc.p.stats.count("history_cleaned_requests")
	cc.p.stats.add("history_cleaned_bytes", n)
	for _, e := range fresh {
		if e.keep != "" {
			cc.p.stats.event(cc.id, "history_cleaned", "the thinking of a reply that was cut and continued (about "+strconv.Itoa(e.n)+" characters) goes back to the engine as the model last saw it: its last stretch ("+strconv.Itoa(len(e.keep))+" characters, with the sentence that closed it), so it keeps its plan; the rest is left out of this chat on its way to the engine (your tool still shows all of it)")
			continue
		}
		cc.p.stats.event(cc.id, "history_cleaned", "about "+strconv.Itoa(e.n)+" characters of the "+map[string]string{"reasoning": "thinking", "content": "text"}[e.kind]+" of a reply that was asked again are left out of this chat on its way to the engine (your tool still shows them): they were not part of the answer that went on")
	}
}

const tinyAskTokens = 8

func (cc *chatCtx) tinyAsk(req, comp obj) bool { return tinyAskOf(req, comp) }

func tinyAskOf(req, comp obj) bool {
	lim := 0
	for _, k := range []string{"max_completion_tokens", "max_tokens"} {
		if v, ok := intOf(req[k]); ok && v > 0 && (lim == 0 || v < lim) {
			lim = v
		}
	}
	return lim > 0 && lim <= tinyAskTokens && promptTokens(req, comp) >= keepStartTokens
}
