package main

import (
	"crypto/sha256"
	"encoding/hex"
	"sync"
	"time"
)

const stepDownKeep = 45 * time.Minute

const stepDownEffort = "medium"

const (
	stepDownMinTokens = 30000
	stepOffMinTokens  = 100000
)

type stepDownTurn struct {
	users  int
	tokens int
	last   time.Time
}

type stepDowns struct {
	mu sync.Mutex
	m  map[string]*stepDownTurn
}

func stepDownKey(req obj) string {
	msgs := asList(req["messages"])
	if len(msgs) == 0 {
		return ""
	}
	h := sha256.New()
	for i := 0; i < len(msgs) && i < 2; i++ {
		m := asObj(msgs[i])
		h.Write([]byte(str(m["role"])))
		h.Write([]byte{0})
		switch c := m["content"].(type) {
		case string:
			h.Write([]byte(c))
		case []any:
			for _, part := range c {
				if po := asObj(part); str(po["type"]) == "text" {
					h.Write([]byte(str(po["text"])))
				}
			}
		}
		h.Write([]byte{1})
	}
	return hex.EncodeToString(h.Sum(nil)[:12])
}

func stepDownUsers(req obj) int {
	n := 0
	for _, m := range asList(req["messages"]) {
		if str(asObj(m)["role"]) == "user" {
			n++
		}
	}
	return n
}

func (s *stepDowns) arm(key string, users, tokens int, now time.Time) (began bool) {
	if key == "" {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.m == nil {
		s.m = map[string]*stepDownTurn{}
	}
	s.forget(now)
	cur, ok := s.m[key]
	if ok && cur.users == users {
		cur.last = now
		if tokens > cur.tokens {
			cur.tokens = tokens
		}
		return false
	}
	s.m[key] = &stepDownTurn{users: users, tokens: tokens, last: now}
	return true
}

func (s *stepDowns) active(key string, users int, now time.Time) bool {
	_, ok := s.activeSize(key, users, now)
	return ok
}

func (s *stepDowns) activeSize(key string, users int, now time.Time) (tokens int, ok bool) {
	if key == "" {
		return 0, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.forget(now)
	cur, found := s.m[key]
	if !found {
		return 0, false
	}
	if cur.users != users {
		delete(s.m, key)
		return 0, false
	}
	cur.last = now
	return cur.tokens, true
}

func (s *stepDowns) forget(now time.Time) {
	for k, v := range s.m {
		if now.Sub(v.last) >= stepDownKeep {
			delete(s.m, k)
		}
	}
}

func stepDownWanted(req obj) bool {
	if requestThinkingOff(req) {
		return false
	}
	switch effortOf(req) {
	case "", "xhigh", "low":
		return true
	}
	return false
}

func setEffort(req obj, e string) {
	req["reasoning_effort"] = e
	if kw := asObj(req["chat_template_kwargs"]); kw != nil {
		if _, has := kw["reasoning_effort"]; has {
			kw["reasoning_effort"] = e
		}
	}
}

func (cc *chatCtx) stepDownApply(req obj) bool {
	if !(cc.cfg.StepDown || cc.cfg.StepOff) || cc.family != "27b" || cc.cls == "summarize" {
		return false
	}
	tokens, ok := cc.p.stepdown.activeSize(cc.turnKey, cc.turnUsers, time.Now())
	if !ok {
		return false
	}
	switch cc.stepMode(tokens) {
	case "off":
		if requestThinkingOff(req) || effortOf(req) == "none" {
			return false
		}
		req["enable_thinking"] = false
		dropEffort(req)
		cc.steppedOff = true
		cc.p.stats.count("step_off_req")
		return true
	case "medium":
		if !stepDownWanted(req) {
			return false
		}
		setEffort(req, stepDownEffort)
		cc.stepped = true
		cc.p.stats.count("step_down_req")
		return true
	}
	return false
}

func (cc *chatCtx) stepMode(tokens int) string {
	switch {
	case cc.cfg.StepOff && tokens >= stepOffMinTokens:
		return "off"
	case cc.cfg.StepDown && tokens >= stepDownMinTokens:
		return "medium"
	}
	return ""
}

func (cc *chatCtx) stepDownArm(tokens int) {
	if !(cc.cfg.StepDown || cc.cfg.StepOff) || cc.family != "27b" || cc.cls == "summarize" {
		return
	}
	mode := cc.stepMode(tokens)
	if mode == "" {
		return
	}
	if cc.p.stepdown.arm(cc.turnKey, cc.turnUsers, tokens, time.Now()) {
		if mode == "off" {
			cc.p.stats.event(cc.id, "step_off", "a repair turned thinking off: the rest of this turn is asked with thinking off, so the engine keeps the chat it holds and no thinking is thrown away (until your next message)")
		} else {
			cc.p.stats.event(cc.id, "step_down", "a repair turned thinking off: the rest of this turn is asked at medium effort, so the engine keeps the chat it holds (until your next message)")
		}
	}
}
