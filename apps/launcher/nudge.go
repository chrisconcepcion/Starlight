package main

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const nudgeDefaultText = "make sure we have our checklist in order before continuing"

func nudgeEvery() int {
	n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("STARLIGHT_NUDGE_EVERY")))
	if err != nil || n < 1 {
		return 0
	}
	return n
}

func nudgeAfterThink() int {
	n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("STARLIGHT_NUDGE_AFTER_THINK")))
	if err != nil || n < 1 {
		return 0
	}
	return n
}

func nudgeText() string {
	if e := strings.TrimSpace(os.Getenv("STARLIGHT_NUDGE_TEXT")); e != "" {
		return e
	}
	return nudgeDefaultText
}

func agentTurns(msgs []any) int {
	n := 0
	for i := len(msgs) - 1; i >= 0; i-- {
		switch str(asObj(msgs[i])["role"]) {
		case "user":
			return n
		case "assistant":
			n++
		}
	}
	return n
}

func lastTurnThinking(msgs []any) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		switch m := asObj(msgs[i]); str(m["role"]) {
		case "user":
			return 0
		case "assistant":
			return utf8.RuneCountInString(thoughtOf(m))
		}
	}
	return 0
}

func nudgeDue(req obj, msgs []any, every, after int) bool {
	if (every < 1 && after < 1) || len(asList(req["tools"])) == 0 || len(msgs) == 0 || str(asObj(msgs[len(msgs)-1])["role"]) != "tool" {
		return false
	}
	n := agentTurns(msgs)
	if n > 0 && every > 0 && n%every == 0 {
		return true
	}
	return n > 0 && after > 0 && lastTurnThinking(msgs) >= after
}

func msgPrint(m obj) string {
	h := sha256.New()
	put := func(s string, sep byte) { h.Write([]byte(s)); h.Write([]byte{sep}) }
	put(str(m["role"]), 0)
	switch c := m["content"].(type) {
	case string:
		put(c, 1)
	case []any:
		for _, part := range c {
			if po := asObj(part); str(po["type"]) == "text" {
				put(str(po["text"]), 1)
			}
		}
	}
	put(str(m["tool_call_id"]), 2)
	for _, tc := range asList(m["tool_calls"]) {
		o := asObj(tc)
		f := asObj(o["function"])
		put(str(o["id"]), 3)
		put(str(f["name"]), 3)
		put(str(f["arguments"]), 3)
	}
	return hex.EncodeToString(h.Sum(nil)[:12])
}

type nudgeSent struct {
	at   int
	prev string
	text string
}

type nudgeChat struct {
	list []nudgeSent
	last time.Time
}

type nudgeMemo struct {
	mu sync.Mutex
	m  map[string]*nudgeChat
}

const (
	nudgeChatsKept = 64
	nudgeChatAge   = 12 * time.Hour
)

func (n *nudgeMemo) forget(now time.Time) {
	for k, c := range n.m {
		if now.Sub(c.last) > nudgeChatAge {
			delete(n.m, k)
		}
	}
	for len(n.m) > nudgeChatsKept {
		oldK, oldT := "", now
		for k, c := range n.m {
			if oldK == "" || c.last.Before(oldT) {
				oldK, oldT = k, c.last
			}
		}
		delete(n.m, oldK)
	}
}

func (n *nudgeMemo) apply(req obj, every, after int, text string, now time.Time) (changed, added bool) {
	if every < 1 && after < 1 {
		return false, false
	}
	msgs := asList(req["messages"])
	key := stepDownKey(req)
	if key == "" || len(msgs) < 2 {
		return false, false
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.m == nil {
		n.m = map[string]*nudgeChat{}
	}
	n.forget(now)
	ch := n.m[key]
	due := nudgeDue(req, msgs, every, after)
	if ch == nil {
		if !due {
			return false, false
		}
		ch = &nudgeChat{}
		n.m[key] = ch
	}
	ch.last = now
	keep := 0
	for _, s := range ch.list {
		if s.at < 1 || s.at > len(msgs) || msgPrint(asObj(msgs[s.at-1])) != s.prev {
			break
		}
		keep++
	}
	ch.list = ch.list[:keep]
	if due && (keep == 0 || ch.list[keep-1].at != len(msgs)) {
		ch.list = append(ch.list, nudgeSent{at: len(msgs), prev: msgPrint(asObj(msgs[len(msgs)-1])), text: text})
		added = true
	}
	if len(ch.list) == 0 {
		return false, false
	}
	out := make([]any, 0, len(msgs)+len(ch.list))
	j := 0
	for i, m := range msgs {
		out = append(out, m)
		for j < len(ch.list) && ch.list[j].at == i+1 {
			out = append(out, obj{"role": "user", "content": ch.list[j].text})
			j++
		}
	}
	req["messages"] = out
	return true, added
}
