package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

var thinkFields = []string{"reasoning_content", "reasoning", "reasoning_text"}

const thinkKeepDefault = 2

func thinkTrimChars() int {
	n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("STARLIGHT_THINK_TRIM_CHARS")))
	if err != nil || n < 1 {
		return 0
	}
	return n
}

func thinkKeep() int {
	n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("STARLIGHT_THINK_KEEP")))
	if err != nil || n < 0 {
		return thinkKeepDefault
	}
	return n
}

func thoughtOf(m obj) string {
	best := ""
	for _, f := range thinkFields {
		if s := str(m[f]); len(s) > len(best) {
			best = s
		}
	}
	return best
}

func hasWords(m obj) bool {
	if len(asList(m["tool_calls"])) > 0 {
		return true
	}
	switch c := m["content"].(type) {
	case string:
		return strings.TrimSpace(c) != ""
	case []any:
		for _, part := range c {
			if po := asObj(part); str(po["type"]) != "text" || strings.TrimSpace(str(po["text"])) != "" {
				return true
			}
		}
	}
	return false
}

type thinkCut struct {
	at   int
	prev string
	last time.Time
}

type thinkTrimMemo struct {
	mu sync.Mutex
	m  map[string]*thinkCut
}

const (
	thinkChatsKept = 64
	thinkChatAge   = 12 * time.Hour
)

func (t *thinkTrimMemo) forget(now time.Time) {
	for k, c := range t.m {
		if now.Sub(c.last) > thinkChatAge {
			delete(t.m, k)
		}
	}
	for len(t.m) > thinkChatsKept {
		oldK, oldT := "", now
		for k, c := range t.m {
			if oldK == "" || c.last.Before(oldT) {
				oldK, oldT = k, c.last
			}
		}
		delete(t.m, oldK)
	}
}

func (t *thinkTrimMemo) apply(req obj, trigger, keep int, now time.Time) (changed bool, newlyCut, at int) {
	if trigger < 1 || len(asList(req["tools"])) == 0 {
		return false, 0, 0
	}
	msgs := asList(req["messages"])
	key := stepDownKey(req)
	if key == "" || len(msgs) < 3 {
		return false, 0, 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.m == nil {
		t.m = map[string]*thinkCut{}
	}
	t.forget(now)
	cut := 0
	if c := t.m[key]; c != nil {
		if c.at >= 1 && c.at <= len(msgs) && msgPrint(asObj(msgs[c.at-1])) == c.prev {
			cut = c.at
		} else {
			delete(t.m, key)
		}
	}
	kept := 0
	var turns []int
	for i := cut; i < len(msgs); i++ {
		m := asObj(msgs[i])
		if str(m["role"]) != "assistant" {
			continue
		}
		turns = append(turns, i)
		kept += len(thoughtOf(m))
	}
	if kept >= trigger && len(turns) > keep {
		newCut := len(msgs)
		if keep > 0 {
			newCut = turns[len(turns)-keep]
		}
		if newCut > cut {
			for i := cut; i < newCut; i++ {
				if m := asObj(msgs[i]); str(m["role"]) == "assistant" && hasWords(m) {
					newlyCut += len(thoughtOf(m))
				}
			}
			cut = newCut
		}
	}
	if cut == 0 {
		return false, 0, 0
	}
	for i := 0; i < cut && i < len(msgs); i++ {
		m := asObj(msgs[i])
		if str(m["role"]) != "assistant" || !hasWords(m) {
			continue
		}
		for _, f := range thinkFields {
			if _, ok := m[f]; ok {
				delete(m, f)
				changed = true
			}
		}
	}
	t.m[key] = &thinkCut{at: cut, prev: msgPrint(asObj(msgs[cut-1])), last: now}
	return changed, newlyCut, cut
}

func thinkTrimNote(chars, at, trigger, keep int) string {
	return fmt.Sprintf("about %d characters of thinking from the first %d messages of this chat are left out on its way to the engine (the chat held %d characters of thinking); the newest %d turns keep theirs (your tool still shows every thought)", chars, at, trigger, keep)
}
