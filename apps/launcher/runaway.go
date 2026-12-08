package main

import (
	"errors"
	"strings"
)

const runawayCharsPerToken = 4.0

var errRunaway = errors.New("thinking went past the cap")

func (c RepairCfg) runawayChars() int {
	if c.RunawayTokens <= 0 || !c.ThinkingOnly {
		return 0
	}
	return int(float64(c.RunawayTokens) * runawayCharsPerToken)
}

const (
	loopEchoStart = "\n\n[Your earlier reasoning about this request got stuck repeating itself."
	loopEchoMid   = " Your reasoning so far, which may be incomplete:\n"
	loopEchoEnd   = "\n]"
)

const (
	loopNotePlain = "Your last replies repeated the same sentences over and over, so they were thrown away. Do not repeat or re-check anything you have already said. Give a short, direct answer instead."
	loopNoteTools = "Your last replies repeated the same sentences over and over, so they were thrown away. Do not repeat or re-check anything you have already said. Take the next concrete step instead: call a tool, or give a short final answer."
)

func loopNoteFor(r obj) string {
	if len(asList(r["tools"])) > 0 {
		return loopNoteTools
	}
	return loopNotePlain
}

func dropLoopEcho(r obj) bool {
	msgs := asList(r["messages"])
	i := lastUserIndex(msgs)
	if i < 0 {
		return false
	}
	um := asObj(msgs[i])
	cut := func(s string) (string, bool) {
		a := strings.LastIndex(s, loopEchoStart)
		if a < 0 {
			return s, false
		}
		m := strings.Index(s[a:], loopEchoMid)
		if m < 0 || !strings.HasSuffix(s, loopEchoEnd) {
			return s, false
		}
		return s[:a+m] + "]", true
	}
	switch c := um["content"].(type) {
	case string:
		if s, ok := cut(c); ok {
			um["content"] = s
			return true
		}
	case []any:
		for k := len(c) - 1; k >= 0; k-- {
			po := asObj(c[k])
			if po == nil {
				continue
			}
			if t, ok := po["text"].(string); ok {
				if s, ok := cut(t); ok {
					po["text"] = s
					return true
				}
			}
		}
	}
	return false
}

func endsWithLoopNote(r obj) bool {
	msgs := asList(r["messages"])
	if len(msgs) == 0 {
		return false
	}
	m := asObj(msgs[len(msgs)-1])
	c := str(m["content"])
	return str(m["role"]) == "user" && (c == loopNotePlain || c == loopNoteTools)
}
