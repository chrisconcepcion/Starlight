package main

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

var promptTooLongRe = regexp.MustCompile(`prepared prompt has (\d+) tokens, exceeding (?:Engine|TPEngine) [A-Za-z_ ]*?(\d+)`)

var promptTooLongFlashRe = regexp.MustCompile(`maximum context length is (\d+) tokens\. However, your messages resulted in (\d+) tokens`)

func parsePromptTooLong(body []byte) (n, l int, ok bool) {
	if mm := promptTooLongRe.FindSubmatch(body); mm != nil {
		fmt.Sscan(string(mm[1]), &n)
		fmt.Sscan(string(mm[2]), &l)
	} else if mm := promptTooLongFlashRe.FindSubmatch(body); mm != nil {
		fmt.Sscan(string(mm[2]), &n)
		fmt.Sscan(string(mm[1]), &l)
	}
	return n, l, n > 0 && l > 0
}

func outputRoom(req obj) int {
	_, v, has := maxTokensOf(req)
	switch {
	case !has || v > 8192:
		return 8192
	case v < 2048:
		return 2048
	}
	return v
}

func promptChars(req obj) int {
	n := 0
	for _, m := range asList(req["messages"]) {
		switch c := asObj(m)["content"].(type) {
		case string:
			n += len([]rune(c))
		case []any:
			for _, p := range c {
				n += len([]rune(str(asObj(p)["text"])))
			}
		}
	}
	return n
}

func promptTokensOf(comp obj) int {
	n, _ := intOf(asObj(comp["usage"])["prompt_tokens"])
	return n
}

const convOpen, convClose = "<conversation>", "</conversation>"

func shrinkConversation(req obj, cutChars int) bool {
	if cutChars <= 0 {
		return false
	}
	msgs := asList(req["messages"])
	for i := len(msgs) - 1; i >= 0; i-- {
		m := asObj(msgs[i])
		if str(m["role"]) != "user" {
			continue
		}
		switch c := m["content"].(type) {
		case string:
			if out, ok := shrinkIn(c, cutChars); ok {
				m["content"] = out
				return true
			}
		case []any:
			for _, part := range c {
				po := asObj(part)
				if out, ok := shrinkIn(str(po["text"]), cutChars); ok {
					po["text"] = out
					return true
				}
			}
		}
	}
	return false
}

func shrinkIn(text string, cut int) (string, bool) {
	a := strings.Index(text, convOpen)
	b := strings.LastIndex(text, convClose)
	if a < 0 || b < a {
		return text, false
	}
	a += len(convOpen)
	return text[:a] + shrinkText(text[a:b], cut) + text[b:], true
}

const keepFloor = 600

func shrinkText(s string, cut int) string {
	if cut <= 0 {
		return s
	}
	blocks := strings.Split(s, "\n\n")
	order := make([]int, len(blocks))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(x, y int) bool { return len(blocks[order[x]]) > len(blocks[order[y]]) })
	remaining := cut
	for _, i := range order {
		if remaining <= 0 {
			break
		}
		r := []rune(blocks[i])
		if len(r) <= keepFloor {
			break
		}
		target := len(r) - remaining - 90
		if target < keepFloor {
			target = keepFloor
		}
		marker := fmt.Sprintf("\n[... %d characters cut here so the text fits the context window ...]\n", len(r)-target)
		saved := len(r) - target - len([]rune(marker))
		if saved <= 0 {
			continue
		}
		head := target * 55 / 100
		blocks[i] = string(r[:head]) + marker + string(r[len(r)-(target-head):])
		remaining -= saved
	}
	if remaining > 50 {
		drop := 0
		for drop < len(blocks)-1 && remaining > 0 {
			remaining -= len([]rune(blocks[drop])) + 2
			drop++
		}
		blocks = append([]string{fmt.Sprintf("[... the %d oldest parts of the conversation were cut here so the text fits the context window ...]", drop)}, blocks[drop:]...)
	}
	return strings.Join(blocks, "\n\n")
}

func (cc *chatCtx) shrinkFrom(body []byte, req obj) (obj, bool) {
	n, l, ok := parsePromptTooLong(body)
	if !ok {
		var m int
		if n, m, l, ok = parseOverflow(body); !ok || l-n-32 >= 256 {
			return nil, false
		}
		_ = m
	}
	cc.p.learnWindow(l)
	target := l - outputRoom(req) - 64
	if n <= target {
		return nil, false
	}
	r := deepCopy(req)
	cut := int(float64(n-target)*float64(promptChars(req))/float64(n)*1.1) + 400
	if !shrinkConversation(r, cut) {
		return nil, false
	}
	cc.note("summary_shrink", fmt.Sprintf("prompt %d tokens, window %d: about %d characters cut from the conversation", n, l, cut))
	return r, true
}

func (cc *chatCtx) shrinkForRoom(r obj, comp obj) {
	l := cc.p.windowLimit()
	pt := promptTokensOf(comp)
	if l <= 0 || pt <= 0 {
		return
	}
	target := l - outputRoom(r) - 64
	if pt <= target {
		return
	}
	cut := int(float64(pt-target)*float64(promptChars(r))/float64(pt)*1.1) + 400
	if shrinkConversation(r, cut) {
		cc.note("summary_shrink", fmt.Sprintf("the summary had room for %d tokens only (prompt %d, window %d): about %d characters cut from the conversation", l-pt, pt, l, cut))
	}
}
