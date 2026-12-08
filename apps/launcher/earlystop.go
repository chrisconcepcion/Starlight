package main

import (
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
)

const continueOpenDefault = "The checklist still has open lines. Continue with the next open line."

func continueOpenMax() int {
	n, err := strconv.Atoi(strings.TrimSpace(os.Getenv("STARLIGHT_CONTINUE_OPEN")))
	if err != nil || n < 1 {
		return 0
	}
	if n > 10 {
		n = 10
	}
	return n
}

func continueOpenText() string {
	if t := strings.TrimSpace(os.Getenv("STARLIGHT_CONTINUE_TEXT")); t != "" {
		return t
	}
	return continueOpenDefault
}

var (
	checklistLineRe = regexp.MustCompile(`(?m)^[ \t>*]*(?:\d+[\t|:→][ \t]*)?(\d+)\.[ \t]*\[( |x|X|!)\][ \t]*(.*)$`)
	checklistTickRe = regexp.MustCompile(`(\d+)\.[ \t]*\[[xX]\]`)
)

func msgTextOf(m obj) string {
	switch c := m["content"].(type) {
	case string:
		return c
	case []any:
		var sb strings.Builder
		for _, part := range c {
			if po := asObj(part); po != nil && (str(po["type"]) == "text" || po["type"] == nil) {
				sb.WriteString(str(po["text"]))
				sb.WriteByte('\n')
			}
		}
		return sb.String()
	}
	return ""
}

func openChecklistLines(req obj) int {
	msgs := asList(req["messages"])
	for i := len(msgs) - 1; i >= 0; i-- {
		m := asObj(msgs[i])
		if str(m["role"]) != "tool" {
			continue
		}
		ms := checklistLineRe.FindAllStringSubmatch(msgTextOf(m), -1)
		if len(ms) == 0 {
			continue
		}
		open := map[string]bool{}
		for _, x := range ms {
			if x[2] == " " && !strings.Contains(strings.ToLower(x[3]), "closing reply") {
				open[x[1]] = true
			}
		}
		for j := i + 1; j < len(msgs); j++ {
			for _, tc := range asList(asObj(msgs[j])["tool_calls"]) {
				args := str(asObj(asObj(tc)["function"])["arguments"])
				for _, y := range checklistTickRe.FindAllStringSubmatch(args, -1) {
					delete(open, y[1])
				}
			}
		}
		return len(open)
	}
	return 0
}

func (cc *chatCtx) earlyStopIssue(req, comp obj, calls []any, content string) *issue {
	lim := continueOpenMax()
	if lim == 0 || cc.earlyAsked >= lim || cc.cls != "agent" || len(calls) > 0 || blank(content) || compFinish(comp) != "stop" {
		return nil
	}
	n := openChecklistLines(req)
	if n == 0 {
		return nil
	}
	return &issue{kind: "early_stop", detail: fmt.Sprintf("the reply is a closing text with no tool call while %d lines of the checklist in the chat are still open", n)}
}
