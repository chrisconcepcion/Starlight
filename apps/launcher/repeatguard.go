package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
)

const (
	repeatNoteMark      = "NOT RUN (stopped by the launcher's loop guard)"
	rejectedMark        = "ERROR: this tool call was rejected before it ran."
	defaultRepeatAdvise = 2
	defaultRepeatStop   = 4
)

func (c RepairCfg) repeatAdvise() int {
	if c.RepeatAdvise > 0 {
		return c.RepeatAdvise
	}
	return defaultRepeatAdvise
}

func (c RepairCfg) repeatStop() int {
	s := defaultRepeatStop
	if c.RepeatStop > 0 {
		s = c.RepeatStop
	}
	if a := c.repeatAdvise(); s < a {
		s = a
	}
	return s
}

func toolCallSig(c any) string {
	fn := asObj(asObj(c)["function"])
	raw := strings.TrimSpace(str(fn["arguments"]))
	if raw == "" {
		raw = "{}"
	}
	var v any
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&v); err == nil {
		if b, err := json.Marshal(v); err == nil {
			raw = string(b)
		}
	}
	return str(fn["name"]) + "\x00" + raw
}

func callLine(c any) string {
	fn := asObj(asObj(c)["function"])
	args := strings.TrimSpace(str(fn["arguments"]))
	var m obj
	if json.Unmarshal([]byte(args), &m) == nil {
		if cmd := str(m["command"]); cmd != "" {
			args = cmd
		}
	}
	args = strings.Join(strings.Fields(args), " ")
	if rs := []rune(args); len(rs) > 160 {
		args = string(rs[:160]) + " ..."
	}
	return str(fn["name"]) + ": " + args
}

func toolResultText(m obj) string {
	switch c := m["content"].(type) {
	case string:
		return c
	case []any:
		var sb strings.Builder
		for _, p := range c {
			sb.WriteString(str(asObj(p)["text"]))
		}
		return sb.String()
	}
	return ""
}

type toolRun struct {
	sig    string
	result string
	note   bool
}

func toolRuns(msgs []any) []toolRun {
	var runs []toolRun
	at := map[string]int{}
	for _, m := range msgs {
		mo := asObj(m)
		switch str(mo["role"]) {
		case "assistant":
			for _, c := range asList(mo["tool_calls"]) {
				runs = append(runs, toolRun{sig: toolCallSig(c)})
				if id := str(asObj(c)["id"]); id != "" {
					at[id] = len(runs) - 1
				}
			}
		case "tool":
			i, ok := at[str(mo["tool_call_id"])]
			if !ok {
				for j := len(runs) - 1; j >= 0; j-- {
					if runs[j].result == "" && !runs[j].note {
						i, ok = j, true
						break
					}
				}
			}
			if !ok {
				continue
			}
			t := strings.TrimSpace(toolResultText(mo))
			if strings.HasPrefix(t, repeatNoteMark) || strings.HasPrefix(t, rejectedMark) {
				runs[i].note = true
				continue
			}
			sum := sha256.Sum256([]byte(t))
			runs[i].result = "r" + hex.EncodeToString(sum[:10])
		}
	}
	return runs
}

func repeatCount(runs []toolRun, sig string) int {
	n, last := 0, ""
	for i := len(runs) - 1; i >= 0; i-- {
		r := runs[i]
		if r.sig != sig || r.note || r.result == "" {
			continue
		}
		if n == 0 {
			last = r.result
		}
		if r.result != last {
			break
		}
		n++
	}
	return n
}

func ordinal(n int) string {
	suffix := "th"
	if n%100 < 11 || n%100 > 13 {
		switch n % 10 {
		case 1:
			suffix = "st"
		case 2:
			suffix = "nd"
		case 3:
			suffix = "rd"
		}
	}
	return fmt.Sprintf("%d%s", n, suffix)
}

func (cc *chatCtx) repeatIssue(req obj, calls []any) *issue {
	adv := cc.cfg.repeatAdvise()
	runs := toolRuns(asList(req["messages"]))
	best, line := 0, ""
	for _, c := range calls {
		if n := repeatCount(runs, toolCallSig(c)); n > best {
			best, line = n, callLine(c)
		}
	}
	if best < adv {
		return nil
	}
	return &issue{kind: "repeat_call", chan_: "tool", count: best, call: line,
		detail: fmt.Sprintf("%s asked for again, the %s time, and each earlier run gave the same result", line, ordinal(best+1))}
}

func repeatNote(is *issue) string {
	return fmt.Sprintf("%s: this exact call has already been run %d times in this conversation and every time the result was the same (see the earlier results above), so "+
		"running it again cannot show anything new. Use the result you already have, change the call, or answer.", repeatNoteMark, is.count)
}

func stopRepeat(comp obj, is *issue) {
	msg := compMessage(comp)
	delete(msg, "tool_calls")
	text := fmt.Sprintf("[Starlight launcher, loop guard] I ended this turn here. The model asked to run `%s` again, the %s time, and every earlier run gave the same result, "+
		"so running it again cannot show anything new. Tell it what to do next. (The loop guard is on the launcher page, under Repairs.)", is.call, ordinal(is.count+1))
	if c := strings.TrimSpace(str(msg["content"])); c != "" {
		text = c + "\n\n" + text
	}
	msg["content"] = text
	if ch := firstChoice(comp); ch != nil {
		ch["finish_reason"] = "stop"
	}
}
