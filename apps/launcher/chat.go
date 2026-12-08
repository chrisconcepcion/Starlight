package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
)

type obj = map[string]any

func decodeJSON(b []byte) (obj, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var m obj
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	return m, nil
}

func deepCopy(m obj) obj {
	b, _ := json.Marshal(m)
	c, _ := decodeJSON(b)
	return c
}

func str(v any) string {
	s, _ := v.(string)
	return s
}

func asObj(v any) obj {
	o, _ := v.(obj)
	return o
}

func asList(v any) []any {
	l, _ := v.([]any)
	return l
}

func intOf(v any) (int, bool) {
	switch n := v.(type) {
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			f, e2 := n.Float64()
			if e2 != nil {
				return 0, false
			}
			return int(f), true
		}
		return int(i), true
	case float64:
		return int(n), true
	case int:
		return n, true
	}
	return 0, false
}

func isStream(req obj) bool {
	b, _ := req["stream"].(bool)
	return b
}

func requestClass(req obj) string {
	var sb strings.Builder
	for _, m := range asList(req["messages"]) {
		mo := asObj(m)
		switch c := mo["content"].(type) {
		case string:
			sb.WriteString(c)
		case []any:
			for _, part := range c {
				sb.WriteString(str(asObj(part)["text"]))
			}
		}
		if sb.Len() > 400000 {
			break
		}
	}
	text := sb.String()
	if len(text) > 400000 {
		text = text[:400000]
	}
	if strings.Contains(text, "<conversation>") || strings.Contains(text, "context summarization assistant") {
		return "summarize"
	}
	if len(asList(req["tools"])) > 0 {
		return "agent"
	}
	return "chat"
}

func thinkingChosen(req obj) bool {
	if _, ok := req["enable_thinking"]; ok {
		return true
	}
	if _, ok := asObj(req["chat_template_kwargs"])["enable_thinking"]; ok {
		return true
	}
	if e := str(req["reasoning_effort"]); e != "" {
		return true
	}
	return false
}

func maxTokensOf(req obj) (key string, val int, ok bool) {
	for _, k := range []string{"max_completion_tokens", "max_tokens"} {
		if v, present := req[k]; present && v != nil {
			if n, good := intOf(v); good {
				return k, n, true
			}
		}
	}
	return "", 0, false
}

var overflowRe = regexp.MustCompile(`prompt tokens \((\d+)\) \+ max_tokens \((\d+)\) exceed (?:kv capacity|max_context) (\d+)`)

func parseOverflow(body []byte) (n, m, l int, ok bool) {
	mm := overflowRe.FindSubmatch(body)
	if mm == nil {
		return 0, 0, 0, false
	}
	fmt.Sscan(string(mm[1]), &n)
	fmt.Sscan(string(mm[2]), &m)
	fmt.Sscan(string(mm[3]), &l)
	return n, m, l, true
}

func firstChoice(comp obj) obj {
	cs := asList(comp["choices"])
	if len(cs) == 0 {
		return obj{}
	}
	return asObj(cs[0])
}

func compMessage(comp obj) obj      { return asObj(firstChoice(comp)["message"]) }
func compContent(comp obj) string   { return str(compMessage(comp)["content"]) }
func compReasoning(comp obj) string { return str(compMessage(comp)["reasoning_content"]) }
func compToolCalls(comp obj) []any  { return asList(compMessage(comp)["tool_calls"]) }
func compFinish(comp obj) string    { return str(firstChoice(comp)["finish_reason"]) }
func blank(s string) bool           { return strings.TrimSpace(s) == "" }
func setMessages(req obj, m []any)  { req["messages"] = m }
func appendMessage(req obj, m obj)  { req["messages"] = append(asList(req["messages"]), m) }
func lastUserIndex(msgs []any) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if str(asObj(msgs[i])["role"]) == "user" {
			return i
		}
	}
	return -1
}

type issue struct {
	kind    string
	detail  string
	clean   int
	chan_   string
	count   int
	call    string
	runaway bool
	echo    bool
}

var repairKinds = []string{"toolcall", "toolmarkup", "empty", "thinking_only", "summary_cut", "summary_big", "loop", "repeat_call", "early_stop"}

func toolMarkupIssue(ch string, cut bool) *issue {
	d := "a tool call was written into the " + ch + " as plain text and not turned into a call"
	if cut {
		d = "a tool call in the " + ch + " is cut off or badly formed (a tag is opened and never closed), so no call was made"
	}
	return &issue{kind: "toolmarkup", detail: d, chan_: ch}
}

func (cc *chatCtx) check(req obj, comp obj) *issue {
	cfg := cc.cfg
	if cc.windowFullClient(req, comp) {
		return nil
	}
	calls := compToolCalls(comp)
	tools := asList(req["tools"])
	content, reasoning := compContent(comp), compReasoning(comp)
	if cfg.LoopGuard {
		for _, c := range calls {
			args := strings.TrimRight(str(asObj(asObj(c)["function"])["arguments"]), "\"}], \t\r\n")
			if _, ok := tailLoop([]rune(args), cfg.loopParams()); ok {
				return &issue{kind: "loop", detail: "repeating text inside a tool call", chan_: "tool"}
			}
		}
	}
	if cfg.ToolCalls && len(calls) > 0 && len(tools) > 0 {
		if probs := validateToolCalls(calls, toolDefs(tools)); len(probs) > 0 {
			return &issue{kind: "toolcall", detail: strings.Join(probs, "; ")}
		}
		if compFinish(comp) == "length" {
			return &issue{kind: "toolcall", detail: "the reply was cut off at the token limit while the tool call was being written, so its arguments may be incomplete"}
		}
	}
	if cfg.LoopGuard && len(calls) > 0 {
		if is := cc.repeatIssue(req, calls); is != nil {
			return is
		}
	}
	if cfg.ToolCalls && len(tools) > 0 && len(calls) == 0 {
		for _, ch := range []struct{ name, text string }{{"answer", content}, {"thinking", reasoning}} {
			if ch.name == "thinking" && !blank(content) {
				continue
			}
			if found, cut := toolMarkupIn(ch.text); found {
				return toolMarkupIssue(ch.name, cut)
			}
		}
	}
	if cfg.LoopGuard {
		for _, ch := range []struct{ name, text string }{{"content", content}, {"reasoning", reasoning}} {
			if n, ok := tailLoop([]rune(ch.text), cfg.loopParams()); ok {
				return &issue{kind: "loop", detail: "repeating text in the " + ch.name, clean: n, chan_: ch.name}
			}
		}
	}
	if cfg.ThinkingOnly && len(calls) == 0 && blank(content) && !blank(reasoning) {
		if cc.tinyAsk(req, comp) {
			cc.p.stats.count("tiny_ask_kept")
			return nil
		}
		if cc.windowFull(comp) {
			return nil
		}
		return &issue{kind: "thinking_only", detail: "the reply has thinking and no answer (finish " + compFinish(comp) + ")"}
	}
	if cfg.ThinkingOnly && len(calls) == 0 && blank(content) && blank(reasoning) && compFinish(comp) != "length" {
		return &issue{kind: "empty", detail: "the reply is empty: no answer, no thinking and no tool call (finish " + compFinish(comp) + ")"}
	}
	if is := cc.earlyStopIssue(req, comp, calls, content); is != nil {
		return is
	}
	if cfg.Summary && cc.cls == "summarize" {
		if compFinish(comp) == "length" {
			return &issue{kind: "summary_cut", detail: "the summary was cut off at the token limit"}
		}
		if cfg.SummaryMaxChars > 0 && len(content) > cfg.SummaryMaxChars {
			return &issue{kind: "summary_big", detail: fmt.Sprintf("the summary is %d characters, above the %d limit", len(content), cfg.SummaryMaxChars)}
		}
	}
	return nil
}

func reroll(r obj, n int) {
	if sd, ok := intOf(r["seed"]); ok {
		r["seed"] = sd + n
	}
}

const keepFactsNote = "Be economical: merge duplicates and drop narration and repeated explanation first, but keep every section heading, and keep every file name, function name, command, number, hash, error text, decision and instruction of the user exactly as written. Finish cleanly."

func (cc *chatCtx) repair(req obj, comp obj, is *issue, n int) obj {
	r := deepCopy(req)
	switch is.kind {
	case "toolcall":
		msg := compMessage(comp)
		am := obj{"role": "assistant", "content": str(msg["content"]), "tool_calls": msg["tool_calls"]}
		appendMessage(r, am)
		for _, c := range compToolCalls(comp) {
			co := asObj(c)
			appendMessage(r, obj{"role": "tool", "tool_call_id": str(co["id"]),
				"content": "ERROR: this tool call was rejected before it ran. " + is.detail + ". Call the tool again with arguments that match its schema exactly."})
		}
	case "toolmarkup":
		reroll(r, n)
		if is.chan_ == "thinking" {
			cc.turnThinkingOff(r, req, comp, is, n)
		}
		if n >= 2 {
			appendMessage(r, obj{"role": "assistant", "content": compContent(comp)})
			appendMessage(r, obj{"role": "user", "content": "Your last message wrote tool-call markup as plain text or left it unfinished, so nothing ran. Call the tool through the tool-calling interface with a complete call, or answer in plain text if no tool is needed."})
		}
	case "empty":
		reroll(r, n)
		if n >= 2 {
			cc.turnThinkingOff(r, req, comp, is, n)
		}
	case "thinking_only":
		dropLowerNote(r)
		if !cc.lowerCapTry(r, comp, is, n) {
			cc.turnThinkingOff(r, req, comp, is, n)
		}
	case "early_stop":
		cc.earlyAsked++
		reroll(r, n)
		appendMessage(r, obj{"role": "user", "content": continueOpenText()})
	case "summary_cut", "summary_big":
		cc.turnThinkingOff(r, req, comp, is, n)
		if is.kind == "summary_cut" {
			cc.shrinkForRoom(r, comp)
		}
		msgs := asList(r["messages"])
		if i := lastUserIndex(msgs); i >= 0 {
			um := asObj(msgs[i])
			note := "\n\nThe previous attempt was cut off by the length limit. Write the complete summary again from the start and finish it. " + keepFactsNote
			if is.kind == "summary_big" {
				note = fmt.Sprintf("\n\nThe previous attempt was too long (%d characters). Write the complete summary again in at most %d characters. ", len(compContent(comp)), cc.cfg.SummaryMaxChars) + keepFactsNote
			}
			switch c := um["content"].(type) {
			case string:
				um["content"] = c + note
			case []any:
				um["content"] = append(c, obj{"type": "text", "text": note})
			}
		}
	case "loop":
		dropLowerNote(r)
		steps := cc.cfg.PenaltySteps
		if len(steps) == 0 {
			steps = []float64{1.05, 1.1, 1.2}
		}
		asked := n + cc.loopAsked
		i := asked - 1
		if i >= len(steps) {
			i = len(steps) - 1
		}
		cc.loopPenalty(r, steps[i])
		if sd, ok := intOf(r["seed"]); ok {
			r["seed"] = sd + asked
		}
		if is.chan_ != "tool" {
			dropLoopEcho(r)
			if asked >= 2 && !endsWithLoopNote(r) {
				appendMessage(r, obj{"role": "user", "content": loopNoteFor(r)})
			}
		}
		cc.loopLadder(r, req, comp, is, n, asked)
	case "repeat_call":
		msg := compMessage(comp)
		appendMessage(r, obj{"role": "assistant", "content": str(msg["content"]), "tool_calls": msg["tool_calls"]})
		for _, c := range compToolCalls(comp) {
			appendMessage(r, obj{"role": "tool", "tool_call_id": str(asObj(c)["id"]), "content": repeatNote(is)})
		}
		steps := cc.cfg.PenaltySteps
		if len(steps) == 0 {
			steps = []float64{1.05, 1.1, 1.2}
		}
		i := n - 1
		if i >= len(steps) {
			i = len(steps) - 1
		}
		cc.loopPenalty(r, steps[i])
		reroll(r, n)
	}
	return r
}

type result struct {
	status    int
	raw       []byte
	comp      obj
	exhausted []string
	own       string
}

func (cc *chatCtx) postJSON(ctx context.Context, req obj) (int, []byte, error) {
	r := deepCopy(req)
	r["stream"] = false
	delete(r, "stream_options")
	b, _ := json.Marshal(r)
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, cc.p.upstream.String()+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		return 0, nil, err
	}
	copyHeaders(hreq.Header, cc.hdr)
	hreq.Header.Set("Content-Type", "application/json")
	resp, err := cc.p.client.Do(hreq)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	return resp.StatusCode, body, err
}

func (cc *chatCtx) run(ctx context.Context, req obj) (*result, error) {
	return cc.runFrom(ctx, req, false)
}

func (cc *chatCtx) runReask(ctx context.Context, req obj) (*result, error) {
	return cc.runFrom(ctx, req, true)
}

const (
	endedCancelled = "the person's request was cancelled before the next answer came"
	endedNoAnswer  = "the engine did not give the next answer"
)

func (cc *chatCtx) runFrom(ctx context.Context, req obj, reask bool) (*result, error) {
	counts := map[string]int{}
	var exhausted []string
	for {
		var (
			status int
			body   []byte
			live   *issue
			err    error
		)
		if cc.cfg.WatchReasks && (reask || cc.cls == "agent") {
			status, body, live, err = cc.postWatched(ctx, req)
		} else {
			status, body, err = cc.postJSON(ctx, req)
		}
		if err != nil {
			if ctx.Err() != nil {
				cc.ended = endedCancelled
			} else {
				cc.ended = endedNoAnswer
			}
			return nil, err
		}
		if status == http.StatusBadRequest && cc.cfg.Clamp {
			if r2, ok := cc.clampFrom(body, req); ok && counts["clamp"] < 2 {
				counts["clamp"]++
				req = r2
				continue
			}
		}
		if status == http.StatusBadRequest && cc.cls == "summarize" && cc.cfg.Summary {
			if n, l, ok := refusedSize(body); ok && cc.cfg.SummaryCondense && counts["condense"] < 1 &&
				float64(n) > float64(l-outputRoom(req)-64)*condenseOver {
				counts["condense"]++
				if r2, ok := cc.condense(ctx, req, n, l); ok {
					req = r2
					continue
				}
			}
			if counts["shrink"] < 4 {
				if r2, ok := cc.shrinkFrom(body, req); ok {
					counts["shrink"]++
					req = r2
					continue
				}
			}
		}
		if status != http.StatusOK {
			return &result{status: status, raw: body}, nil
		}
		comp, derr := decodeJSON(body)
		if derr != nil {
			return &result{status: status, raw: body}, nil
		}
		cc.p.stats.reqs.answer(asObj(comp["usage"]), cc.who)
		cc.sawPrompt(comp)
		is := live
		if is == nil {
			is = cc.check(req, comp)
		}
		if is == nil {
			body = cc.chatSizeUsage(comp, body)
			return &result{status: status, raw: body, comp: comp, exhausted: exhausted, own: ownTurnOf(req)}, nil
		}
		is.detail = strings.TrimSpace(is.detail)
		cc.fail(is, comp, req, counts[is.kind]+1)
		if counts[is.kind] >= cc.cfg.MaxRetries {
			exhausted = append(exhausted, is.kind)
			cc.gaveUp[is.kind] = true
			cc.note("exhausted:"+is.kind, is.detail)
			if is.kind == "toolmarkup" {
				cc.leaveOutSentOn(comp, is.chan_)
			}
			if is.kind == "loop" {
				cutLoop(comp, is)
				body, _ = json.Marshal(comp)
			}
			if is.kind == "repeat_call" && is.count >= cc.cfg.repeatStop() {
				stopRepeat(comp, is)
				body, _ = json.Marshal(comp)
			}
			body = cc.chatSizeUsage(comp, body)
			return &result{status: status, raw: body, comp: comp, exhausted: exhausted}, nil
		}
		counts[is.kind]++
		cc.note(is.kind, is.detail)
		req = cc.repair(req, comp, is, counts[is.kind])
		reask = true
	}
}

var (
	keyCapRe  = regexp.MustCompile(`prompt \+ max_tokens \((\d+)\) exceeds this key's context cap \((\d+)\)`)
	keyPoolRe = regexp.MustCompile(`request needs (\d+) tokens \(prompt \+ max_tokens\); key pool is (\d+)`)
)

const engineDefaultMaxTokens = 65536

func parseKeyOverflow(body []byte) (need, limit int, ok bool) {
	mm := keyCapRe.FindSubmatch(body)
	if mm == nil {
		mm = keyPoolRe.FindSubmatch(body)
	}
	if mm == nil {
		return 0, 0, false
	}
	fmt.Sscan(string(mm[1]), &need)
	fmt.Sscan(string(mm[2]), &limit)
	return need, limit, true
}

func (cc *chatCtx) clampFrom(body []byte, req obj) (obj, bool) {
	n, m, l, ok := parseOverflow(body)
	if ok {
		cc.p.learnWindow(l)
	} else {
		need, limit, kok := parseKeyOverflow(body)
		if !kok {
			return nil, false
		}
		_, asked, has := maxTokensOf(req)
		if !has || asked <= 0 {
			asked = engineDefaultMaxTokens
		}
		if n, m, l = need-asked, asked, limit; n < 0 {
			return nil, false
		}
	}
	room := l - n - 32
	if room < 256 || room >= m {
		return nil, false
	}
	key, _, has := maxTokensOf(req)
	if !has {
		key = "max_tokens"
	}
	r := deepCopy(req)
	delete(r, "max_completion_tokens")
	delete(r, "max_tokens")
	r[key] = room
	cc.note("clamp", fmt.Sprintf("max_tokens %d -> %d (prompt %d, limit %d)", m, room, n, l))
	return r, true
}

func copyHeaders(dst, src http.Header) {
	for k, vs := range src {
		switch strings.ToLower(k) {
		case "content-length", "accept-encoding", "connection", "transfer-encoding", "host", "content-type":
			continue
		}
		for _, v := range vs {
			dst.Add(k, v)
		}
	}
}

func cutLoop(comp obj, is *issue) {
	if is.chan_ == "tool" {
		return
	}
	msg := compMessage(comp)
	key := "content"
	if is.chan_ == "reasoning" {
		key = "reasoning_content"
	}
	rs := []rune(str(msg[key]))
	if is.clean >= 0 && is.clean < len(rs) {
		msg[key] = string(rs[:is.clean])
	}
	if ch := firstChoice(comp); compFinish(comp) == "length" {
		ch["finish_reason"] = "stop"
	}
}
