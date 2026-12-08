package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

var errReaskCut = errors.New("the re-ask was stopped while it was written")

const markupStep = 128

type reaskWatch struct {
	cfg    RepairCfg
	tools  bool
	meter  *capMeter
	st     *streamState
	answer strings.Builder
	seen   int
	live   *issue

	refusal, refusalMsg, refusalType string
}

func newReaskWatch(cfg RepairCfg, req obj) *reaskWatch {
	lp := cfg.loopParams().norm()
	rdet := newLoopDetector(lp)
	if cfg.LoopGuard && cfg.EchoGuard {
		rdet.echo = newEchoDetector(defaultEchoParams())
	}
	meter := newCapMeter(cfg)
	if endsWithLowerNote(req) {
		meter.lowered()
	}
	return &reaskWatch{
		cfg:   cfg,
		tools: cfg.ToolCalls && len(asList(req["tools"])) > 0,
		meter: meter,
		st: &streamState{toolCalls: map[int]*callAcc{}, chans: map[string]*chanState{
			"reasoning": {name: "reasoning", det: rdet},
			"content":   {name: "content", det: newLoopDetector(lp)},
		}},
	}
}

func (w *reaskWatch) chunk(data string) error {
	if data == "[DONE]" {
		return nil
	}
	ck, err := decodeJSON([]byte(data))
	if err != nil {
		return nil
	}
	if eo := asObj(ck["error"]); eo != nil && len(asList(ck["choices"])) == 0 {
		w.refusal, w.refusalMsg, w.refusalType = data, str(eo["message"]), str(eo["type"])
		return errRefused
	}
	st := w.st
	if st.id == "" {
		st.id, st.model = str(ck["id"]), str(ck["model"])
		if n, ok := ck["created"].(json.Number); ok {
			st.created = n
		}
	}
	if u := asObj(ck["usage"]); u != nil {
		st.usage = u
	}
	choices := asList(ck["choices"])
	if len(choices) == 0 {
		return nil
	}
	ch := asObj(choices[0])
	delta := asObj(ch["delta"])
	if fin, _ := ch["finish_reason"].(string); fin != "" {
		st.finish = fin
	}
	st.addToolCalls(asList(delta["tool_calls"]))
	for _, name := range []string{"reasoning", "content"} {
		key := "content"
		if name == "reasoning" {
			key = "reasoning_content"
		}
		text := str(delta[key])
		if text == "" {
			continue
		}
		c := st.chans[name]
		if w.cfg.LoopGuard {
			if found, clean := c.det.feed(text); found {
				w.live = &issue{kind: "loop", detail: "repeating text in the " + name, clean: clean, chan_: name}
				if c.det.echoFired {
					w.live.echo = true
					w.live.detail = c.det.echo.detail()
				}
				return errReaskCut
			}
		} else {
			c.det.text = append(c.det.text, []rune(text)...)
		}
		if name == "content" {
			w.answer.WriteString(text)
		}
	}
	if w.tools && len(st.toolCalls) == 0 {
		if n := w.answer.Len(); n-w.seen >= markupStep {
			w.seen = n
			if toolMarkerIn(w.answer.String()) {
				w.live = toolMarkupIssue("answer", false)
				return errReaskCut
			}
		}
	}
	if w.meter.on() && len(st.toolCalls) == 0 && len(st.chans["content"].det.text) == 0 && w.meter.over(st.chans["reasoning"].det.text) {
		w.live = &issue{kind: "thinking_only", runaway: true, chan_: "reasoning",
			detail: fmt.Sprintf("the thinking went past about %d tokens with no answer and no tool call: stopped there and asked again without thinking (%s)", w.cfg.RunawayTokens, w.meter.how())}
		return errReaskCut
	}
	return nil
}

func toolMarkerIn(s string) bool {
	s = stripCode(s)
	for _, m := range toolMarkers {
		if strings.Contains(s, m) {
			return true
		}
	}
	return false
}

func (w *reaskWatch) completion() obj {
	comp := w.st.completion()
	if msg := asObj(firstChoice(comp)["message"]); len(asList(msg["tool_calls"])) > 0 && str(msg["content"]) == "" {
		msg["content"] = nil
	}
	if w.st.usage == nil {
		delete(comp, "usage")
	}
	comp["object"] = "chat.completion"
	comp["id"], comp["model"] = w.st.id, w.st.model
	if w.st.created != "" {
		comp["created"] = w.st.created
	}
	if w.live != nil {
		firstChoice(comp)["finish_reason"] = "length"
	}
	return comp
}

func (cc *chatCtx) postWatched(ctx context.Context, req obj) (int, []byte, *issue, error) {
	r := deepCopy(req)
	so := asObj(r["stream_options"])
	if so == nil {
		so = obj{}
	}
	so["include_usage"] = true
	r["stream_options"] = so
	upCtx, upCancel := context.WithCancel(ctx)
	defer upCancel()
	resp, err := cc.p.openStream(upCtx, r, cc.hdr)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(resp.Header.Get("Content-Type"), "text/event-stream") {
		body, err := io.ReadAll(resp.Body)
		return resp.StatusCode, body, nil, err
	}
	w := newReaskWatch(cc.cfg, req)
	if w.meter.on() {
		w.meter.count = cc.tokenCounter(upCtx, str(req["model"]))
	}
	rerr := readSSE(resp.Body, func(data string, isComment bool) error {
		if isComment {
			return nil
		}
		return w.chunk(data)
	})
	switch {
	case errors.Is(rerr, errRefused):
		status := http.StatusBadRequest
		if w.refusalType == "server_error" {
			status = http.StatusInternalServerError
		}
		return status, []byte(w.refusal), nil, nil
	case errors.Is(rerr, errReaskCut):
		upCancel()
		cc.p.stats.count("reask_cut")
		if w.live.echo {
			cc.p.stats.count("echo_cut")
		}
		if w.live.kind == "thinking_only" {
			cc.p.stats.count("runaway_cut")
		}
		w.live.detail = strings.TrimSpace(w.live.detail) + fmt.Sprintf(" (stopped while it was written, after %d characters of thinking and %d of answer)",
			len(w.st.chans["reasoning"].det.text), len(w.st.chans["content"].det.text))
	case rerr != nil:
		return 0, nil, nil, rerr
	case w.st.finish == "":
		return 0, nil, nil, errors.New("the stream ended without a finish_reason")
	}
	body, _ := json.Marshal(w.completion())
	return http.StatusOK, body, w.live, nil
}
