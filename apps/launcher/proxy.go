package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Proxy struct {
	upstream *url.URL
	client   *http.Client
	cfg      func() Config
	stats    *Stats
	window   atomic.Int64
	rp       *httputil.ReverseProxy
	seq      atomic.Int64
	people   peopleTracker

	aliasTold  sync.Map
	sharpState atomic.Int32
	stepdown   stepDowns
	nudges     nudgeMemo
	thinkTrims thinkTrimMemo

	keepAlive      time.Duration
	keepAliveLimit time.Duration
	keepAliveBuf   time.Duration
	holdLimit      time.Duration
	holdPoll       time.Duration
	fixed          bool
	closed         *closedRetry
}

func newProxy(upstream string, cfg func() Config, stats *Stats) (*Proxy, error) {
	u, err := url.Parse(upstream)
	if err != nil {
		return nil, err
	}
	closed := &closedRetry{stats: stats, pauses: closedPauses, base: &http.Transport{
		MaxIdleConns: 16, IdleConnTimeout: 60 * time.Second, DisableCompression: true, ResponseHeaderTimeout: 0,
	}}
	shield := &pictureShield{stats: stats, cfg: cfg, base: closed}
	p := &Proxy{upstream: u, cfg: cfg, stats: stats, closed: closed, keepAlive: 10 * time.Second, keepAliveLimit: 30 * time.Minute, keepAliveBuf: 30 * time.Second, holdLimit: 10 * time.Minute, holdPoll: 2 * time.Second}
	p.client = &http.Client{Transport: &holdTransport{base: shield, p: p}}
	p.rp = &httputil.ReverseProxy{
		Director: func(r *http.Request) {
			r.URL.Scheme = u.Scheme
			r.URL.Host = u.Host
			r.Host = u.Host
		},
		FlushInterval: -1,
		Transport:     shield,
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			writeErr(w, http.StatusBadGateway, "the engine is not reachable: "+err.Error(), "engine_unreachable")
		},
	}
	return p, nil
}

func (p *Proxy) setUpstream(upstream string) error {
	u, err := url.Parse(upstream)
	if err != nil {
		return err
	}
	p.upstream = u
	return nil
}

func (p *Proxy) windowLimit() int {
	if w := int(p.window.Load()); w > 0 {
		return w
	}
	return p.cfg().Engine.MaxContext
}

func (p *Proxy) pictureLimits(c Config) pictureLimits {
	lim := pictureLimitsFor(c)
	if lim.Total <= 0 {
		return lim
	}
	if !p.fixed {
		if w := c.Engine.windowSent(readCaps(c.Engine.Bin)); w > 0 && w < lim.Total {
			lim.Total = w
		}
	}
	if w := int(p.window.Load()); w > 0 && w < lim.Total {
		lim.Total = w
	}
	return lim
}

func (p *Proxy) learnWindow(l int) {
	if l > 0 {
		p.window.Store(int64(l))
	}
}

func writeErr(w http.ResponseWriter, status int, msg, code string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(obj{"error": obj{"message": msg, "type": "proxy_error", "code": code}})
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if inferencePath(r) && p.cfg != nil {
		if id := whoIs(p.cfg(), r); id != "" {
			p.people.begin(id)
			cw := &codeWriter{ResponseWriter: w}
			defer func() { p.people.end(id, cw.status()) }()
			w = cw
		}
	}
	switch {
	case r.URL.Path == "/proxy/status":
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(p.stats.snapshot(int(p.window.Load())))
		return
	case r.URL.Path == "/proxy/observed" && r.Method == http.MethodGet:
		serveObserved(w)
		return
	case r.URL.Path == "/v1/models" && r.Method == http.MethodGet:
		p.models(w, r)
		return
	case r.URL.Path == "/v1/chat/completions" && r.Method == http.MethodPost:
		p.chat(w, r)
		return
	}
	p.rp.ServeHTTP(w, r)
}

func (p *Proxy) models(w http.ResponseWriter, r *http.Request) {
	hreq, _ := http.NewRequestWithContext(r.Context(), http.MethodGet, p.upstream.String()+"/v1/models", nil)
	copyHeaders(hreq.Header, r.Header)
	resp, err := p.client.Do(hreq)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "the engine is not reachable: "+err.Error(), "engine_unreachable")
		return
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	win := int(p.window.Load())
	if win == 0 {
		win = p.cfg().Engine.MaxContext
	}
	if m, err := decodeJSON(body); err == nil && win > 0 {
		for _, d := range asList(m["data"]) {
			if o := asObj(d); o != nil {
				o["context_window"] = win
				o["max_model_len"] = win
			}
		}
		if nb, err := json.Marshal(m); err == nil {
			body = nb
		}
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(body)
}

type chatCtx struct {
	p          *Proxy
	cfg        RepairCfg
	hdr        http.Header
	who        string
	id         string
	cls        string
	family     string
	refuses    map[string]float64
	notes      []string
	stream     bool
	sharp      bool
	fails      []*Failure
	gaveUp     map[string]bool
	sentOnGone bool
	kept       map[string]bool
	loopLower  bool
	ownNote    string
	loopAsked  int
	earlyAsked int
	ended      string
	reaskWhy   string
	endedErr   string
	stepped    bool
	steppedOff bool
	turnKey    string
	turnUsers  int
	pins       pinSet
	ping       func(msg string)

	enginePrompt int
}

func (cc *chatCtx) note(kind, detail string) {
	cc.notes = append(cc.notes, kind)
	cc.p.stats.event(cc.id, kind, detail)
}

func (p *Proxy) chat(w http.ResponseWriter, r *http.Request) {
	full := p.cfg()
	cfg := full.Repair
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 400<<20))
	if err != nil {
		writeErr(w, http.StatusRequestEntityTooLarge, err.Error(), "request_too_large")
		return
	}
	req, derr := decodeJSON(body)
	if derr == nil {
		p.observe(req)
	}
	var turnKey string
	var turnUsers int
	if derr == nil && (full.Repair.StepDown || full.Repair.StepOff) {
		turnKey, turnUsers = stepDownKey(req), stepDownUsers(req)
	}
	if derr == nil {
		lim := p.pictureLimits(full)
		left := limitPictures(req, lim)
		fitted := fitPictures(req, lim.Each)
		if left > 0 {
			p.stats.event("", "pictures_left_out", fmt.Sprintf("%d older picture(s) of this chat left out of the request: the engine takes only so many in one", left))
		}
		if fitted > 0 {
			p.stats.count("picture_fitted")
		}
		if left+fitted > 0 {
			body, _ = json.Marshal(req)
		}
	}
	if derr == nil {
		fam := engineFamily(full)
		moved := liftThinkingKwargs(req, fam)
		did := aliasEffort(req, fam)
		if len(moved) > 0 || len(did) > 0 {
			body, _ = json.Marshal(req)
		}
		if len(moved) > 0 {
			p.noteKwargsLift(moved)
		}
		if len(did) > 0 {
			p.noteEffortAlias(did)
		}
	}
	if derr == nil && full.Sampling.ApplyToClients {
		if added := full.Sampling.fillRequestFor(req, engineFamily(full), programRefuses(full)); len(added) > 0 {
			body, _ = json.Marshal(req)
			p.stats.count("sampling_filled")
		}
	}
	if derr == nil {
		if changed, added := p.nudges.apply(req, nudgeEvery(), nudgeAfterThink(), nudgeText(), time.Now()); changed {
			body, _ = json.Marshal(req)
			if added {
				p.stats.count("nudged")
			}
		}
	}
	trimNote := ""
	if derr == nil {
		if changed, chars, at := p.thinkTrims.apply(req, thinkTrimChars(), thinkKeep(), time.Now()); changed {
			body, _ = json.Marshal(req)
			if chars > 0 {
				p.stats.count("think_trimmed")
				p.stats.add("think_trimmed_chars", chars)
				trimNote = thinkTrimNote(chars, at, thinkTrimChars(), thinkKeep())
			}
		}
	}
	sharp := false
	if derr == nil && engineFamily(full) == "27b" {
		if full.Repair.SharpTerse && requestClass(req) != "summarize" {
			var changed bool
			sharp, changed = applySharp(req, "27b")
			if changed {
				body, _ = json.Marshal(req)
			}
		}
		p.noteSharp(full.Repair.SharpTerse, sharp)
	}
	if !cfg.Enabled || derr != nil {
		p.stats.count("pass")
		r.Body = io.NopCloser(bytes.NewReader(body))
		r.ContentLength = int64(len(body))
		p.rp.ServeHTTP(w, r)
		return
	}
	cc := &chatCtx{p: p, cfg: cfg, hdr: r.Header.Clone(), who: whoLabel(full, r), id: "r" + itoa(p.seq.Add(1)), cls: requestClass(req), family: engineFamily(full), refuses: programRefuses(full), gaveUp: map[string]bool{}}
	setLowerStyle(cfg.LowerStyle)
	cc.sharp = sharp
	if trimNote != "" {
		cc.note("think_trim", trimNote)
	}
	cc.turnKey, cc.turnUsers = turnKey, turnUsers
	if cc.stepDownApply(req) {
		body, _ = json.Marshal(req)
	}
	if cc.cls == "summarize" && tinyAskOf(req, nil) {
		cc.cls = "chat"
		p.stats.count("probe_not_summary")
	}
	if cfg.HistoryClean && cc.cls != "summarize" {
		cc.cleanHistory(req)
	}
	if cc.cls == "summarize" && cfg.SummaryNoThink && !thinkingChosen(req) {
		req["enable_thinking"] = false
		p.stats.count("summary_nothink")
	}
	req = cc.prepare(req)
	started := time.Now()
	stream := isStream(req)
	cc.stream = stream
	switch {
	case stream && cc.cls == "summarize" && cfg.Summary:
		p.chatSummary(w, r, cc, req)
	case stream:
		p.chatStream(w, r, cc, req)
	default:
		p.chatBuffered(w, r, cc, req)
	}
	cc.settle()
	p.stats.done(cc.id, cc.cls, stream, cc.notes, time.Since(started))
}

func itoa(n int64) string {
	b, _ := json.Marshal(n)
	return string(b)
}

func (p *Proxy) chatBuffered(w http.ResponseWriter, r *http.Request, cc *chatCtx, req obj) {
	var mu sync.Mutex
	begun := false
	ka := p.newKeepAlive(r, p.keepAliveBuf, func() {
		mu.Lock()
		defer mu.Unlock()
		if !begun {
			begun = true
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
		}
		_, _ = io.WriteString(w, " ")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	})
	defer ka.end()
	res, err := cc.run(r.Context(), req)
	ka.end()
	if err != nil {
		if begun {
			b, _ := json.Marshal(obj{"error": obj{"message": "the engine is not reachable: " + err.Error(), "type": "proxy_error", "code": "engine_unreachable"}})
			_, _ = w.Write(b)
			return
		}
		writeErr(w, http.StatusBadGateway, "the engine is not reachable: "+err.Error(), "engine_unreachable")
		return
	}
	cc.applyPins(res)
	if !begun {
		w.Header().Set("Content-Type", "application/json")
		if len(cc.notes) > 0 {
			w.Header().Set("X-Starlight-Repair", strings.Join(cc.notes, ","))
		}
		if len(res.exhausted) > 0 {
			w.Header().Set("X-Starlight-Repair-Exhausted", strings.Join(res.exhausted, ","))
		}
		w.WriteHeader(res.status)
	}
	_, _ = w.Write(res.raw)
}

func (p *Proxy) chatSummary(w http.ResponseWriter, r *http.Request, cc *chatCtx, req obj) {
	includeUsage := false
	if so := asObj(req["stream_options"]); so != nil {
		includeUsage, _ = so["include_usage"].(bool)
	}
	var mu sync.Mutex
	var sw *sseWriter
	start := func() *sseWriter {
		if sw == nil {
			h := w.Header()
			h.Set("Content-Type", "text/event-stream")
			h.Set("Cache-Control", "no-cache")
			h.Set("Connection", "keep-alive")
			h.Set("X-Accel-Buffering", "no")
			w.WriteHeader(http.StatusOK)
			sw = newSSEWriter(w)
		}
		return sw
	}
	cc.ping = func(msg string) {
		mu.Lock()
		defer mu.Unlock()
		start().comment(msg)
	}
	ctx, cancel := context.WithCancel(r.Context())
	done := make(chan struct{})
	go func() {
		defer close(done)
		t := time.NewTicker(p.keepAlive)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				cc.ping("starlight-launcher is still working on the summary")
			}
		}
	}()
	res, err := cc.run(r.Context(), req)
	cancel()
	<-done
	cc.ping = nil
	if r.Context().Err() != nil {
		return
	}
	mu.Lock()
	defer mu.Unlock()
	fail := func(status int, code, msg string, raw []byte) {
		if sw == nil {
			if raw != nil {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_, _ = w.Write(raw)
				return
			}
			writeErr(w, status, msg, code)
			return
		}
		body := raw
		if o, derr := decodeJSON(raw); raw == nil || derr != nil || o["error"] == nil {
			body, _ = json.Marshal(obj{"error": obj{"message": msg, "type": "proxy_error", "code": code}})
		}
		_ = sw.data(string(body))
	}
	switch {
	case err != nil:
		fail(http.StatusBadGateway, "engine_unreachable", "the engine is not reachable: "+err.Error(), nil)
		return
	case res.status != http.StatusOK || res.comp == nil:
		fail(res.status, "engine_error", "the engine answered with status "+itoa(int64(res.status)), res.raw)
		return
	}
	cc.applyPins(res)
	out := start()
	emitCompletion(out, &streamState{}, res.comp, true, includeUsage)
	if len(cc.notes) > 0 || len(res.exhausted) > 0 {
		out.comment("starlight-repair " + strings.Join(cc.notes, ",") + " exhausted=" + strings.Join(res.exhausted, ","))
	}
	_ = out.data("[DONE]")
}

type chanState struct {
	name string
	det  *loopDetector
	sent int
}

type callAcc struct {
	id, typ, name string
	args          strings.Builder
}

type streamState struct {
	id, model                        string
	created                          json.Number
	chans                            map[string]*chanState
	toolCalls                        map[int]*callAcc
	finish                           string
	usage                            obj
	tail                             []string
	replay                           []string
	sentRole                         bool
	loop                             *issue
	runaway                          *issue
	started                          bool
	refusal, refusalMsg, refusalType string
}

var errLoop = errors.New("loop")

var errRefused = errors.New("the engine sent an error")

func (p *Proxy) openStream(ctx context.Context, req obj, hdr http.Header) (*http.Response, error) {
	r := deepCopy(req)
	r["stream"] = true
	b, _ := json.Marshal(r)
	hreq, err := http.NewRequestWithContext(ctx, http.MethodPost, p.upstream.String()+"/v1/chat/completions", bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	copyHeaders(hreq.Header, hdr)
	hreq.Header.Set("Content-Type", "application/json")
	hreq.Header.Set("Accept", "text/event-stream")
	return p.client.Do(hreq)
}

func (p *Proxy) chatStream(w http.ResponseWriter, r *http.Request, cc *chatCtx, req obj) {
	cfg := cc.cfg
	upCtx, upCancel := context.WithCancel(r.Context())
	defer upCancel()
	var sw *sseWriter
	var swMu sync.Mutex
	start := func() *sseWriter {
		swMu.Lock()
		defer swMu.Unlock()
		if sw == nil {
			h := w.Header()
			h.Set("Content-Type", "text/event-stream")
			h.Set("Cache-Control", "no-cache")
			h.Set("Connection", "keep-alive")
			h.Set("X-Accel-Buffering", "no")
			w.WriteHeader(http.StatusOK)
			sw = newSSEWriter(w)
		}
		return sw
	}
	ka := p.newKeepAlive(r, p.keepAlive, func() { start().quiet(p.keepAlive/2, keepAliveText) })
	defer ka.end()
	refuse := func(status int, ctype string, body []byte) {
		ka.end()
		if sw != nil {
			_ = sw.data(eventBody(body, status))
			return
		}
		if ctype != "" {
			w.Header().Set("Content-Type", ctype)
		}
		w.WriteHeader(status)
		_, _ = w.Write(body)
	}
	unreachable := func(err error) {
		b, _ := json.Marshal(obj{"error": obj{"message": "the engine is not reachable: " + err.Error(), "type": "proxy_error", "code": "engine_unreachable"}})
		refuse(http.StatusBadGateway, "application/json", append(b, '\n'))
	}
	resp, err := p.openStream(upCtx, req, cc.hdr)
	if err != nil {
		unreachable(err)
		return
	}
	for tries := 0; resp.StatusCode == http.StatusBadRequest && (cfg.Clamp || (cc.cls == "summarize" && cfg.Summary)); tries++ {
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		var r2 obj
		ok := false
		if cfg.Clamp && tries < 2 {
			r2, ok = cc.clampFrom(body, req)
		}
		if !ok && cc.cls == "summarize" && cfg.Summary && tries < 6 {
			r2, ok = cc.shrinkFrom(body, req)
		}
		if !ok {
			refuse(http.StatusBadRequest, "application/json", body)
			return
		}
		req = r2
		if resp, err = p.openStream(upCtx, req, cc.hdr); err != nil {
			unreachable(err)
			return
		}
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		refuse(resp.StatusCode, resp.Header.Get("Content-Type"), body)
		return
	}

	hold := cc.cls == "summarize" || cfg.BufferStreams
	lp := cfg.loopParams().norm()
	hb := lp.holdBack()
	capm := newCapMeter(cfg)
	if capm.on() {
		capm.count = cc.tokenCounter(upCtx, str(req["model"]))
	}
	rdet := newLoopDetector(lp)
	if cfg.LoopGuard && cfg.EchoGuard {
		rdet.echo = newEchoDetector(defaultEchoParams())
	}
	st := &streamState{toolCalls: map[int]*callAcc{}, chans: map[string]*chanState{
		"reasoning": {name: "reasoning", det: rdet},
		"content":   {name: "content", det: newLoopDetector(lp)},
	}}
	includeUsage := false
	if so := asObj(req["stream_options"]); so != nil {
		includeUsage, _ = so["include_usage"].(bool)
	}
	sendDelta := func(name, text string) {
		if text == "" || hold {
			return
		}
		key := "content"
		if name == "reasoning" {
			key = "reasoning_content"
		}
		_ = start().data(chunkJSON(st, obj{key: text}, nil, includeUsage))
	}
	flushChan := func(c *chanState) {
		rs := c.det.text
		if c.sent < len(rs) {
			sendDelta(c.name, string(rs[c.sent:]))
			c.sent = len(rs)
		}
	}

	lastPing := time.Now()
	rerr := readSSE(resp.Body, func(data string, isComment bool) error {
		ka.touch()
		if hold && time.Since(lastPing) > 10*time.Second {
			start().comment("starlight-launcher is holding the answer until it is complete")
			lastPing = time.Now()
		}
		if isComment {
			if !hold {
				start().comment(data)
			}
			return nil
		}
		if data == "[DONE]" {
			return nil
		}
		ck, derr := decodeJSON([]byte(data))
		if derr != nil {
			if !hold {
				_ = start().data(data)
			}
			st.replay = append(st.replay, data)
			return nil
		}
		if eo := asObj(ck["error"]); eo != nil && len(asList(ck["choices"])) == 0 {
			st.refusal, st.refusalMsg, st.refusalType = data, str(eo["message"]), str(eo["type"])
			return errRefused
		}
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
			st.tail = append(st.tail, data)
			st.replay = append(st.replay, data)
			return nil
		}
		ch := asObj(choices[0])
		delta := asObj(ch["delta"])
		fin, _ := ch["finish_reason"].(string)
		st.replay = append(st.replay, data)
		switch {
		case len(asList(delta["tool_calls"])) > 0:
			flushChan(st.chans["reasoning"])
			flushChan(st.chans["content"])
			st.addToolCalls(asList(delta["tool_calls"]))
			st.tail = append(st.tail, data)
		case fin != "":
			st.finish = fin
			st.tail = append(st.tail, data)
		case str(delta["reasoning_content"]) != "" || str(delta["content"]) != "":
			for _, name := range []string{"reasoning", "content"} {
				key := "content"
				if name == "reasoning" {
					key = "reasoning_content"
				}
				text := str(delta[key])
				if text == "" {
					continue
				}
				if name == "content" {
					flushChan(st.chans["reasoning"])
				}
				c := st.chans[name]
				if cfg.LoopGuard {
					if found, clean := c.det.feed(text); found {
						st.loop = &issue{kind: "loop", detail: "repeating text in the " + name, clean: clean, chan_: name}
						if c.det.echoFired {
							st.loop.echo = true
							st.loop.detail = c.det.echo.detail()
						}
						return errLoop
					}
				} else {
					c.det.text = append(c.det.text, []rune(text)...)
				}
				if target := len(c.det.text) - hb; target > c.sent {
					sendDelta(name, string(c.det.text[c.sent:target]))
					c.sent = target
				}
			}
			if capm.on() && len(st.toolCalls) == 0 && len(st.chans["content"].det.text) == 0 && capm.over(st.chans["reasoning"].det.text) {
				st.runaway = &issue{kind: "thinking_only", runaway: true, chan_: "reasoning",
					detail: fmt.Sprintf("the thinking went past about %d tokens with no answer and no tool call: stopped there and asked again without thinking (%s)", cfg.RunawayTokens, capm.how())}
				return errRunaway
			}
		default:
			if !hold {
				_ = start().data(data)
			}
			st.sentRole = st.sentRole || str(delta["role"]) != ""
		}
		return nil
	})
	if errors.Is(rerr, errRefused) {
		if r.Context().Err() != nil {
			return
		}
		upCancel()
		ka.end()
		if _, _, big := parsePromptTooLong([]byte(st.refusal)); big {
			cc.note("context_refused", st.refusalMsg)
		} else {
			cc.note("engine_error", st.refusalMsg)
			cc.fail(&issue{kind: "engine_error", detail: st.refusalMsg}, st.completion(), req, 1)
		}
		for _, c := range st.chans {
			flushChan(c)
		}
		if sw == nil {
			status := http.StatusBadRequest
			if st.refusalType == "server_error" {
				status = http.StatusInternalServerError
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = io.WriteString(w, st.refusal)
			return
		}
		_ = start().data(st.refusal)
		return
	}
	if (rerr != nil && !errors.Is(rerr, errLoop) && !errors.Is(rerr, errRunaway)) || (rerr == nil && st.loop == nil && st.finish == "") {
		if r.Context().Err() != nil {
			return
		}
		detail := "stream ended without a finish_reason"
		if rerr != nil {
			detail = rerr.Error()
		}
		cc.note("upstream_error", detail)
		cc.fail(&issue{kind: "engine_interrupted", detail: detail}, st.completion(), req, 1)
		upCancel()
		for _, c := range st.chans {
			flushChan(c)
		}
		out := start()
		_ = out.data(`{"error":{"message":"the engine stopped answering mid-reply","type":"proxy_error","code":"engine_interrupted"}}`)
		return
	}
	upCancel()
	p.stats.reqs.answer(st.usage, whoLabel(p.cfg(), r))

	finish := func() {
		for _, c := range st.chans {
			flushChan(c)
		}
		out := start()
		if hold {
			for _, raw := range st.replay {
				_ = out.data(raw)
			}
		} else {
			for _, raw := range st.tail {
				_ = out.data(raw)
			}
		}
		if len(cc.notes) > 0 {
			out.comment("starlight-repair " + strings.Join(cc.notes, ","))
		}
		_ = out.data("[DONE]")
	}

	if st.loop != nil {
		if st.loop.echo {
			p.stats.count("echo_cut")
		}
		cc.note("loop", st.loop.detail)
		cc.fail(st.loop, st.completion(), req, 1)
		c := st.chans[st.loop.chan_]
		clean := st.loop.clean
		if !hold && c.sent < clean {
			sendDelta(c.name, string(c.det.text[c.sent:clean]))
			c.sent = clean
		}
		partial := obj{"choices": []any{obj{"message": obj{"role": "assistant",
			"content": string(st.chans["content"].det.text), "reasoning_content": string(st.chans["reasoning"].det.text)}}}}
		var req2 obj
		cut := !hold && cc.cutCallInLoop(req, st, st.loop)
		if hold || cut {
			req2 = cc.repair(req, partial, st.loop, 1)
		} else {
			req2 = cc.recoverLoop(req, st, st.loop)
		}
		lowered := cc.loopLower
		cc.loopAsked = 1
		res, err := cc.runReask(r.Context(), req2)
		out := start()
		if err != nil || res.status != http.StatusOK || res.comp == nil {
			cc.reaskWhy = reaskFailureWhy(res, err)
			cc.note("loop_recovery_failed", cc.reaskWhy)
			cc.gaveUp["loop"] = true
			if cut || !st.hasUsableAnswer(st.loop) {
				cc.endInError(out, res, err)
				return
			}
			if !hold {
				_ = out.data(chunkJSON(st, obj{}, "stop", includeUsage))
			}
			_ = out.data("[DONE]")
			return
		}
		if lowered || cut {
			cc.leaveOut(st, hold, cc.keepFor(res))
		}
		emitCompletion(out, st, res.comp, hold, includeUsage)
		if len(cc.notes) > 0 {
			out.comment("starlight-repair " + strings.Join(cc.notes, ","))
		}
		_ = out.data("[DONE]")
		return
	}

	comp := st.completion()
	is := st.runaway
	if is != nil {
		p.stats.count("runaway_cut")
	} else {
		is = cc.check(req, comp)
	}
	if is == nil {
		finish()
		return
	}
	is.detail = strings.TrimSpace(is.detail)
	cc.note(is.kind, is.detail)
	if is.runaway && !hold {
		cc.fail(is, st.shownCompletion(), req, 1)
	} else {
		cc.fail(is, comp, req, 1)
	}
	if is.kind == "loop" {
		if !hold {
			for _, c := range st.chans {
				if c.name == is.chan_ && c.sent < is.clean {
					sendDelta(c.name, string(c.det.text[c.sent:is.clean]))
					c.sent = is.clean
				} else if c.name != is.chan_ {
					flushChan(c)
				}
			}
		}
		var req2 obj
		if hold || is.chan_ == "tool" {
			req2 = cc.repair(req, comp, is, 1)
		} else {
			req2 = cc.recoverLoop(req, st, is)
		}
		lowered := cc.loopLower
		cc.loopAsked = 1
		res, err := cc.runReask(r.Context(), req2)
		out := start()
		if err == nil && res.status == http.StatusOK && res.comp != nil {
			if lowered {
				cc.leaveOut(st, hold, cc.keepFor(res))
			}
			emitCompletion(out, st, res.comp, hold, includeUsage)
		} else {
			cc.reaskWhy = reaskFailureWhy(res, err)
			cc.note("loop_recovery_failed", cc.reaskWhy)
			cc.gaveUp["loop"] = true
			if !st.hasUsableAnswer(is) {
				cc.endInError(out, res, err)
				return
			}
			if !hold {
				_ = out.data(chunkJSON(st, obj{}, "stop", includeUsage))
			}
		}
		_ = out.data("[DONE]")
		return
	}
	if !hold && !is.runaway {
		for _, c := range st.chans {
			flushChan(c)
		}
	}
	cc.sawPrompt(obj{"usage": st.usage})
	req2 := cc.repair(req, comp, is, 1)
	res, err := cc.runReask(r.Context(), req2)
	if err != nil || res.status != http.StatusOK || res.comp == nil {
		cc.note("repair_failed", is.kind)
		cc.gaveUp[is.kind] = true
		if !st.hasUsableAnswer(nil) {
			cc.reaskWhy = reaskFailureWhy(res, err)
			cc.endInError(start(), res, err)
			return
		}
		finish()
		return
	}
	cc.leaveOut(st, hold, cc.keepFor(res))
	out := start()
	if !hold {
		emitCompletion(out, st, res.comp, false, includeUsage)
	} else {
		emitCompletion(out, st, res.comp, true, includeUsage)
	}
	if len(cc.notes) > 0 || len(res.exhausted) > 0 {
		out.comment("starlight-repair " + strings.Join(cc.notes, ",") + " exhausted=" + strings.Join(res.exhausted, ","))
	}
	_ = out.data("[DONE]")
}

func (cc *chatCtx) recoverLoop(req obj, st *streamState, is *issue) obj {
	steps := cc.cfg.PenaltySteps
	if len(steps) == 0 {
		steps = []float64{1.05, 1.1, 1.2}
	}
	if is.chan_ == "reasoning" {
		clean := []rune(string(st.chans["reasoning"].det.text))
		if is.clean <= len(clean) {
			clean = clean[:is.clean]
		}
		if lowered := cc.lowerLoopTry(req, is, steps[0], clean); lowered != nil {
			return lowered
		}
	}
	r := deepCopy(req)
	cc.loopPenalty(r, steps[0])
	r["enable_thinking"] = false
	dropEffort(r)
	cc.stepDownArm(promptTokens(req, obj{"usage": st.usage}))
	if sd, ok := intOf(r["seed"]); ok {
		r["seed"] = sd + 1
	}
	cleanContent := []rune(string(st.chans["content"].det.text))
	cleanReason := []rune(string(st.chans["reasoning"].det.text))
	if is.chan_ == "content" && is.clean <= len(cleanContent) {
		cleanContent = cleanContent[:is.clean]
	}
	if is.chan_ == "reasoning" && is.clean <= len(cleanReason) {
		cleanReason = cleanReason[:is.clean]
	}
	if is.chan_ == "content" {
		appendMessage(r, obj{"role": "assistant", "content": string(cleanContent)})
		appendMessage(r, obj{"role": "user", "content": "Your previous reply started repeating itself and was stopped at the end of the text above. Continue from exactly there without repeating anything already written; if the reply was already complete, end it now."})
		return r
	}
	tail := cleanReason
	if len(tail) > 4000 {
		tail = tail[len(tail)-4000:]
	}
	msgs := asList(r["messages"])
	if i := lastUserIndex(msgs); i >= 0 {
		um := asObj(msgs[i])
		note := loopEchoStart + " Do not reason further: give the answer or the next action now." + loopEchoMid + string(tail) + loopEchoEnd
		switch c := um["content"].(type) {
		case string:
			um["content"] = c + note
		case []any:
			um["content"] = append(c, obj{"type": "text", "text": note})
		}
	}
	return r
}

func (st *streamState) addToolCalls(list []any) {
	for i, tc := range list {
		o := asObj(tc)
		idx, ok := intOf(o["index"])
		if !ok {
			idx = i
		}
		a := st.toolCalls[idx]
		if a == nil {
			a = &callAcc{typ: "function"}
			st.toolCalls[idx] = a
		}
		if v := str(o["id"]); v != "" {
			a.id = v
		}
		if v := str(o["type"]); v != "" {
			a.typ = v
		}
		fn := asObj(o["function"])
		if v := str(fn["name"]); v != "" {
			a.name = v
		}
		a.args.WriteString(str(fn["arguments"]))
	}
}

func (st *streamState) completion() obj {
	msg := obj{"role": "assistant", "content": string(st.chans["content"].det.text)}
	if rs := string(st.chans["reasoning"].det.text); rs != "" {
		msg["reasoning_content"] = rs
	}
	if len(st.toolCalls) > 0 {
		idxs := make([]int, 0, len(st.toolCalls))
		for i := range st.toolCalls {
			idxs = append(idxs, i)
		}
		sort.Ints(idxs)
		calls := make([]any, 0, len(idxs))
		for _, i := range idxs {
			a := st.toolCalls[i]
			calls = append(calls, obj{"id": a.id, "type": a.typ, "function": obj{"name": a.name, "arguments": a.args.String()}})
		}
		msg["tool_calls"] = calls
	}
	return obj{"choices": []any{obj{"index": 0, "message": msg, "finish_reason": st.finish}}, "usage": st.usage}
}

func (st *streamState) shownCompletion() obj {
	c := st.completion()
	msg := asObj(asObj(asList(c["choices"])[0])["message"])
	cut := func(name, key string) {
		ch := st.chans[name]
		if ch == nil || ch.sent >= len(ch.det.text) {
			return
		}
		if ch.sent <= 0 {
			delete(msg, key)
			return
		}
		msg[key] = string(ch.det.text[:ch.sent])
	}
	cut("reasoning", "reasoning_content")
	cut("content", "content")
	return c
}

func chunkJSON(st *streamState, delta obj, finish any, includeUsage bool) string {
	c := obj{"id": st.id, "object": "chat.completion.chunk", "model": st.model,
		"choices": []any{obj{"index": 0, "delta": delta, "finish_reason": finish}}}
	if st.created != "" {
		c["created"] = st.created
	}
	if includeUsage {
		c["usage"] = nil
	}
	b, _ := json.Marshal(c)
	return string(b)
}

func emitCompletion(sw *sseWriter, st *streamState, comp obj, withRole, includeUsage bool) {
	if st.id == "" {
		st.id = str(comp["id"])
		if st.id == "" {
			st.id = "chatcmpl-proxy"
		}
		st.model = str(comp["model"])
	}
	if withRole {
		_ = sw.data(chunkJSON(st, obj{"role": "assistant", "content": ""}, nil, includeUsage))
	}
	if rs := compReasoning(comp); rs != "" {
		_ = sw.data(chunkJSON(st, obj{"reasoning_content": rs}, nil, includeUsage))
	}
	if c := compContent(comp); c != "" {
		_ = sw.data(chunkJSON(st, obj{"content": c}, nil, includeUsage))
	}
	if calls := compToolCalls(comp); len(calls) > 0 {
		out := make([]any, 0, len(calls))
		for i, c := range calls {
			co := deepCopyAny(c)
			if _, has := co["index"]; !has {
				co["index"] = i
			}
			out = append(out, co)
		}
		_ = sw.data(chunkJSON(st, obj{"tool_calls": out}, nil, includeUsage))
	}
	fin := compFinish(comp)
	if fin == "" {
		fin = "stop"
	}
	_ = sw.data(chunkJSON(st, obj{}, fin, includeUsage))
	if includeUsage {
		if u := asObj(comp["usage"]); u != nil {
			uc := obj{"id": st.id, "object": "chat.completion.chunk", "model": st.model, "choices": []any{}, "usage": u}
			b, _ := json.Marshal(uc)
			_ = sw.data(string(b))
		}
	}
}

func deepCopyAny(v any) obj {
	b, _ := json.Marshal(v)
	o, _ := decodeJSON(b)
	if o == nil {
		o = obj{}
	}
	return o
}

type Event struct {
	Time   time.Time `json:"time"`
	ID     string    `json:"id"`
	Kind   string    `json:"kind"`
	Detail string    `json:"detail"`
}

type Stats struct {
	mu       sync.Mutex
	Counts   map[string]int
	Requests int
	Repaired int
	events   []Event
	logf     func(Event)
	fails    *failLog
	reqs     *reqTail
	taints   *taintBook
}

func newStats(logf func(Event)) *Stats {
	return &Stats{Counts: map[string]int{}, logf: logf, taints: newTaintBook("")}
}

func (s *Stats) count(k string) {
	s.mu.Lock()
	s.Counts[k]++
	s.mu.Unlock()
}

func (s *Stats) add(k string, n int) {
	s.mu.Lock()
	s.Counts[k] += n
	s.mu.Unlock()
}

func (s *Stats) event(id, kind, detail string) {
	e := Event{Time: time.Now(), ID: id, Kind: kind, Detail: detail}
	s.mu.Lock()
	s.Counts[kind]++
	s.events = append(s.events, e)
	if len(s.events) > 200 {
		s.events = s.events[len(s.events)-200:]
	}
	s.mu.Unlock()
	if s.logf != nil {
		s.logf(e)
	}
}

func (s *Stats) traffic() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Requests + s.Counts["pass"]
}

func (s *Stats) done(id, cls string, stream bool, notes []string, d time.Duration) {
	s.mu.Lock()
	s.Requests++
	if len(notes) > 0 {
		s.Repaired++
	}
	s.mu.Unlock()
}

func (s *Stats) snapshot(window int) obj {
	s.mu.Lock()
	defer s.mu.Unlock()
	counts := obj{}
	for k, v := range s.Counts {
		counts[k] = v
	}
	ev := make([]Event, len(s.events))
	copy(ev, s.events)
	return obj{"requests": s.Requests, "repaired_requests": s.Repaired, "counts": counts, "recent": ev, "context_window": window}
}
