package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

const benchVersion = "starlight-launcher bench 2"

type benchRec struct {
	OK               bool      `json:"ok"`
	Category         string    `json:"category,omitempty"`
	PromptID         string    `json:"prompt_id,omitempty"`
	TTFT             *float64  `json:"ttft_ms"`
	UpdateGaps       []float64 `json:"update_gaps_ms,omitempty"`
	TokensPerUpdate  *float64  `json:"tokens_per_update"`
	Chunking         string    `json:"chunking,omitempty"`
	DecodeTPS        *float64  `json:"decode_tps"`
	TotalTPS         *float64  `json:"total_tps"`
	PPTPS            *float64  `json:"pp_tps"`
	PromptTokens     *float64  `json:"prompt_tokens"`
	CompletionTokens *float64  `json:"completion_tokens"`
	CachedTokens     *float64  `json:"cached_tokens"`
	NChunks          int       `json:"n_chunks"`
	FinishReason     string    `json:"finish_reason,omitempty"`
	TextHash         string    `json:"text_hash,omitempty"`
	WallMS           float64   `json:"wall_ms"`
	Error            string    `json:"error,omitempty"`
}

type benchClient struct {
	hc      *http.Client
	base    string
	key     string
	timeout time.Duration
}

func newBenchClient(base, key string) *benchClient {
	tr := &http.Transport{DisableCompression: true, MaxIdleConns: 64, MaxIdleConnsPerHost: 64, IdleConnTimeout: 60 * time.Second}
	return &benchClient{hc: &http.Client{Transport: tr}, base: strings.TrimRight(base, "/"), key: key, timeout: 10 * time.Minute}
}

func fl(v float64) *float64 { return &v }

type streamEvent struct {
	Choices []struct {
		Delta struct {
			Content    *string `json:"content"`
			Reasoning  *string `json:"reasoning_content"`
			Reasoning2 *string `json:"reasoning"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		Prompt  *float64 `json:"prompt_tokens"`
		Comp    *float64 `json:"completion_tokens"`
		Details *struct {
			Cached *float64 `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error json.RawMessage `json:"error"`
}

func classifyChunking(comp float64, n int) (string, *float64) {
	if comp <= 0 || n <= 1 {
		return "unknown", nil
	}
	tpu := comp / float64(n)
	if tpu < 0.90 {
		return "unknown", &tpu
	}
	if comp-float64(n) <= max(2, 0.02*float64(n)) {
		return "per_token", &tpu
	}
	return "batched", &tpu
}

func (c *benchClient) stream(ctx context.Context, body obj, category, id string) benchRec {
	rec := benchRec{Category: category, PromptID: id, Chunking: "unknown"}
	buf, _ := json.Marshal(body)
	ctx, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base+"/chat/completions", bytes.NewReader(buf))
	if err != nil {
		rec.Error = err.Error()
		return rec
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if c.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.key)
	}
	t0 := time.Now()
	resp, err := c.hc.Do(req)
	if err != nil {
		rec.Error = cleanErr(err)
		return rec
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 300))
		rec.Error = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(b)))
		return rec
	}
	var (
		times                []time.Time
		prompt, comp, cached *float64
		text                 hash.Hash
	)
	if _, seeded := body["seed"]; seeded {
		text = sha256.New()
	}
	br := bufio.NewReaderSize(resp.Body, 64<<10)
	for {
		line, rerr := br.ReadString('\n')
		if s := strings.TrimSpace(line); strings.HasPrefix(s, "data:") {
			data := strings.TrimSpace(s[5:])
			if data == "[DONE]" {
				break
			}
			var ev streamEvent
			if json.Unmarshal([]byte(data), &ev) == nil {
				if len(ev.Error) > 0 && string(ev.Error) != "null" {
					rec.Error = "the engine answered with an error: " + benchClip(string(ev.Error), 300)
					return rec
				}
				if u := ev.Usage; u != nil {
					prompt, comp = u.Prompt, u.Comp
					if u.Details != nil {
						cached = u.Details.Cached
					}
				}
				if len(ev.Choices) > 0 {
					ch := ev.Choices[0]
					if ch.FinishReason != nil && *ch.FinishReason != "" {
						rec.FinishReason = *ch.FinishReason
					}
					d := ch.Delta
					if text != nil {
						for _, p := range []*string{d.Reasoning, d.Reasoning2, d.Content} {
							if p != nil {
								_, _ = io.WriteString(text, *p)
							}
						}
					}
					if (d.Content != nil && *d.Content != "") || (d.Reasoning != nil && *d.Reasoning != "") || (d.Reasoning2 != nil && *d.Reasoning2 != "") {
						times = append(times, time.Now())
					}
				}
			}
		}
		if rerr != nil {
			if rerr != io.EOF {
				rec.Error = cleanErr(rerr)
				return rec
			}
			break
		}
	}
	t1 := time.Now()
	rec.WallMS = float64(t1.Sub(t0)) / float64(time.Millisecond)
	rec.NChunks = len(times)
	rec.PromptTokens, rec.CompletionTokens, rec.CachedTokens = prompt, comp, cached
	if text != nil {
		rec.TextHash = hex.EncodeToString(text.Sum(nil)[:8])
	}
	if len(times) == 0 {
		rec.Error = "no content chunks received"
		return rec
	}
	ttft := float64(times[0].Sub(t0)) / float64(time.Millisecond)
	rec.TTFT = &ttft
	if prompt != nil && *prompt > 0 && ttft > 0 {
		rec.PPTPS = fl(*prompt / (ttft / 1000))
	}
	for i := 1; i < len(times); i++ {
		rec.UpdateGaps = append(rec.UpdateGaps, float64(times[i].Sub(times[i-1]))/float64(time.Millisecond))
	}
	n := float64(len(times))
	if comp != nil && *comp > 0 {
		n = *comp
	}
	rec.Chunking, rec.TokensPerUpdate = classifyChunking(derefOr(comp, 0), len(times))
	if wall := times[len(times)-1].Sub(times[0]).Seconds(); wall > 0 && n > 1 {
		rec.DecodeTPS = fl((n - 1) / wall)
	}
	if total := t1.Sub(t0).Seconds(); total > 0 && n > 0 {
		rec.TotalTPS = fl(n / total)
	}
	rec.OK = true
	return rec
}

func derefOr(p *float64, d float64) float64 {
	if p == nil {
		return d
	}
	return *p
}

func benchClip(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > n {
		return s[:n] + "..."
	}
	return s
}

func cleanErr(err error) string {
	if errors.Is(err, context.Canceled) {
		return "stopped"
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "no answer within ten minutes"
	}
	msg := err.Error()
	if i := strings.LastIndex(msg, `": `); i > 0 && strings.Contains(msg[:i], "http") {
		msg = msg[i+3:]
	}
	return msg
}

func isContextError(msg string) bool {
	m := strings.ToLower(msg)
	for _, k := range []string{"maximum context length", "context length", "context window", "reduce the length", "longer than the maximum", "please reduce", "exceeds the context", "too long"} {
		if strings.Contains(m, k) {
			return true
		}
	}
	return false
}

type benchDocConfig struct {
	Temperature      float64            `json:"temperature"`
	TopP             float64            `json:"top_p"`
	TopK             *int               `json:"top_k"`
	Seed             *int64             `json:"seed"`
	Greedy           bool               `json:"greedy"`
	Warmup           int                `json:"warmup"`
	Runs             int                `json:"runs_per_category"`
	UniqueNonce      bool               `json:"unique_nonce"`
	RunSingle        bool               `json:"run_single_stream"`
	ConcLevels       []int              `json:"concurrency_levels"`
	ConcRequests     int                `json:"concurrency_requests"`
	RunConc          bool               `json:"run_concurrency"`
	RunPrefill       bool               `json:"run_prefill"`
	PrefillDepths    []int              `json:"prefill_depths"`
	PrefillRuns      int                `json:"prefill_runs"`
	PrefillWarmup    int                `json:"prefill_warmup"`
	PrefillMaxTokens int                `json:"prefill_max_tokens"`
	PrefillCtxMargin int                `json:"prefill_ctx_margin"`
	MaxModelLen      *int               `json:"max_model_len"`
	Weights          map[string]float64 `json:"weights"`
	Conf             float64            `json:"conf"`
	TimeoutS         float64            `json:"timeout_s"`
	ExtraBody        obj                `json:"extra_body,omitempty"`
}

type benchPreRow struct {
	Depth        int       `json:"target_depth"`
	Skipped      bool      `json:"skipped,omitempty"`
	Reason       string    `json:"reason,omitempty"`
	Prompt       []float64 `json:"prompt_tokens"`
	TTFT         []float64 `json:"ttft_ms"`
	PP           []float64 `json:"pp_tps"`
	TokPerUpdate []float64 `json:"tokens_per_update"`
	Cached       []float64 `json:"cached_tokens"`
	Failed       int       `json:"failed,omitempty"`
}

type benchConcRow struct {
	Level        int       `json:"level"`
	Requests     int       `json:"requests"`
	OK           int       `json:"ok"`
	WallS        float64   `json:"wall_s"`
	Aggregate    float64   `json:"aggregate_tps"`
	TTFT         []float64 `json:"ttft_ms"`
	Decode       []float64 `json:"decode_tps"`
	TokPerUpdate []float64 `json:"tokens_per_update"`
	Cached       []float64 `json:"cached_tokens"`
}

type benchDoc struct {
	Schema        int            `json:"schema"`
	Version       string         `json:"betterbench_version"`
	CorpusVersion string         `json:"corpus_version"`
	Config        benchDocConfig `json:"config"`
	Env           struct {
		Endpoint    string         `json:"endpoint"`
		Model       string         `json:"model"`
		Timestamp   string         `json:"timestamp"`
		Categories  []string       `json:"categories"`
		MaxModelLen *int           `json:"max_model_len"`
		Notes       map[string]any `json:"notes"`
	} `json:"env"`
	Single      map[string][]benchRec `json:"single_stream,omitempty"`
	Prefill     []benchPreRow         `json:"prefill,omitempty"`
	Concurrency []benchConcRow        `json:"concurrency,omitempty"`
}

type benchSpec struct {
	Cfg    BenchCfg
	Base   string
	Key    string
	Model  string
	Body   obj
	MaxCtx int
	Notes  map[string]any
}

type benchSink struct {
	step func(line string)
	note func(line string)
}

const (
	benchDefaultPasses = 20
	benchPrefillMax    = 16
	benchPrefillMargin = 256
)

var (
	benchDefaultDepths = []int{2000, 8000, 16000, 32000, 64000}
	benchLevels        = []int{1, 2, 4, 8}
)

type benchPlanNums struct{ warmup, passes, preWarm, preRuns, concReqs int }

func planNums(b BenchCfg) benchPlanNums {
	if b.Quick {
		return benchPlanNums{warmup: 1, passes: 5, preWarm: 1, preRuns: 3, concReqs: 16}
	}
	p := benchDefaultPasses
	if b.Passes > 0 {
		p = b.Passes
	}
	return benchPlanNums{warmup: 3, passes: p, preWarm: 2, preRuns: 8, concReqs: 48}
}

func (b BenchCfg) categoryList() []string {
	if len(b.Categories) == 0 {
		return benchCategories
	}
	want := map[string]bool{}
	for _, c := range b.Categories {
		want[c] = true
	}
	var out []string
	for _, c := range benchCategories {
		if want[c] {
			out = append(out, c)
		}
	}
	return out
}

func (b BenchCfg) depthList() []int {
	if len(b.Depths) > 0 {
		return b.Depths
	}
	return benchDefaultDepths
}

func plannedSteps(b BenchCfg) int {
	n := 0
	if b.Decode {
		n += len(b.categoryList())
	}
	if b.Prefill {
		n += len(b.depthList())
	}
	if b.Concurrency {
		n += len(benchLevels)
	}
	return n
}

type failGuard struct {
	mu   sync.Mutex
	runs int
}

func (g *failGuard) seen(r benchRec) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if r.OK {
		g.runs = 0
		return nil
	}
	if r.Error == "stopped" {
		return nil
	}
	g.runs++
	if g.runs >= 3 {
		return fmt.Errorf("the engine failed three requests in a row: %s", r.Error)
	}
	return nil
}

func (s benchSpec) body(msgs []obj, maxTokens int, temp *float64) obj {
	b := obj{"model": s.Model, "messages": msgs, "max_tokens": maxTokens, "stream": true, "stream_options": obj{"include_usage": true}}
	for k, v := range s.Body {
		b[k] = v
	}
	if temp != nil {
		b["temperature"] = *temp
	}
	return b
}

func medianOf(v []float64) float64 { return pct(v, 50) }

func vals(recs []benchRec, f func(benchRec) *float64) []float64 {
	out := []float64{}
	for _, r := range recs {
		if !r.OK {
			continue
		}
		if p := f(r); p != nil && *p != 0 {
			out = append(out, *p)
		}
	}
	return out
}

func runBench(ctx context.Context, s benchSpec, sink benchSink) (*benchDoc, error) {
	cl := newBenchClient(s.Base, s.Key)
	n := planNums(s.Cfg)
	cats := s.Cfg.categoryList()
	doc := &benchDoc{Schema: 2, Version: benchVersion, CorpusVersion: benchCorpusVersion}
	cfg := &doc.Config
	cfg.Temperature, cfg.TopP, cfg.Warmup, cfg.Runs, cfg.UniqueNonce = 0.7, 0.95, n.warmup, n.passes, true
	k := 20
	cfg.TopK = &k
	if v, ok := s.Body["temperature"].(float64); ok {
		cfg.Temperature = v
	}
	if v, ok := s.Body["top_p"].(float64); ok {
		cfg.TopP = v
	}
	if v, ok := s.Body["top_k"].(int); ok {
		cfg.TopK = &v
	}
	if v, ok := s.Body["seed"].(int64); ok {
		cfg.Seed = &v
	}
	cfg.Greedy = cfg.Temperature == 0
	cfg.RunSingle, cfg.RunPrefill, cfg.RunConc = s.Cfg.Decode, s.Cfg.Prefill, s.Cfg.Concurrency
	cfg.ConcLevels, cfg.ConcRequests = benchLevels, n.concReqs
	cfg.PrefillDepths, cfg.PrefillRuns, cfg.PrefillWarmup = s.Cfg.depthList(), n.preRuns, n.preWarm
	cfg.PrefillMaxTokens, cfg.PrefillCtxMargin = benchPrefillMax, benchPrefillMargin
	if s.MaxCtx > 0 {
		v := s.MaxCtx
		cfg.MaxModelLen = &v
		doc.Env.MaxModelLen = &v
	}
	cfg.Weights, cfg.Conf, cfg.TimeoutS = benchWeights, 0.95, cl.timeout.Seconds()
	extra := obj{}
	for k, v := range s.Body {
		switch k {
		case "temperature", "top_p", "top_k", "seed":
		default:
			extra[k] = v
		}
	}
	if len(extra) > 0 {
		cfg.ExtraBody = extra
	}
	doc.Env.Endpoint, doc.Env.Model, doc.Env.Timestamp, doc.Env.Notes = s.Base, s.Model, time.Now().Format(time.RFC3339), s.Notes
	if s.Cfg.Decode {
		doc.Env.Categories = cats
	}
	guard := &failGuard{}
	stopped := func() error {
		if ctx.Err() != nil {
			return context.Canceled
		}
		return nil
	}

	if s.Cfg.Decode {
		doc.Single = map[string][]benchRec{}
		for _, cat := range cats {
			prompts := benchCorpus[cat]
			sink.step(fmt.Sprintf("[single] %s: warmup %d + %d runs", cat, n.warmup, n.passes))
			for i := 0; i < n.warmup; i++ {
				p := prompts[i%len(prompts)]
				r := cl.stream(ctx, s.body(withNonce(p.Messages, benchNonceAt(cfg.Seed, cat+"/warm", i)), p.MaxTokens, nil), cat, p.ID)
				if err := stopped(); err != nil {
					return doc, err
				}
				if err := guard.seen(r); err != nil {
					return doc, err
				}
			}
			var recs []benchRec
			for i := 0; i < n.passes; i++ {
				p := prompts[i%len(prompts)]
				r := cl.stream(ctx, s.body(withNonce(p.Messages, benchNonceAt(cfg.Seed, cat, i)), p.MaxTokens, nil), cat, p.ID)
				if err := stopped(); err != nil {
					doc.Single[cat] = recs
					return doc, err
				}
				if err := guard.seen(r); err != nil {
					doc.Single[cat] = recs
					return doc, err
				}
				recs = append(recs, r)
				if r.OK {
					sink.note(fmt.Sprintf("  %s %d/%d: %.1f tok/s, first token %.0f ms", cat, i+1, n.passes, derefOr(r.DecodeTPS, 0), derefOr(r.TTFT, 0)))
				} else {
					sink.note(fmt.Sprintf("  ! %s %d/%d: %s", cat, i+1, n.passes, r.Error))
				}
			}
			doc.Single[cat] = recs
		}
	}

	if s.Cfg.Prefill {
		for _, depth := range s.Cfg.depthList() {
			row := benchPreRow{Depth: depth, Prompt: []float64{}, TTFT: []float64{}, PP: []float64{}, TokPerUpdate: []float64{}, Cached: []float64{}}
			need := depth + benchPrefillMax + benchPrefillMargin
			if s.MaxCtx > 0 && need > s.MaxCtx {
				sink.step(fmt.Sprintf("[prefill] skip depth ~%d tok: needs ~%d tok, the window is %d", depth, need, s.MaxCtx))
				row.Skipped, row.Reason = true, fmt.Sprintf("exceeds the window of %d tokens (needs about %d)", s.MaxCtx, need)
				doc.Prefill = append(doc.Prefill, row)
				continue
			}
			sink.step(fmt.Sprintf("[prefill] depth ~%d tok: warmup %d + %d runs", depth, n.preWarm, n.preRuns))
			var recs []benchRec
			rejected := false
			for i := 0; i < n.preWarm+n.preRuns; i++ {
				zero := 0.0
				r := cl.stream(ctx, s.body(prefillMessages(depth, benchNonceAt(cfg.Seed, fmt.Sprintf("pp%d", depth), i)), benchPrefillMax, &zero), "prefill", fmt.Sprintf("pp%d", depth))
				if err := stopped(); err != nil {
					return doc, err
				}
				if !r.OK && isContextError(r.Error) {
					rejected = true
					break
				}
				if err := guard.seen(r); err != nil {
					return doc, err
				}
				if i >= n.preWarm {
					recs = append(recs, r)
					if r.OK {
						sink.note(fmt.Sprintf("  depth %d, run %d/%d: %.0f tok/s on %.0f prompt tokens", depth, i-n.preWarm+1, n.preRuns, derefOr(r.PPTPS, 0), derefOr(r.PromptTokens, 0)))
					} else {
						sink.note(fmt.Sprintf("  ! depth %d: %s", depth, r.Error))
					}
				}
			}
			if rejected {
				row.Skipped, row.Reason = true, "the engine refused it: longer than its window"
				doc.Prefill = append(doc.Prefill, row)
				sink.note(fmt.Sprintf("  depth ~%d skipped: the engine says it is longer than its window", depth))
				continue
			}
			row.Prompt = vals(recs, func(r benchRec) *float64 { return r.PromptTokens })
			row.TTFT = vals(recs, func(r benchRec) *float64 { return r.TTFT })
			row.PP = vals(recs, func(r benchRec) *float64 { return r.PPTPS })
			row.TokPerUpdate = vals(recs, func(r benchRec) *float64 { return r.TokensPerUpdate })
			row.Cached = vals(recs, func(r benchRec) *float64 { return r.CachedTokens })
			for _, r := range recs {
				if !r.OK {
					row.Failed++
				}
			}
			doc.Prefill = append(doc.Prefill, row)
		}
	}

	if s.Cfg.Concurrency {
		var flat []benchPrompt
		for _, c := range cats {
			flat = append(flat, benchCorpus[c]...)
		}
		for _, level := range benchLevels {
			sink.step(fmt.Sprintf("[concurrency] level %d: %d requests", level, n.concReqs))
			recs := make([]benchRec, n.concReqs)
			sem := make(chan struct{}, level)
			var wg sync.WaitGroup
			t0 := time.Now()
		launch:
			for i := 0; i < n.concReqs; i++ {
				select {
				case sem <- struct{}{}:
				case <-ctx.Done():
					break launch
				}
				wg.Add(1)
				go func(i int) {
					defer wg.Done()
					defer func() { <-sem }()
					p := flat[i%len(flat)]
					recs[i] = cl.stream(ctx, s.body(withNonce(p.Messages, benchNonceAt(cfg.Seed, fmt.Sprintf("conc%d", level), i)), p.MaxTokens, nil), p.ID, p.ID)
				}(i)
			}
			wg.Wait()
			if err := stopped(); err != nil {
				return doc, err
			}
			wall := time.Since(t0).Seconds()
			row := benchConcRow{Level: level, Requests: len(recs), WallS: wall}
			var comp float64
			for _, r := range recs {
				if r.OK {
					row.OK++
					comp += derefOr(r.CompletionTokens, float64(r.NChunks))
				}
			}
			if row.OK == 0 {
				first := ""
				for _, r := range recs {
					if r.Error != "" {
						first = r.Error
						break
					}
				}
				return doc, fmt.Errorf("every request at %d at a time failed: %s", level, first)
			}
			if wall > 0 {
				row.Aggregate = comp / wall
			}
			row.TTFT = vals(recs, func(r benchRec) *float64 { return r.TTFT })
			row.Decode = vals(recs, func(r benchRec) *float64 { return r.DecodeTPS })
			row.TokPerUpdate = vals(recs, func(r benchRec) *float64 { return r.TokensPerUpdate })
			row.Cached = vals(recs, func(r benchRec) *float64 { return r.CachedTokens })
			doc.Concurrency = append(doc.Concurrency, row)
			sink.note(fmt.Sprintf("  %d at a time: %.0f tok/s together, %.1f tok/s each", level, row.Aggregate, medianOf(row.Decode)))
		}
	}
	return doc, nil
}
