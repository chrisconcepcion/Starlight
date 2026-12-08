package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

const (
	capCountTimeout  = 3 * time.Second
	capFirstLookDiv  = 16
	capMaxStepDiv    = 16
	capMinStepDiv    = 100
	capCountPathPart = "/v1/messages/count_tokens"
)

type capMeter struct {
	tokens int
	guess  int
	count  func(text string) (int, bool)

	next    int
	counted int
	lastN   int
	lastT   int
	dead    bool
}

func newCapMeter(cfg RepairCfg) *capMeter {
	m := &capMeter{guess: cfg.runawayChars(), tokens: cfg.RunawayTokens}
	if m.guess <= 0 {
		return &capMeter{}
	}
	m.next = m.guess / capFirstLookDiv
	return m
}

func (m *capMeter) on() bool { return m != nil && m.guess > 0 && m.tokens > 0 }

func (m *capMeter) lowered() {
	if !m.on() {
		return
	}
	m.tokens = lowerTryCap(m.tokens)
	m.guess = lowerTryCap(m.guess)
	if m.guess < 1 {
		m.guess = 1
	}
	m.next = m.guess / capFirstLookDiv
}

func (m *capMeter) over(thinking []rune) bool {
	if !m.on() {
		return false
	}
	n := len(thinking)
	if m.count == nil || m.dead {
		return n >= m.guess
	}
	if n < m.next {
		return false
	}
	t, ok := m.count(string(thinking))
	if !ok {
		m.dead = true
		return n >= m.guess
	}
	m.counted++
	m.lastN, m.lastT = n, t
	if t >= m.tokens {
		return true
	}
	if t < 1 {
		t = 1
	}
	left := float64(m.tokens-t) * float64(n) / float64(t)
	step := int(left / 2)
	if hi := m.guess / capMaxStepDiv; step > hi {
		step = hi
	}
	if lo := m.guess / capMinStepDiv; step < lo {
		step = lo
	}
	if step < 1 {
		step = 1
	}
	m.next = n + step
	return false
}

func (m *capMeter) how() string {
	if m.counted > 0 && !m.dead {
		return fmt.Sprintf("counted by the engine: %d tokens in %d characters, %.2f characters a token", m.lastT, m.lastN, float64(m.lastN)/float64(maxInt(m.lastT, 1)))
	}
	return fmt.Sprintf("estimated from characters at %.0f a token: the engine could not count", runawayCharsPerToken)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func (cc *chatCtx) tokenCounter(ctx context.Context, model string) func(string) (int, bool) {
	return func(text string) (int, bool) {
		b, err := json.Marshal(obj{"model": model, "messages": []obj{{"role": "user", "content": text}}})
		if err != nil {
			return 0, false
		}
		cctx, cancel := context.WithTimeout(ctx, capCountTimeout)
		defer cancel()
		hreq, err := http.NewRequestWithContext(cctx, http.MethodPost, cc.p.upstream.String()+capCountPathPart, bytes.NewReader(b))
		if err != nil {
			return 0, false
		}
		copyHeaders(hreq.Header, cc.hdr)
		hreq.Header.Set("Content-Type", "application/json")
		resp, err := cc.p.client.Do(hreq)
		if err != nil {
			return 0, false
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return 0, false
		}
		var out struct {
			InputTokens int `json:"input_tokens"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.InputTokens <= 0 {
			return 0, false
		}
		return out.InputTokens, true
	}
}
