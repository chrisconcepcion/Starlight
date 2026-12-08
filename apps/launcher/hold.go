package main

import (
	"bytes"
	"io"
	"net/http"
	"strings"
	"time"
)

func poolExhausted(body []byte) (string, bool) {
	o, err := decodeJSON(body)
	if err != nil {
		return "", false
	}
	e := asObj(o["error"])
	if e == nil || str(e["code"]) != "pool_exhausted" {
		return "", false
	}
	return str(e["message"]), true
}

func holdDelay(n int, poll time.Duration) time.Duration {
	d := 250 * time.Millisecond << min(max(n-1, 0), 3)
	if d > poll {
		d = poll
	}
	return d
}

type holdTransport struct {
	base http.RoundTripper
	p    *Proxy
}

func (h *holdTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Method != http.MethodPost || !strings.HasSuffix(req.URL.Path, "/chat/completions") || req.GetBody == nil || h.p.holdLimit <= 0 {
		return h.base.RoundTrip(req)
	}
	start := time.Now()
	asked := 0
	for {
		resp, err := h.base.RoundTrip(req)
		if err != nil || resp.StatusCode != http.StatusTooManyRequests {
			switch {
			case err != nil && asked > 0 && req.Context().Err() != nil:
				h.p.stats.event("", "pool_hold_client_left", "the client of a held request left after "+time.Since(start).Round(100*time.Millisecond).String()+": it is not asked again")
			case err == nil && asked > 0:
				h.p.stats.event("", "pool_hold_answered", "a request waited "+time.Since(start).Round(100*time.Millisecond).String()+" for the earlier request of its key (the engine had said its share was full "+itoa(int64(asked))+" time(s)); the engine took it, status "+itoa(int64(resp.StatusCode)))
			}
			return resp, err
		}
		first, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
		msg, full := poolExhausted(first)
		if !full {
			resp.Body = joined{io.MultiReader(bytes.NewReader(first), resp.Body), resp.Body}
			return resp, nil
		}
		if time.Since(start) >= h.p.holdLimit {
			_ = resp.Body.Close()
			h.p.stats.event("", "pool_hold_gave_up", "a request waited "+h.p.holdLimit.String()+" for its key's share to have room and the engine still said: "+shorten(msg, 160)+"; the engine's 429 goes to the client")
			resp.Body = io.NopCloser(bytes.NewReader(first))
			return resp, nil
		}
		_ = resp.Body.Close()
		body, gerr := req.GetBody()
		if gerr != nil {
			resp.Body = io.NopCloser(bytes.NewReader(first))
			return resp, nil
		}
		if asked == 0 {
			h.p.stats.event("", "pool_hold", "the engine said a key's share is full ("+shorten(msg, 160)+"): the request is held and asked again until the key's earlier request has ended (up to "+h.p.holdLimit.String()+")")
		}
		asked++
		delay := holdDelay(asked, h.p.holdPoll)
		if left := h.p.holdLimit - time.Since(start); delay > left {
			delay = left
		}
		t := time.NewTimer(delay)
		select {
		case <-req.Context().Done():
			t.Stop()
			_ = body.Close()
			h.p.stats.event("", "pool_hold_client_left", "the client of a held request left after "+time.Since(start).Round(100*time.Millisecond).String()+": it is not asked again")
			return nil, req.Context().Err()
		case <-t.C:
		}
		req = req.Clone(req.Context())
		req.Body = body
	}
}
