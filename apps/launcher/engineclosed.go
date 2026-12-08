package main

import (
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

var closedPauses = []time.Duration{100 * time.Millisecond, 200 * time.Millisecond, 400 * time.Millisecond, 800 * time.Millisecond, time.Second, time.Second}

const closedAtOnceWithin = 10 * time.Second

type engineClosedError struct {
	tries int
	last  error
}

func (e *engineClosedError) Error() string {
	return fmt.Sprintf("the other side closed the connection at once with no answer, %d new connections in a row (%s)", e.tries, shorten(e.last.Error(), 160))
}

func (e *engineClosedError) Unwrap() error { return e.last }

func closedAtOnce(err error, took time.Duration) bool {
	if err == nil || took > closedAtOnceWithin {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, net.ErrClosed) {
		return true
	}
	s := err.Error()
	for _, w := range []string{"connection reset by peer", "broken pipe", "use of closed network connection", "forcibly closed by the remote host", "server closed idle connection"} {
		if strings.Contains(s, w) {
			return true
		}
	}
	return false
}

func replayable(r *http.Request) bool {
	return r.Body == nil || r.Body == http.NoBody || r.GetBody != nil
}

func replay(r *http.Request) (*http.Request, error) {
	c := r.Clone(r.Context())
	if r.GetBody != nil {
		b, err := r.GetBody()
		if err != nil {
			return nil, err
		}
		c.Body = b
	}
	return c, nil
}

type closedRetry struct {
	base   http.RoundTripper
	stats  *Stats
	pauses []time.Duration
}

func (c *closedRetry) event(kind, detail string) {
	if c.stats != nil {
		c.stats.event("", kind, detail)
	}
}

func (c *closedRetry) RoundTrip(req *http.Request) (*http.Response, error) {
	if !replayable(req) {
		return c.base.RoundTrip(req)
	}
	tries := 0
	for {
		t0 := time.Now()
		resp, err := c.base.RoundTrip(req)
		if err == nil {
			if tries > 0 {
				c.event("engine_closed_then_answered", fmt.Sprintf("the engine closed %d new connection(s) at once and answered the request on the next one: the person never knew", tries))
			}
			return resp, nil
		}
		if !closedAtOnce(err, time.Since(t0)) || req.Context().Err() != nil {
			return nil, err
		}
		tries++
		why := ""
		if tries == 1 {
			why = "; the Flash engine built before does this to every connection numbered 1024 or more, and a long chat takes it past 1,000 open files (ls /proc/<engine pid>/fd | wc -l)"
		}
		c.event("engine_closed_connection", fmt.Sprintf("the engine closed a new connection at once with no answer (try %d of %d: %s); the request is asked again on a new one%s", tries, len(c.pauses)+1, shorten(err.Error(), 140), why))
		if tries > len(c.pauses) {
			return nil, c.giveUp(req, tries, err)
		}
		t := time.NewTimer(c.pauses[tries-1])
		select {
		case <-req.Context().Done():
			t.Stop()
			return nil, req.Context().Err()
		case <-t.C:
		}
		next, gerr := replay(req)
		if gerr != nil {
			return nil, err
		}
		req = next
	}
}

func (c *closedRetry) giveUp(req *http.Request, tries int, last error) error {
	e := &engineClosedError{tries: tries, last: last}
	c.event("engine_closed_gave_up", fmt.Sprintf("the engine closed %d new connections in a row at once with no answer; the request %s %s was not answered (the person gets an error)", tries, req.Method, req.URL.Path))
	if c.stats != nil && c.stats.fails != nil {
		c.stats.fails.add(Failure{
			Time: time.Now(), Kind: "engine_closed", Class: "chat",
			Detail: fmt.Sprintf("the engine closed %d new connections in a row at once, with no answer and nothing read (last: %s); the request was %s %s.  The Flash engine built before does this to every connection numbered 1024 or more, and a long chat takes it past 1,000 open files",
				tries, shorten(last.Error(), 160), req.Method, req.URL.Path),
			Outcome: fmt.Sprintf("not answered: the request was asked on %d new connections and the engine closed each one; the person got an error (502) and the client asks again", tries),
			Attempt: tries,
		})
	}
	return e
}
