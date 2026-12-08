package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const keepAliveText = "starlight-launcher is waiting for the engine"

type keepAlive struct {
	stop    chan struct{}
	done    chan struct{}
	once    sync.Once
	seen    atomic.Int64
	counted bool
}

func (p *Proxy) newKeepAlive(r *http.Request, every time.Duration, ping func()) *keepAlive {
	k := &keepAlive{stop: make(chan struct{}), done: make(chan struct{})}
	k.touch()
	limit := p.keepAliveLimit
	if every <= 0 {
		close(k.done)
		return k
	}
	go func() {
		defer close(k.done)
		t := time.NewTicker(every)
		defer t.Stop()
		for {
			select {
			case <-k.stop:
				return
			case <-r.Context().Done():
				return
			case <-t.C:
				if limit > 0 && time.Since(time.Unix(0, k.seen.Load())) > limit {
					return
				}
				ping()
				if !k.counted {
					k.counted = true
					p.stats.count("keepalive_requests")
				}
			}
		}
	}()
	return k
}

func (k *keepAlive) touch() { k.seen.Store(time.Now().UnixNano()) }

func (k *keepAlive) end() {
	k.once.Do(func() { close(k.stop) })
	<-k.done
}

func eventBody(body []byte, status int) string {
	if o, err := decodeJSON(body); err == nil && o["error"] != nil {
		b, _ := json.Marshal(o)
		return string(b)
	}
	msg := strings.Join(strings.Fields(string(body)), " ")
	if len(msg) > 500 {
		msg = msg[:500]
	}
	if msg == "" {
		msg = "the engine answered with status " + itoa(int64(status))
	}
	b, _ := json.Marshal(obj{"error": obj{"message": msg, "type": "proxy_error", "code": "engine_error"}})
	return string(b)
}
