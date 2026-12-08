package main

import (
	"log"
	"net/http"
	"net/url"
	"sync"
	"time"
)

const (
	byeGrace    = 10 * time.Second
	silentLimit = 5 * time.Minute
)

type windowWatch struct {
	mu     sync.Mutex
	on     bool
	seen   time.Time
	bye    time.Time
	told   bool
	busy   func() bool
	end    func()
	notice func()
	now    func() time.Time
	ended  bool
}

func newWatch(busy func() bool, end, notice func()) *windowWatch {
	return &windowWatch{on: true, seen: time.Now(), busy: busy, end: end, notice: notice, now: time.Now}
}

func (w *windowWatch) touch() {
	if w == nil {
		return
	}
	w.mu.Lock()
	w.seen, w.bye, w.told = w.now(), time.Time{}, false
	w.mu.Unlock()
}

func (w *windowWatch) closing() {
	if w == nil {
		return
	}
	w.mu.Lock()
	w.bye = w.now()
	w.mu.Unlock()
}

func (w *windowWatch) disable() {
	if w == nil {
		return
	}
	w.mu.Lock()
	w.on = false
	w.mu.Unlock()
}

func (w *windowWatch) tick() {
	if w == nil {
		return
	}
	w.mu.Lock()
	if !w.on || w.ended {
		w.mu.Unlock()
		return
	}
	now := w.now()
	gone := (!w.bye.IsZero() && now.Sub(w.bye) >= byeGrace) || now.Sub(w.seen) >= silentLimit
	if !gone {
		w.mu.Unlock()
		return
	}
	if w.busy() {
		told := w.told
		w.told = true
		w.mu.Unlock()
		if !told && w.notice != nil {
			w.notice()
		}
		return
	}
	w.ended = true
	w.mu.Unlock()
	w.end()
}

func (u *UI) bye(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost || !u.hostOK(r) {
		writeErr(w, http.StatusForbidden, "not for this request", "bye")
		return
	}
	ou, err := url.Parse(r.Header.Get("Origin"))
	if r.Header.Get("Origin") == "" || err != nil || ou.Host != r.Host {
		writeErr(w, http.StatusForbidden, "only this launcher's own page may say it is closing", "bye")
		return
	}
	if u.watch != nil {
		log.Println("the page says its window is closing")
	}
	u.watch.closing()
	w.WriteHeader(http.StatusNoContent)
}
