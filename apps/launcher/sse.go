package main

import (
	"bufio"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

func readSSE(r io.Reader, fn func(data string, isComment bool) error) error {
	br := bufio.NewReaderSize(r, 1<<20)
	var data []string
	flush := func() error {
		if len(data) == 0 {
			return nil
		}
		d := strings.Join(data, "\n")
		data = data[:0]
		return fn(d, false)
	}
	for {
		line, err := br.ReadString('\n')
		line = strings.TrimRight(line, "\r\n")
		switch {
		case line == "":
			if e := flush(); e != nil {
				return e
			}
		case strings.HasPrefix(line, ":"):
			if e := fn(strings.TrimSpace(line[1:]), true); e != nil {
				return e
			}
		case strings.HasPrefix(line, "data:"):
			data = append(data, strings.TrimPrefix(strings.TrimPrefix(line, "data:"), " "))
		default:
		}
		if err != nil {
			if e := flush(); e != nil {
				return e
			}
			if err == io.EOF {
				return nil
			}
			return err
		}
	}
}

type sseWriter struct {
	w http.ResponseWriter
	f http.Flusher

	mu   sync.Mutex
	last time.Time
	done bool
}

func newSSEWriter(w http.ResponseWriter) *sseWriter {
	f, _ := w.(http.Flusher)
	return &sseWriter{w: w, f: f}
}

func (s *sseWriter) data(payload string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, err := io.WriteString(s.w, "data: "+payload+"\n\n"); err != nil {
		return err
	}
	if payload == "[DONE]" {
		s.done = true
	}
	s.last = time.Now()
	if s.f != nil {
		s.f.Flush()
	}
	return nil
}

func (s *sseWriter) comment(text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.write(": " + text + "\n\n")
}

func (s *sseWriter) quiet(d time.Duration, text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.last.IsZero() && time.Since(s.last) < d {
		return
	}
	s.write(": " + text + "\n\n")
}

func (s *sseWriter) write(line string) {
	if s.done {
		return
	}
	_, _ = io.WriteString(s.w, line)
	s.last = time.Now()
	if s.f != nil {
		s.f.Flush()
	}
}
