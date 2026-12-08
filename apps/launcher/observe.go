package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"
)

const obsKeep = 200

type ctxFileObs struct {
	Path      string `json:"path"`
	Chars     int    `json:"chars"`
	SHA8      string `json:"sha8"`
	FirstLine string `json:"first_line"`
}

type reqObs struct {
	Seq          int          `json:"seq"`
	Time         string       `json:"time"`
	ID           string       `json:"id"`
	Messages     int          `json:"messages"`
	SystemChars  int          `json:"system_chars"`
	ContextFiles []ctxFileObs `json:"context_files"`
}

var projInstructions = regexp.MustCompile(`(?s)<project_instructions path="([^"]*)">\n(.*?)\n</project_instructions>`)

func textSHA8(text string) string {
	h := sha256.Sum256([]byte(strings.TrimRight(text, " \t\r\n")))
	return hex.EncodeToString(h[:])[:8]
}

func observedSystemText(req obj) (string, int) {
	var sb strings.Builder
	msgs := asList(req["messages"])
	for _, m := range msgs {
		o := asObj(m)
		role := str(o["role"])
		if role != "system" && role != "developer" {
			continue
		}
		switch c := o["content"].(type) {
		case string:
			sb.WriteString(c)
		case []any:
			for _, p := range c {
				if po := asObj(p); po != nil {
					sb.WriteString(str(po["text"]))
				}
			}
		}
		sb.WriteString("\n")
	}
	return sb.String(), len(msgs)
}

func observeRequest(req obj) (systemChars, messages int, files []ctxFileObs) {
	sys, n := observedSystemText(req)
	files = []ctxFileObs{}
	for _, m := range projInstructions.FindAllStringSubmatch(sys, -1) {
		first := strings.TrimSpace(strings.SplitN(m[2], "\n", 2)[0])
		if len(first) > 80 {
			first = first[:80]
		}
		files = append(files, ctxFileObs{Path: m[1], Chars: len([]rune(strings.TrimRight(m[2], " \t\r\n"))), SHA8: textSHA8(m[2]), FirstLine: first})
	}
	return len([]rune(sys)), n, files
}

type obsRing struct {
	mu   sync.Mutex
	seq  int
	recs []reqObs
}

var observed = &obsRing{}

func (o *obsRing) add(id string, sysChars, msgs int, files []ctxFileObs) reqObs {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.seq++
	if id == "" {
		id = fmt.Sprintf("o%d", o.seq)
	}
	r := reqObs{Seq: o.seq, Time: time.Now().Format("2006-01-02 15:04:05"), ID: id, Messages: msgs, SystemChars: sysChars, ContextFiles: files}
	o.recs = append(o.recs, r)
	if len(o.recs) > obsKeep {
		o.recs = o.recs[len(o.recs)-obsKeep:]
	}
	return r
}

func (o *obsRing) snapshot() []reqObs {
	o.mu.Lock()
	defer o.mu.Unlock()
	return append([]reqObs{}, o.recs...)
}

func observeLine(r reqObs) string {
	if len(r.ContextFiles) == 0 {
		return fmt.Sprintf("observed %s: %d messages; system %d chars; context files: none", r.ID, r.Messages, r.SystemChars)
	}
	parts := make([]string, 0, len(r.ContextFiles))
	for _, f := range r.ContextFiles {
		parts = append(parts, fmt.Sprintf("%s %d chars sha %s (%q)", f.Path, f.Chars, f.SHA8, f.FirstLine))
	}
	return fmt.Sprintf("observed %s: %d messages; system %d chars; context files: %s", r.ID, r.Messages, r.SystemChars, strings.Join(parts, "; "))
}

func (p *Proxy) observe(req obj) {
	sysChars, msgs, files := observeRequest(req)
	log.Print(observeLine(observed.add("", sysChars, msgs, files)))
}

func serveObserved(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(obj{"observed": observed.snapshot()})
}
