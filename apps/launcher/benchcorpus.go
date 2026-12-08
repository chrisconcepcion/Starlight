package main

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	mrand "math/rand"
	"strings"
)

//go:embed benchcorpus_v1/*.jsonl
var benchCorpusFiles embed.FS

const benchCorpusVersion = "v1"

type benchPrompt struct {
	ID        string
	MaxTokens int
	Messages  []obj
}

var benchCategories = []string{"chat", "code", "file_edit", "json", "math", "prose", "reasoning", "summarization"}

var benchWeights = map[string]float64{"code": 0.30, "reasoning": 0.20, "prose": 0.15, "json": 0.15, "file_edit": 0.10, "summarization": 0.10}

var benchCorpus = mustLoadBenchCorpus()

func mustLoadBenchCorpus() map[string][]benchPrompt {
	out, err := loadBenchCorpus(benchCorpusFiles)
	if err != nil {
		panic("the benchmark prompts are broken: " + err.Error())
	}
	return out
}

func loadBenchCorpus(fsys embed.FS) (map[string][]benchPrompt, error) {
	out := map[string][]benchPrompt{}
	for _, cat := range benchCategories {
		raw, err := fsys.ReadFile("benchcorpus_v1/" + cat + ".jsonl")
		if err != nil {
			return nil, err
		}
		sc := bufio.NewScanner(bytes.NewReader(raw))
		sc.Buffer(make([]byte, 0, 1<<16), 1<<22)
		for n := 1; sc.Scan(); n++ {
			line := strings.TrimSpace(sc.Text())
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			var p struct {
				ID        string `json:"id"`
				MaxTokens int    `json:"max_tokens"`
				Messages  []obj  `json:"messages"`
			}
			if err := json.Unmarshal([]byte(line), &p); err != nil {
				return nil, fmt.Errorf("%s.jsonl line %d: %w", cat, n, err)
			}
			if p.ID == "" || p.MaxTokens <= 0 || len(p.Messages) == 0 {
				return nil, fmt.Errorf("%s.jsonl line %d: a prompt needs an id, max_tokens and messages", cat, n)
			}
			out[cat] = append(out[cat], benchPrompt{ID: p.ID, MaxTokens: p.MaxTokens, Messages: p.Messages})
		}
		if err := sc.Err(); err != nil {
			return nil, err
		}
		if len(out[cat]) == 0 {
			return nil, fmt.Errorf("%s.jsonl holds no prompts", cat)
		}
	}
	return out, nil
}

func benchNonce() string {
	var b [4]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("%08x", mrand.Uint32())
	}
	return hex.EncodeToString(b[:])
}

func benchNonceAt(seed *int64, stage string, i int) string {
	if seed == nil {
		return benchNonce()
	}
	sum := sha256.Sum256([]byte(fmt.Sprintf("bb|%d|%s|%d", *seed, stage, i)))
	return hex.EncodeToString(sum[:4])
}

func benchTag(nonce string) string { return "[bb:" + nonce + "] " }

func withNonce(msgs []obj, nonce string) []obj {
	out := make([]obj, len(msgs))
	for i, m := range msgs {
		c := obj{}
		for k, v := range m {
			c[k] = v
		}
		out[i] = c
	}
	for _, m := range out {
		if m["role"] == "user" {
			m["content"] = benchTag(nonce) + fmt.Sprint(m["content"])
			return out
		}
	}
	return append([]obj{{"role": "user", "content": strings.TrimSpace(benchTag(nonce))}}, out...)
}

const prefillParagraph = "In distributed systems the tension between consistency, availability, and " +
	"partition tolerance shapes almost every design decision. A service that " +
	"prioritizes strong consistency may reject writes during a network split, " +
	"while an available-first design accepts them and reconciles later. Caches, " +
	"replication logs, quorums, and vector clocks are the everyday tools used to " +
	"navigate these trade-offs, and the right choice depends on the workload, the " +
	"cost of a stale read, and how users perceive latency. "

var prefillWords = strings.Fields(prefillParagraph)

func prefillMessages(depth int, nonce string) []obj {
	want := max(64, depth*4)
	var seed int64
	for _, c := range nonce {
		seed = seed*31 + int64(c)
	}
	rng := mrand.New(mrand.NewSource(seed))
	var sb strings.Builder
	for sb.Len() < want {
		sb.WriteString(prefillWords[rng.Intn(len(prefillWords))])
		sb.WriteByte(' ')
	}
	body := sb.String()[:want]
	return []obj{{"role": "user", "content": benchTag(nonce) + "Read the following context, then reply with the single word: ack.\n\n" + body + "\n\nReply with one word: ack."}}
}
