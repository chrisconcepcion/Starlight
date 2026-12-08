package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type BenchCfg struct {
	Decode      bool     `json:"decode"`
	Prefill     bool     `json:"prefill"`
	Concurrency bool     `json:"concurrency"`
	Quick       bool     `json:"quick"`
	Passes      int      `json:"passes"`
	Categories  []string `json:"categories"`
	Depths      []int    `json:"depths"`
}

func defaultBench() BenchCfg { return BenchCfg{Decode: true, Prefill: true, Quick: true} }

var runIDRe = regexp.MustCompile(`^[0-9]{8}-[0-9]{6}(-[A-Za-z0-9_.-]{1,50})?$`)

func (b BenchCfg) validate() error {
	if !b.Decode && !b.Prefill && !b.Concurrency {
		return errors.New("tick at least one thing to measure")
	}
	if b.Passes < 0 || b.Passes > 1000 {
		return errors.New("passes must be 0 (the default, 20) to 1000")
	}
	if len(b.Categories) > len(benchCategories) {
		return errors.New("too many kinds of work")
	}
	for _, c := range b.Categories {
		if _, ok := benchCorpus[c]; !ok {
			return fmt.Errorf("%q is not a kind of work this benchmark has (%s)", c, strings.Join(benchCategories, ", "))
		}
	}
	if len(b.Depths) > 12 {
		return errors.New("at most 12 prefill depths")
	}
	for _, d := range b.Depths {
		if d < 256 || d > 4_000_000 {
			return errors.New("a prefill depth must be between 256 and 4,000,000 tokens")
		}
	}
	return nil
}

type benchMeta struct {
	ID              string      `json:"id"`
	Label           string      `json:"label"`
	State           string      `json:"state"`
	Started         time.Time   `json:"started"`
	Ended           time.Time   `json:"ended,omitempty"`
	Err             string      `json:"err,omitempty"`
	Model           string      `json:"model"`
	Engine          string      `json:"engine"`
	ModelPath       string      `json:"model_path,omitempty"`
	ModelBytes      int64       `json:"model_bytes,omitempty"`
	ModelMd5        string      `json:"model_md5,omitempty"`
	ModelMd5Note    string      `json:"model_md5_note,omitempty"`
	EnginePath      string      `json:"engine_path,omitempty"`
	EngineSha256_16 string      `json:"engine_sha256_16,omitempty"`
	EngineShaNote   string      `json:"engine_sha_note,omitempty"`
	EngineArgs      []string    `json:"engine_args,omitempty"`
	Family          string      `json:"family"`
	Settings        string      `json:"settings"`
	Bench           BenchCfg    `json:"bench"`
	Sampling        SamplingCfg `json:"sampling"`
	Left            []string    `json:"left_out,omitempty"`
	ClientRequests  int         `json:"client_requests"`
	Steps           int         `json:"steps"`
	StepsDone       int         `json:"steps_done"`
	Version         string      `json:"version,omitempty"`
}

type benchRun struct {
	meta   benchMeta
	dir    string
	cancel context.CancelFunc
	lines  []string
	phase  string
	stop   bool
	done   chan struct{}
	pre    int
}

func (r *benchRun) stepLine(line string) {
	r.phase = line
	r.meta.StepsDone++
	if r.meta.StepsDone > r.meta.Steps {
		r.meta.Steps = r.meta.StepsDone
	}
	r.noteLine(line)
}

func (r *benchRun) noteLine(line string) {
	r.lines = append(r.lines, line)
	if len(r.lines) > 300 {
		r.lines = r.lines[len(r.lines)-300:]
	}
}

type Bench struct {
	dir   string
	cfg   func() Config
	eng   *Engine
	px    *Proxy
	stats *Stats

	mu    sync.Mutex
	cur   *benchRun
	gen   int
	hist  []benchEntry
	histG int
	histT time.Time
	sums  map[string]cachedSummary

	probeT   time.Time
	probeErr error
}

type cachedSummary struct {
	mod time.Time
	sum *benchSummary
}

func newBench(dir string, cfg func() Config, eng *Engine, px *Proxy, stats *Stats) *Bench {
	_ = os.MkdirAll(dir, 0o755)
	b := &Bench{dir: dir, cfg: cfg, eng: eng, px: px, stats: stats, histG: -1, sums: map[string]cachedSummary{}}
	b.markInterrupted()
	return b
}

func (b *Bench) markInterrupted() {
	for _, e := range b.runDirs() {
		m, err := readMeta(filepath.Join(b.dir, e))
		if err == nil && m.State == "running" {
			m.State = "interrupted"
			m.Err = "the launcher ended while this run was going"
			_ = writeMeta(filepath.Join(b.dir, e), m)
		}
	}
}

func (b *Bench) runDirs() []string {
	ents, _ := os.ReadDir(b.dir)
	var ids []string
	for _, e := range ents {
		if e.IsDir() && runIDRe.MatchString(e.Name()) {
			ids = append(ids, e.Name())
		}
	}
	sort.Sort(sort.Reverse(sort.StringSlice(ids)))
	return ids
}

func readMeta(dir string) (benchMeta, error) {
	var m benchMeta
	buf, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		return m, err
	}
	return m, json.Unmarshal(buf, &m)
}

func writeMeta(dir string, m benchMeta) error {
	buf, _ := json.MarshalIndent(m, "", " ")
	tmp := filepath.Join(dir, "meta.json.tmp")
	if err := os.WriteFile(tmp, buf, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(dir, "meta.json"))
}

func (m *benchMeta) whatItBooted(c Config, eng *Engine) {
	m.ModelPath, m.EnginePath = c.Engine.Model, c.Engine.Bin
	if fi, err := os.Stat(c.Engine.Model); err == nil {
		m.ModelBytes = fi.Size()
		m.ModelMd5Note = "not held by the page's md5 index at bench start: no hash was taken by this run (a full read of a model this size pushes the engine's pinned tier out of the cache), so the name and the measured size stand and no label is invented"
		if eng != nil && eng.idx != nil {
			if v := eng.idx.lookup(c.Engine.Model, fi, false); v != "" {
				m.ModelMd5 = v
				m.ModelMd5Note = "the md5 the page already holds (its own cache or the bake tool's <file>.md5 sidecar); this run read none of the model to get it"
			}
		}
	} else {
		m.ModelMd5Note = "the model file could not be read at bench start: " + err.Error()
	}
	if h, err := sha256FileShort(c.Engine.Bin); err == nil {
		m.EngineSha256_16 = h
		m.EngineShaNote = "sha256[:16] of the engine program's own bytes, taken at bench start"
	} else {
		m.EngineShaNote = "the engine program could not be hashed at bench start: " + err.Error()
	}
	if eng != nil {
		eng.mu.Lock()
		m.EngineArgs = append([]string(nil), eng.args...)
		eng.mu.Unlock()
	}
}

func sha256FileShort(path string) (string, error) {
	if path == "" {
		return "", errors.New("the config names no engine program")
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil))[:16], nil
}

func (b *Bench) endpoint() (base string, modelID string, err error) {
	c := b.cfg()
	up := b.px.upstream
	if up == nil {
		return "", "", errors.New("no engine address")
	}
	base = strings.TrimRight(up.String(), "/")
	if !b.px.fixed {
		b.eng.mu.Lock()
		st := b.eng.state
		b.eng.mu.Unlock()
		if st != "ready" {
			return "", "", errors.New("start the engine first (the state must be ready)")
		}
		return base + "/v1", c.Engine.ModelID, nil
	}
	cl := &http.Client{Timeout: 5 * time.Second}
	req, _ := http.NewRequest(http.MethodGet, base+"/v1/models", nil)
	if k := c.masterKey(); k != "" {
		req.Header.Set("Authorization", "Bearer "+k)
	}
	resp, e := cl.Do(req)
	if e != nil {
		return "", "", fmt.Errorf("the engine at %s is not reachable: %v", base, e)
	}
	defer resp.Body.Close()
	var out struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	_ = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&out)
	if resp.StatusCode != 200 || len(out.Data) == 0 {
		return "", "", fmt.Errorf("the engine at %s did not list a model (HTTP %d)", base, resp.StatusCode)
	}
	return base + "/v1", out.Data[0].ID, nil
}

func (b *Bench) readiness() error {
	if !b.px.fixed {
		_, _, err := b.endpoint()
		return err
	}
	b.mu.Lock()
	if b.cur != nil && b.cur.meta.State == "running" {
		b.mu.Unlock()
		return nil
	}
	if time.Since(b.probeT) < 10*time.Second && !b.probeT.IsZero() {
		err := b.probeErr
		b.mu.Unlock()
		return err
	}
	b.mu.Unlock()
	_, _, err := b.endpoint()
	b.mu.Lock()
	b.probeT, b.probeErr = time.Now(), err
	b.mu.Unlock()
	return err
}

var slugRe = regexp.MustCompile(`[^A-Za-z0-9_.]+`)

func slug(s string, max int) string {
	s = strings.Trim(slugRe.ReplaceAllString(s, "-"), "-.")
	if len(s) > max {
		s = s[:max]
	}
	return s
}

func benchStart(family string, fields obj) obj {
	mode := "thinking"
	if requestThinkingOff(fields) {
		mode = "non_thinking"
	}
	own, _ := samplingOwn()[family].(obj)
	set, ok := own[mode].(obj)
	if !ok {
		return obj{"temperature": 0.7, "top_p": 0.95, "top_k": 20}
	}
	return obj{"temperature": set["temperature"], "top_p": set["top_p"], "top_k": set["top_k"]}
}

func (b *Bench) Start(label string, bc BenchCfg, s SamplingCfg) (benchMeta, error) {
	if err := bc.validate(); err != nil {
		return benchMeta{}, err
	}
	if err := s.validate(); err != nil {
		return benchMeta{}, err
	}
	if c0 := b.cfg(); c0.Engine.Model == "." || c0.Engine.Bin == "." {
		return benchMeta{}, fmt.Errorf("a benchmark run must name the model file and the engine program it boots: the config names %q and %q, and a receipt that cannot say what it booted is not a receipt", c0.Engine.Model, c0.Engine.Bin)
	}
	base, modelID, err := b.endpoint()
	if err != nil {
		return benchMeta{}, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.cur != nil && b.cur.meta.State == "running" {
		return benchMeta{}, errors.New("a benchmark is already running: stop it first")
	}
	c := b.cfg()
	family := engineFamily(c)
	fields, left := s.fieldsFor(family, programRefuses(c))
	body := benchStart(family, fields)
	for k, v := range fields {
		body[k] = v
	}

	id := time.Now().Format("20060102-150405")
	if sl := slug(label, 24); sl != "" {
		id += "-" + sl
	} else if m := slug(strings.TrimSuffix(filepath.Base(c.Engine.Model), filepath.Ext(c.Engine.Model)), 24); m != "" {
		id += "-" + m
	}
	dir := filepath.Join(b.dir, id)
	for n := 2; ; n++ {
		if _, err := os.Stat(dir); err != nil {
			break
		}
		dir = filepath.Join(b.dir, fmt.Sprintf("%s-%d", id, n))
		if n > 20 {
			return benchMeta{}, errors.New("cannot find a free folder name for this run")
		}
	}
	id = filepath.Base(dir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return benchMeta{}, err
	}

	notes := map[string]any{"launcher": "starlight-launcher", "engine": filepath.Base(c.Engine.Bin), "model_file": filepath.Base(c.Engine.Model),
		"settings": engineSettings(c.Engine), "sampling": s.summary()}
	if label != "" {
		notes["label"] = label
	}
	if sd, ok := body["seed"].(int64); ok {
		notes["repeatable"] = fmt.Sprintf("seed %d: every request carries it and the tag in front of every prompt is made from it, so another run with this seed asks the same questions in the same words (the first-token times of a second run on the same engine process can be a prefix-cache hit; the decode speed is not)", sd)
	}
	spec := benchSpec{Cfg: bc, Base: base, Key: c.masterKey(), Model: modelID, Body: body, MaxCtx: b.px.windowLimit(), Notes: notes}
	ctx, cancel := context.WithCancel(context.Background())
	run := &benchRun{dir: dir, done: make(chan struct{}), pre: b.stats.traffic(), cancel: cancel}
	run.meta = benchMeta{ID: id, Label: label, State: "running", Started: time.Now(), Model: filepath.Base(c.Engine.Model), Engine: filepath.Base(c.Engine.Bin),
		Family: family, Settings: engineSettings(c.Engine), Bench: bc, Sampling: s, Left: left, Steps: plannedSteps(bc), Version: benchVersion}
	run.meta.whatItBooted(c, b.eng)
	b.cur = run
	b.gen++
	_ = writeMeta(dir, run.meta)
	go b.execute(ctx, run, spec)
	return run.meta, nil
}

func (b *Bench) execute(ctx context.Context, run *benchRun, spec benchSpec) {
	logf, _ := os.Create(filepath.Join(run.dir, "progress.log"))
	write := func(line string) {
		if logf != nil {
			_, _ = logf.WriteString(line + "\n")
		}
	}
	sink := benchSink{
		step: func(line string) {
			b.mu.Lock()
			run.stepLine(line)
			b.mu.Unlock()
			write(line)
		},
		note: func(line string) {
			b.mu.Lock()
			run.noteLine(line)
			b.mu.Unlock()
			write(line)
		},
	}
	var (
		doc *benchDoc
		err error
	)
	func() {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("internal error: %v", r)
			}
		}()
		doc, err = runBench(ctx, spec, sink)
	}()
	if doc != nil && (len(doc.Single) > 0 || len(doc.Prefill) > 0 || len(doc.Concurrency) > 0) {
		if buf, e := json.MarshalIndent(doc, "", " "); e == nil {
			tmp := filepath.Join(run.dir, "results.json.tmp")
			if werr := os.WriteFile(tmp, buf, 0o644); werr == nil {
				if rerr := os.Rename(tmp, filepath.Join(run.dir, "results.json")); rerr != nil {
					err = fmt.Errorf("results.json could not be put in place: %v", rerr)
				}
			} else {
				err = fmt.Errorf("results.json could not be written: %v", werr)
			}
		} else {
			err = fmt.Errorf("results.json could not be encoded: %v", e)
		}
	}
	if logf != nil {
		_ = logf.Close()
	}
	b.finish(run, err)
}

func engineSettings(e EngineCfg) string {
	p := []string{"context " + strconv.Itoa(e.MaxContext)}
	if e.KVDtype != "" {
		p = append(p, "cache "+e.KVDtype)
	}
	sp := e.Spec
	if sp == "" {
		sp = "off"
	}
	switch sp {
	case "mtp":
		sp += " " + strconv.Itoa(e.MTPDraft)
	case "dflash2":
		sp += " " + strconv.Itoa(e.DraftTokens)
	}
	p = append(p, "speculative "+sp)
	if len(e.Devices) > 0 {
		cards := make([]string, len(e.Devices))
		for i, d := range e.Devices {
			cards[i] = strconv.Itoa(d)
		}
		p = append(p, "cards "+strings.Join(cards, "+"))
	}
	return strings.Join(p, ", ")
}

func readableBenchPayload(path string) error {
	fi, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("no results.json in the run's folder: %v", err)
	}
	if fi.IsDir() {
		return errors.New("results.json is a folder, not a file")
	}
	if fi.Size() == 0 {
		return errors.New("results.json is 0 bytes")
	}
	buf, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("results.json cannot be read: %v", err)
	}
	var doc benchDoc
	if err := json.Unmarshal(buf, &doc); err != nil {
		return fmt.Errorf("results.json does not parse: %v", err)
	}
	if len(doc.Single) == 0 && len(doc.Prefill) == 0 && len(doc.Concurrency) == 0 {
		return errors.New("results.json holds no measured entry")
	}
	return nil
}

func (b *Bench) finish(run *benchRun, runErr error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	run.meta.Ended = time.Now()
	run.meta.ClientRequests = max(0, b.stats.traffic()-run.pre)
	switch {
	case run.stop:
		run.meta.State = "stopped"
	case runErr != nil:
		run.meta.State = "failed"
		run.meta.Err = runErr.Error()
	default:
		if perr := readableBenchPayload(filepath.Join(run.dir, "results.json")); perr != nil {
			run.meta.State = "failed"
			run.meta.Err = "the run ended without a readable results.json: " + perr.Error()
		} else {
			run.meta.State = "done"
			if run.meta.Steps > 0 {
				run.meta.StepsDone = run.meta.Steps
			}
		}
	}
	_ = writeMeta(run.dir, run.meta)
	b.gen++
	close(run.done)
}

func (b *Bench) Stop() bool {
	b.mu.Lock()
	run := b.cur
	if run == nil || run.meta.State != "running" {
		b.mu.Unlock()
		return false
	}
	run.stop = true
	cancel := run.cancel
	b.mu.Unlock()
	cancel()
	select {
	case <-run.done:
	case <-time.After(15 * time.Second):
	}
	return true
}

func (b *Bench) Running() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.cur != nil && b.cur.meta.State == "running"
}

func (b *Bench) Delete(id string) error {
	if !runIDRe.MatchString(id) {
		return errors.New("not a run")
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.cur != nil && b.cur.meta.ID == id && b.cur.meta.State == "running" {
		return errors.New("that run is still going: stop it first")
	}
	if err := os.RemoveAll(filepath.Join(b.dir, id)); err != nil {
		return err
	}
	delete(b.sums, id)
	if b.cur != nil && b.cur.meta.ID == id {
		b.cur = nil
	}
	b.gen++
	return nil
}

func (b *Bench) Compare(a, c string) (string, error) {
	if !runIDRe.MatchString(a) || !runIDRe.MatchString(c) || a == c {
		return "", errors.New("pick two different runs")
	}
	var sums [2]*benchSummary
	var names [2]string
	for i, id := range []string{a, c} {
		res := filepath.Join(b.dir, id, "results.json")
		if !isFile(res) {
			return "", errors.New("both runs need a finished result")
		}
		s, err := readBenchSummary(res)
		if err != nil {
			return "", fmt.Errorf("%s: %v", id, err)
		}
		sums[i] = s
		names[i] = id
		if m, err := readMeta(filepath.Join(b.dir, id)); err == nil {
			names[i] = fmt.Sprintf("%s | %s | %s | %s", id, m.Model, m.Settings, m.Sampling.summary())
		}
	}
	return compareText(names[0], names[1], sums[0], sums[1]), nil
}

func compareText(na, nb string, a, b *benchSummary) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "A  %s\nB  %s\n\n", na, nb)
	change := func(x, y float64) string {
		if x <= 0 || y <= 0 {
			return "-"
		}
		return fmt.Sprintf("%+.1f%%", (y-x)/x*100)
	}
	num := func(v float64, f string) string {
		if v <= 0 {
			return "-"
		}
		return fmt.Sprintf(f, v)
	}
	row := func(name, x, y, d string) { fmt.Fprintf(&sb, "  %-22s %10s %10s %9s\n", name, x, y, d) }
	cats := map[string][2]benchCat{}
	var order []string
	for i, s := range []*benchSummary{a, b} {
		for _, c := range s.Categories {
			p, seen := cats[c.Name]
			if !seen {
				order = append(order, c.Name)
			}
			p[i] = c
			cats[c.Name] = p
		}
	}
	if len(order) > 0 {
		sb.WriteString("Decode speed, tokens per second (median)\n")
		row("", "A", "B", "B vs A")
		for _, n := range order {
			p := cats[n]
			row(n, num(p[0].Decode, "%.1f"), num(p[1].Decode, "%.1f"), change(p[0].Decode, p[1].Decode))
		}
		if a.Combined != nil && b.Combined != nil {
			row("combined", num(*a.Combined, "%.1f"), num(*b.Combined, "%.1f"), change(*a.Combined, *b.Combined))
		}
		sb.WriteString("\nFirst token, milliseconds (median; lower is better)\n")
		row("", "A", "B", "B vs A")
		for _, n := range order {
			p := cats[n]
			row(n, num(p[0].TTFT, "%.0f"), num(p[1].TTFT, "%.0f"), change(p[0].TTFT, p[1].TTFT))
		}
		sb.WriteString("\n")
	}
	pre := map[int][2]benchPre{}
	var depths []int
	for i, s := range []*benchSummary{a, b} {
		for _, p := range s.Prefill {
			if p.Skipped {
				continue
			}
			q, seen := pre[p.Depth]
			if !seen {
				depths = append(depths, p.Depth)
			}
			q[i] = p
			pre[p.Depth] = q
		}
	}
	if len(depths) > 0 {
		sort.Ints(depths)
		sb.WriteString("Prompt speed, tokens per second (median)\n")
		row("prompt of about", "A", "B", "B vs A")
		for _, d := range depths {
			q := pre[d]
			row(strconv.Itoa(d)+" tokens", num(q[0].PP, "%.0f"), num(q[1].PP, "%.0f"), change(q[0].PP, q[1].PP))
		}
		sb.WriteString("\n")
	}
	conc := map[int][2]benchConc{}
	var levels []int
	for i, s := range []*benchSummary{a, b} {
		for _, c := range s.Concurrency {
			q, seen := conc[c.Level]
			if !seen {
				levels = append(levels, c.Level)
			}
			q[i] = c
			conc[c.Level] = q
		}
	}
	if len(levels) > 0 {
		sort.Ints(levels)
		sb.WriteString("Several at once, tokens per second together\n")
		row("at a time", "A", "B", "B vs A")
		for _, l := range levels {
			q := conc[l]
			row(strconv.Itoa(l), num(q[0].Aggregate, "%.0f"), num(q[1].Aggregate, "%.0f"), change(q[0].Aggregate, q[1].Aggregate))
		}
	}
	return sb.String()
}

type benchEntry struct {
	benchMeta
	Summary *benchSummary `json:"summary,omitempty"`
}

func (b *Bench) history() []benchEntry {
	if b.histG == b.gen && time.Since(b.histT) < 30*time.Second {
		return b.hist
	}
	var out []benchEntry
	for _, id := range b.runDirs() {
		if len(out) >= 30 {
			break
		}
		m, err := readMeta(filepath.Join(b.dir, id))
		if err != nil {
			continue
		}
		e := benchEntry{benchMeta: m}
		res := filepath.Join(b.dir, id, "results.json")
		if fi, err := os.Stat(res); err == nil {
			if c, ok := b.sums[id]; ok && c.mod.Equal(fi.ModTime()) {
				e.Summary = c.sum
			} else if s, err := readBenchSummary(res); err == nil {
				b.sums[id] = cachedSummary{fi.ModTime(), s}
				e.Summary = s
			}
		}
		out = append(out, e)
	}
	b.hist, b.histG, b.histT = out, b.gen, time.Now()
	return out
}

func (b *Bench) Snapshot() obj {
	err := b.readiness()
	b.mu.Lock()
	defer b.mu.Unlock()
	o := obj{"ready": err == nil, "history": b.history(), "dir": b.dir}
	if err != nil {
		o["not_ready"] = err.Error()
	}
	if r := b.cur; r != nil {
		lines := r.lines
		if len(lines) > 14 {
			lines = lines[len(lines)-14:]
		}
		end := r.meta.Ended
		if end.IsZero() {
			end = time.Now()
		}
		o["run"] = obj{"meta": r.meta, "lines": lines, "phase": r.phase, "elapsed_s": int(end.Sub(r.meta.Started).Seconds())}
	}
	return o
}

type benchCat struct {
	Name         string  `json:"name"`
	Runs         int     `json:"runs"`
	Failed       int     `json:"failed"`
	Decode       float64 `json:"decode"`
	IQR          float64 `json:"iqr"`
	CV           float64 `json:"cv"`
	TTFT         float64 `json:"ttft_ms"`
	TokPerUpdate float64 `json:"tok_per_update"`
}

type benchPre struct {
	Depth        int     `json:"depth"`
	Skipped      bool    `json:"skipped"`
	Reason       string  `json:"reason,omitempty"`
	PromptTokens float64 `json:"prompt_tokens"`
	PP           float64 `json:"pp_tps"`
	TTFT         float64 `json:"ttft_ms"`
	Runs         int     `json:"runs"`
}

type benchConc struct {
	Level     int     `json:"level"`
	Requests  int     `json:"requests"`
	OK        int     `json:"ok"`
	Aggregate float64 `json:"aggregate_tps"`
	Decode    float64 `json:"decode"`
	TTFT      float64 `json:"ttft_ms"`
}

type benchSummary struct {
	Version     string            `json:"version"`
	Timestamp   string            `json:"timestamp"`
	Model       string            `json:"model"`
	Passes      int               `json:"passes"`
	Temperature float64           `json:"temperature"`
	TopP        float64           `json:"top_p"`
	TopK        *int              `json:"top_k,omitempty"`
	Seed        *int64            `json:"seed,omitempty"`
	Greedy      bool              `json:"greedy"`
	Notes       map[string]string `json:"notes"`
	Categories  []benchCat        `json:"categories"`
	Combined    *float64          `json:"combined_decode,omitempty"`
	CombinedTTF *float64          `json:"combined_ttft_ms,omitempty"`
	Prefill     []benchPre        `json:"prefill"`
	Concurrency []benchConc       `json:"concurrency"`
}

func pct(v []float64, p float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	pos := p / 100 * float64(len(s)-1)
	lo := int(math.Floor(pos))
	if lo+1 >= len(s) {
		return s[len(s)-1]
	}
	return s[lo] + (s[lo+1]-s[lo])*(pos-float64(lo))
}

func cvPercent(v []float64) float64 {
	if len(v) < 2 {
		return 0
	}
	var sum float64
	for _, x := range v {
		sum += x
	}
	mean := sum / float64(len(v))
	var ss float64
	for _, x := range v {
		ss += (x - mean) * (x - mean)
	}
	if mean == 0 {
		return 0
	}
	return math.Sqrt(ss/float64(len(v)-1)) / mean * 100
}

func readBenchSummary(path string) (*benchSummary, error) {
	buf, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return summarizeBench(buf)
}

func summarizeBench(buf []byte) (*benchSummary, error) {
	var r benchDoc
	if err := json.Unmarshal(buf, &r); err != nil {
		return nil, err
	}
	s := &benchSummary{Version: r.Version, Timestamp: r.Env.Timestamp, Model: r.Env.Model, Passes: r.Config.Runs, Temperature: r.Config.Temperature, TopP: r.Config.TopP,
		TopK: r.Config.TopK, Seed: r.Config.Seed, Greedy: r.Config.Greedy, Notes: map[string]string{}, Categories: []benchCat{}, Prefill: []benchPre{}, Concurrency: []benchConc{}}
	for k, v := range r.Env.Notes {
		s.Notes[k] = fmt.Sprint(v)
	}
	names := make([]string, 0, len(r.Single))
	for n := range r.Single {
		names = append(names, n)
	}
	sort.Strings(names)
	var wsum, dsum, tsum float64
	var weighted []string
	for _, n := range names {
		var dtps, ttft []float64
		var comp, chunks float64
		c := benchCat{Name: n}
		for _, x := range r.Single[n] {
			if !x.OK {
				c.Failed++
				continue
			}
			c.Runs++
			if x.DecodeTPS != nil && *x.DecodeTPS != 0 {
				dtps = append(dtps, *x.DecodeTPS)
			}
			if x.TTFT != nil && *x.TTFT != 0 {
				ttft = append(ttft, *x.TTFT)
			}
			if x.CompletionTokens != nil {
				comp += *x.CompletionTokens
			}
			chunks += float64(x.NChunks)
		}
		c.Decode, c.IQR, c.CV, c.TTFT = pct(dtps, 50), pct(dtps, 75)-pct(dtps, 25), cvPercent(dtps), pct(ttft, 50)
		if chunks > 0 {
			c.TokPerUpdate = comp / chunks
		}
		s.Categories = append(s.Categories, c)
		weighted = append(weighted, n)
	}
	tot := 0.0
	for _, n := range weighted {
		tot += r.Config.Weights[n]
	}
	for i, n := range weighted {
		w := r.Config.Weights[n]
		if tot <= 0 {
			w = 1
		}
		wsum += w
		dsum += w * s.Categories[i].Decode
		tsum += w * s.Categories[i].TTFT
	}
	if wsum > 0 {
		d, t := dsum/wsum, tsum/wsum
		s.Combined, s.CombinedTTF = &d, &t
	}
	for _, p := range r.Prefill {
		row := benchPre{Depth: p.Depth, Skipped: p.Skipped, Reason: p.Reason}
		if !p.Skipped {
			row.PromptTokens, row.PP, row.TTFT, row.Runs = pct(p.Prompt, 50), pct(p.PP, 50), pct(p.TTFT, 50), len(p.PP)
		}
		s.Prefill = append(s.Prefill, row)
	}
	for _, c := range r.Concurrency {
		s.Concurrency = append(s.Concurrency, benchConc{Level: c.Level, Requests: c.Requests, OK: c.OK, Aggregate: c.Aggregate, Decode: pct(c.Decode, 50), TTFT: pct(c.TTFT, 50)})
	}
	return s, nil
}
