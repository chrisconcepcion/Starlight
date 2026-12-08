package main

import (
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"sync"
)

//go:embed supported.json
var supportedJSON []byte

type Family struct {
	ID       string
	Name     string
	ModelExt string
	EngineRe *regexp.Regexp
	ModelID  string
	Original string
}

var (
	flashEngineRe = regexp.MustCompile(`^flash_next_gen_(hip72|nv_cuda120a|hip)_(starlight|star)[0-9]*_[0-9a-f]{16}\.bin$`)

	families = map[string]Family{
		"27b":   {ID: "27b", Name: "Qwen 27B", ModelExt: ".starlight", EngineRe: engineNameRe, ModelID: "qwen3.8-27b", Original: "Qwen 3.8 27B"},
		"flash": {ID: "flash", Name: "Qwen Flash", ModelExt: ".gguf", EngineRe: flashEngineRe, ModelID: "qwen3.8-flash-next", Original: "Qwen 3.8 Flash Next"},
	}
)

func familyOfEngine(name string) string {
	for _, id := range []string{"flash", "27b"} {
		if families[id].EngineRe.MatchString(name) {
			return id
		}
	}
	return ""
}

type Supported struct {
	ID           string              `json:"id"`
	Group        string              `json:"group"`
	Family       string              `json:"family"`
	Title        string              `json:"title"`
	Files        []string            `json:"files"`
	Size         int64               `json:"size"`
	MD5          []string            `json:"md5"`
	Vendor       string              `json:"vendor"`
	MinCards     int                 `json:"min_cards"`
	CardsBy      map[string][]int    `json:"cards_by,omitempty"`
	Targets      []string            `json:"targets,omitempty"`
	KV           []string            `json:"kv"`
	KVVendor     map[string][]string `json:"kv_vendor,omitempty"`
	Spec         []string            `json:"spec"`
	Needs        []string            `json:"needs,omitempty"`
	Note         string              `json:"note"`
	DefaultSpec  string              `json:"default_spec,omitempty"`
	Window       int                 `json:"window,omitempty"`
	Drafter      string              `json:"drafter,omitempty"`
	Largest      []Largest           `json:"largest,omitempty"`
	SpecNote     string              `json:"spec_note,omitempty"`
	EffortNote   string              `json:"effort_note,omitempty"`
	Drafters     []DrafterRule       `json:"drafters,omitempty"`
	VisionBudget int                 `json:"vision_budget,omitempty"`
	Hidden       bool                `json:"hidden,omitempty"`
	AblOf        string              `json:"abl_of,omitempty"`
	Lab          bool                `json:"lab,omitempty"`
	EmbedHost    bool                `json:"embed_host,omitempty"`
	Env          []string            `json:"env,omitempty"`
	KVEnv        map[string][]string `json:"kv_env,omitempty"`
}

type Largest struct {
	Vendor  string  `json:"vendor,omitempty"`
	Target  string  `json:"target,omitempty"`
	KV      string  `json:"kv,omitempty"`
	Cards   int     `json:"cards,omitempty"`
	Lanes   int     `json:"lanes,omitempty"`
	Spec    string  `json:"spec"`
	Drafter string  `json:"drafter,omitempty"`
	Tokens  int     `json:"tokens"`
	Tier    bool    `json:"tier,omitempty"`
	OnCard  int     `json:"on_card,omitempty"`
	RAMms   float64 `json:"ram_ms_per_1k,omitempty"`
	Suggest int     `json:"suggest,omitempty"`
	Note    string  `json:"note,omitempty"`
}

func (l Largest) cardsN() int {
	if l.Cards < 1 {
		return 1
	}
	return l.Cards
}

func (l Largest) kvOf(m Supported) string {
	if l.KV != "" {
		return l.KV
	}
	return m.defaultKV()
}

func (l Largest) lanesN() int {
	if l.Lanes < 1 {
		return 1
	}
	return l.Lanes
}

func (s Supported) twoCardChats(vendor string) bool {
	if s.Family != "flash" || vendor == "" {
		return false
	}
	for _, r := range s.Largest {
		if r.Vendor == vendor && r.cardsN() == 2 && r.lanesN() >= 2 {
			return true
		}
	}
	return false
}

type DrafterRule struct {
	File        string   `json:"file"`
	Vendors     []string `json:"vendors,omitempty"`
	Recommended bool     `json:"recommended,omitempty"`
}

func (r DrafterRule) forVendor(vendor string) bool {
	return len(r.Vendors) == 0 || vendor == "" || contains(r.Vendors, vendor)
}

func (s Supported) drafterRules() []DrafterRule {
	if len(s.Drafters) > 0 {
		return s.Drafters
	}
	if s.Drafter != "" {
		return []DrafterRule{{File: s.Drafter, Recommended: true}}
	}
	return []DrafterRule{{File: defaultDrafterFile, Recommended: true}}
}

func (s Supported) drafterFile(vendor string) string {
	rules := s.drafterRules()
	for _, r := range rules {
		if r.Recommended && r.forVendor(vendor) {
			return r.File
		}
	}
	for _, r := range rules {
		if r.forVendor(vendor) {
			return r.File
		}
	}
	return ""
}

func (s Supported) envFor(kv string) []string {
	if kv == "" {
		kv = s.defaultKV()
	}
	return append(append([]string{}, s.Env...), s.KVEnv[kv]...)
}

func (s Supported) cards() int {
	if s.MinCards < 1 {
		return 1
	}
	return s.MinCards
}

func (s Supported) madeForThisMachine() bool {
	if len(s.Targets) == 0 {
		return false
	}
	t := machineTarget(s.Vendor)
	return t != "" && contains(s.Targets, t)
}

func (s Supported) hiddenOnThisMachine() bool {
	return s.Hidden && (s.Lab || !s.madeForThisMachine())
}

func (s Supported) cardCounts(target string) []int {
	if target == "" {
		return nil
	}
	return s.CardsBy[target]
}

func (s Supported) cardsNeed(target string) int {
	if c := s.cardCounts(target); len(c) > 0 {
		n := c[0]
		for _, x := range c {
			if x < n {
				n = x
			}
		}
		return n
	}
	return s.cards()
}

func (s Supported) allowsKV(v string) bool   { return contains(s.kvFor(""), v) }
func (s Supported) allowsSpec(v string) bool { return contains(s.Spec, v) }
func (s Supported) defaultKV() string        { return first(s.KV) }

func (s Supported) kvFor(vendor string) []string {
	out := append([]string{}, s.KV...)
	add := func(l []string) {
		for _, k := range l {
			if !contains(out, k) {
				out = append(out, k)
			}
		}
	}
	if vendor != "" {
		add(s.KVVendor[vendor])
		return out
	}
	keys := make([]string, 0, len(s.KVVendor))
	for k := range s.KVVendor {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		add(s.KVVendor[k])
	}
	return out
}

func (s Supported) allowsKVFor(vendor, v string) bool { return contains(s.kvFor(vendor), v) }

func (s Supported) kvMeasured(vendor string, cards int, spec, drafter string, lanes int) []string {
	have := map[string]bool{}
	for _, l := range s.Largest {
		if l.Vendor == vendor && l.Spec == spec && l.Drafter == drafter && l.cardsN() == cards && l.lanesN() == lanes {
			have[l.kvOf(s)] = true
		}
	}
	var out []string
	for i, k := range s.kvFor(vendor) {
		if i == 0 || have[k] {
			out = append(out, k)
		}
	}
	return out
}
func (s Supported) defaultSpec() string { return first(s.Spec) }
func contains(list []string, v string) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}
func containsInt(list []int, v int) bool {
	for _, x := range list {
		if x == v {
			return true
		}
	}
	return false
}
func first(list []string) string {
	if len(list) == 0 {
		return ""
	}
	return list[0]
}

type Catalog struct {
	mu      sync.RWMutex
	entries []Supported
}

func parseCatalog(b []byte) ([]Supported, error) {
	var f struct {
		Models []Supported `json:"models"`
	}
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, err
	}
	for i := range f.Models {
		m := &f.Models[i]
		if m.ID == "" || m.Family == "" {
			return nil, fmt.Errorf("supported list entry %d has no id or family", i)
		}
		if _, ok := families[m.Family]; !ok {
			return nil, fmt.Errorf("supported list entry %q: unknown family %q", m.ID, m.Family)
		}
		for j, h := range m.MD5 {
			m.MD5[j] = strings.ToLower(strings.TrimSpace(h))
			if len(m.MD5[j]) != 32 {
				return nil, fmt.Errorf("supported list entry %q: %q is not a full md5 (32 hex digits)", m.ID, h)
			}
		}
	}
	return f.Models, nil
}

func newCatalog() *Catalog {
	m, err := parseCatalog(supportedJSON)
	if err != nil {
		panic("built-in supported.json: " + err.Error())
	}
	return &Catalog{entries: m}
}

func (c *Catalog) retiredHashes() map[string]bool {
	out := map[string]bool{}
	for _, e := range c.entries {
		if e.Hidden {
			for _, h := range e.MD5 {
				out[h] = true
			}
		}
	}
	return out
}

func (c *Catalog) merge(extra []Supported) {
	c.mu.Lock()
	defer c.mu.Unlock()
	retired := c.retiredHashes()
	for _, x := range extra {
		for _, h := range x.MD5 {
			if retired[h] {
				x.Hidden = true
				break
			}
		}
		done := false
		for i := range c.entries {
			if c.entries[i].ID == x.ID {
				c.entries[i], done = x, true
				break
			}
		}
		if !done {
			if !x.Hidden && c.offersAnyHash(x.MD5) {
				x.Hidden = true
			}
			c.entries = append(c.entries, x)
		}
	}
}

func (c *Catalog) offersAnyHash(hashes []string) bool {
	for _, e := range c.entries {
		if e.Hidden {
			continue
		}
		for _, h := range hashes {
			if h != "" && contains(e.MD5, h) {
				return true
			}
		}
	}
	return false
}

func (c *Catalog) loadFile(path string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	m, err := parseCatalog(b)
	if err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	c.merge(m)
	return nil
}

func (c *Catalog) all() []Supported {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return append([]Supported{}, c.entries...)
}

func (c *Catalog) byFileName(name string) *Supported {
	base := currentName(name)
	c.mu.RLock()
	defer c.mu.RUnlock()
	for i := range c.entries {
		e := &c.entries[i]
		if !e.Hidden && listsName(e.Files, base) {
			return e
		}
	}
	return nil
}

var supportedCatalog = newCatalog()

type Verdict struct {
	M        *Supported
	Verified bool
	Mismatch bool
}

func (c *Catalog) match(path string, size int64, sum string) Verdict {
	base := currentName(filepath.Base(path))
	sum = strings.ToLower(sum)
	c.mu.RLock()
	defer c.mu.RUnlock()
	var v Verdict
	var hit *Supported
	for i := range c.entries {
		e := &c.entries[i]
		if ext := families[e.Family].ModelExt; !strings.HasSuffix(base, ext) {
			continue
		}
		if sum != "" && contains(e.MD5, sum) {
			if hit == nil || (!hit.madeForThisMachine() && e.madeForThisMachine()) {
				hit = e
			}
			continue
		}
		if !listsName(e.Files, base) || (e.Size != 0 && e.Size != size) {
			continue
		}
		switch {
		case len(e.MD5) == 0:
			if v.M == nil || (!v.M.madeForThisMachine() && e.madeForThisMachine()) {
				v = Verdict{M: e}
			}
		case sum == "":
			if v.M == nil || (!v.M.madeForThisMachine() && e.madeForThisMachine()) {
				v = Verdict{M: e}
			}
		default:
			v.Mismatch = true
		}
	}
	if hit != nil {
		return Verdict{M: hit, Verified: true}
	}
	return v
}

func (c *Catalog) sizeCandidate(path string, size int64) bool {
	base := currentName(filepath.Base(path))
	c.mu.RLock()
	defer c.mu.RUnlock()
	for i := range c.entries {
		e := &c.entries[i]
		if !strings.HasSuffix(base, families[e.Family].ModelExt) || e.Size == 0 || e.Size != size || len(e.MD5) == 0 {
			continue
		}
		if !listsName(e.Files, base) {
			return true
		}
	}
	return false
}

func modelFamily(path string) string {
	for _, f := range families {
		if hasModelExt(path, f.ModelExt) {
			return f.ID
		}
	}
	return ""
}

func visionBudgetForModel(path string) int {
	base := filepath.Base(path)
	if base == "" || modelFamily(path) != "27b" {
		return 0
	}
	size := int64(0)
	if fi, err := os.Stat(path); err == nil && fi.Mode().IsRegular() {
		size = fi.Size()
	}
	for _, e := range supportedCatalog.all() {
		if e.Family != "27b" || e.VisionBudget <= 0 || !listsName(e.Files, base) {
			continue
		}
		if size != 0 && e.Size != 0 && e.Size != size {
			continue
		}
		return e.VisionBudget
	}
	return 0
}

func checkFile(idx *md5Index, path string, compute bool) (Verdict, error) {
	fi, err := os.Stat(path)
	if err != nil || !fi.Mode().IsRegular() {
		return Verdict{}, fmt.Errorf("model %q is not an existing file", path)
	}
	if modelFamily(path) == "" {
		return Verdict{}, fmt.Errorf("model %q is not a model file (.starlight or .gguf)", path)
	}
	sum := ""
	if idx != nil {
		sum = idx.lookup(path, fi, compute)
	}
	v := supportedCatalog.match(path, fi.Size(), sum)
	if v.M == nil {
		if v.Mismatch {
			return v, fmt.Errorf("model %q has the name and size of a supported file but a different md5 (%s): it is not that file", path, sum)
		}
		return v, fmt.Errorf("model %q is not one of the supported models (%s)", path, supportedNames())
	}
	return v, nil
}

func supportedNames() string {
	seen := map[string]bool{}
	var out []string
	for _, e := range supportedCatalog.all() {
		if !seen[e.Group] {
			seen[e.Group] = true
			out = append(out, e.Group)
		}
	}
	return strings.Join(out, ", ")
}

func walkModelFiles(dirs []string, visit func(path string, fi fs.FileInfo)) {
	seen := map[string]bool{}
	for _, d := range dirs {
		base := filepath.Clean(d)
		walkModelDir(base, 0, map[string]bool{}, seen, visit)
	}
}

func walkModelDir(dir string, depth int, above map[string]bool, seen map[string]bool, visit func(path string, fi fs.FileInfo)) {
	if real, err := filepath.EvalSymlinks(dir); err == nil {
		if above[real] {
			return
		}
		above[real] = true
		defer delete(above, real)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, de := range entries {
		p := filepath.Join(dir, de.Name())
		isLink := de.Type()&fs.ModeSymlink != 0
		if de.IsDir() || isLink {
			if t, err := os.Stat(p); err == nil && t.IsDir() {
				if depth+1 <= 2 {
					walkModelDir(p, depth+1, above, seen, visit)
				}
				continue
			}
		}
		if modelFamily(p) == "" || seen[p] || hasNewTwin(p) {
			continue
		}
		fi, err := de.Info()
		if err != nil {
			continue
		}
		if isLink {
			t, err := os.Stat(p)
			if err != nil || !t.Mode().IsRegular() {
				continue
			}
			fi = t
		}
		seen[p] = true
		visit(p, fi)
	}
}

func realFile(p string) string {
	if r, err := filepath.EvalSymlinks(p); err == nil {
		return r
	}
	return p
}

func sortModels(ms []ModelInfo) {
	rank := map[string]int{}
	title := map[string]string{}
	for i, e := range supportedCatalog.all() {
		if _, ok := rank[e.Group]; !ok {
			rank[e.Group] = i
		}
		title[e.ID] = e.Title
	}
	key := func(m ModelInfo) string {
		if m.AblOf != "" {
			return title[m.AblOf] + "|1"
		}
		return m.Title + "|0"
	}
	sort.SliceStable(ms, func(i, j int) bool {
		if a, b := rank[ms[i].Group], rank[ms[j].Group]; a != b {
			return a < b
		}
		if a, b := key(ms[i]), key(ms[j]); a != b {
			return a < b
		}
		return ms[i].Label < ms[j].Label
	})
}

func (e *EngineCfg) useModelDefaults(m *Supported) bool {
	if m.DefaultSpec == "" || !m.allowsSpec(m.DefaultSpec) {
		return false
	}
	e.Spec = m.DefaultSpec
	if e.Spec == "off" {
		e.Spec = ""
	}
	if m.Window > 0 {
		e.MaxContext = m.Window
	}
	if m.EmbedHost {
		e.EmbedHost = true
	}
	return true
}

func (e *EngineCfg) startsWithoutItsDrafter(dirs []string, m *Supported) {
	if m == nil || e.Spec != "dflash2" || !m.allowsSpec("mtp") {
		return
	}
	vendor := engineVendor(e.Bin)
	if vendor == "" {
		vendor = m.Vendor
	}
	if resolveDrafter(dirs, m, vendor) == "" {
		e.Spec = "mtp"
	}
}

func currentModel(idx *md5Index, path string) *Supported {
	if path == "" {
		return nil
	}
	v, err := checkFile(idx, path, false)
	if err != nil {
		return nil
	}
	return v.M
}

func (e *EngineCfg) healModel(dirs []string, idx *md5Index) string {
	if e.Model == "" || modelFamily(e.Model) == "" {
		return ""
	}
	if _, err := os.Stat(e.Model); !errors.Is(err, fs.ErrNotExist) {
		return ""
	}
	name := filepath.Base(e.Model)
	ids := map[string]bool{}
	for _, en := range supportedCatalog.all() {
		if listsName(en.Files, name) {
			ids[en.ID] = true
		}
	}
	if len(ids) == 0 {
		return ""
	}
	for _, m := range scanModels(dirs, idx, "") {
		if ids[m.ID] && !m.Hidden {
			was := e.Model
			e.Model = m.Path
			return fmt.Sprintf("Changed at start: %s is not there any more, so %s (%s) is used.", was, m.Path, m.Title)
		}
	}
	return ""
}

func (e *EngineCfg) healSpec(m *Supported) string {
	if m == nil || len(m.Spec) == 0 {
		return ""
	}
	was := e.Spec
	if was == "" {
		was = "off"
	}
	if m.allowsSpec(was) {
		return ""
	}
	now := m.defaultSpec()
	if m.DefaultSpec != "" && m.allowsSpec(m.DefaultSpec) {
		now = m.DefaultSpec
	}
	e.Spec = now
	if e.Spec == "off" {
		e.Spec = ""
	}
	return fmt.Sprintf("Changed at start: %s is not started with %s any more, so %s is used.", m.Title, speedWords(was), speedWords(now))
}

func speedWords(s string) string {
	if s == "off" || s == "" {
		return "no drafter"
	}
	return specNames([]string{s})
}

func allKV() []string {
	seen := map[string]bool{}
	var out []string
	for _, e := range supportedCatalog.all() {
		for _, k := range e.kvFor("") {
			if !seen[k] {
				seen[k] = true
				out = append(out, k)
			}
		}
	}
	sort.Strings(out)
	return out
}

func knownKV(k string) bool { return contains(allKV(), k) }

func (e *EngineCfg) fitEngine(m *Supported, engines []EngineFile) bool {
	if e.Bin == "" || len(missingFormats(e.Bin, m.Needs)) == 0 {
		return false
	}
	want := engineVendor(e.Bin)
	if m.Vendor != "" {
		want = m.Vendor
	}
	tgt := ""
	if want == engineVendor(e.Bin) {
		tgt = targetOfBin(e.Bin)
	}
	b := engineOfFamilyFor(engines, m.Family, want, tgt)
	if b == "" || b == e.Bin || len(missingFormats(b, m.Needs)) > 0 {
		return false
	}
	e.Bin = b
	return true
}

func (e *EngineCfg) fitLane(m *Supported, engines []EngineFile) bool {
	if e.Bin == "" || engineVendor(e.Bin) != "nvidia" || familyOfEngine(filepath.Base(e.Bin)) != "27b" {
		return false
	}
	if c := readCaps(e.Bin); !c.MaxConc || c.D2OneLane {
		return false
	}
	for _, g := range engines {
		if g.Family != "27b" || g.Vendor != "nvidia" || g.Path == e.Bin || !readCaps(g.Path).D2OneLane {
			continue
		}
		if m != nil && len(missingFormats(g.Path, m.Needs)) > 0 {
			continue
		}
		e.Bin = g.Path
		return true
	}
	return false
}

func (e *EngineCfg) followLatest(engines []EngineFile) bool {
	if e.Bin == "" || (e.BinPicked != "" && e.BinPicked == e.Bin) {
		return false
	}
	var cur, lat *EngineFile
	for i := range engines {
		if engines[i].Path == e.Bin {
			cur = &engines[i]
		}
	}
	if cur == nil {
		return false
	}
	for i := range engines {
		if engines[i].Family == cur.Family && engines[i].Vendor == cur.Vendor && engines[i].Latest {
			lat = &engines[i]
		}
	}
	if lat == nil || lat.Path == cur.Path || !lat.Fits || !lat.Modified.After(cur.Modified) {
		return false
	}
	if len(capsLost(readCaps(cur.Path), readCaps(lat.Path))) > 0 {
		return false
	}
	e.Bin = lat.Path
	return true
}

func (e *EngineCfg) followLatestNote(engines []EngineFile) string {
	was := e.Bin
	if !e.followLatest(engines) {
		return ""
	}
	return fmt.Sprintf("Changed at start: %s was not the latest engine program for your cards, so the latest is used: %s. A program you choose yourself under Start, Advanced, Engine program (not the latest one) stays.", engineLabel(filepath.Base(was)), engineLabel(filepath.Base(e.Bin)))
}

func capsLost(old, now engineCaps) []string {
	var lost []string
	ov, nv, t := reflect.ValueOf(old), reflect.ValueOf(now), reflect.TypeOf(old)
	for i := 0; i < t.NumField(); i++ {
		if strings.HasPrefix(t.Field(i).Name, "Lacks") || ov.Field(i).Kind() != reflect.Bool {
			continue
		}
		if ov.Field(i).Bool() && !nv.Field(i).Bool() {
			lost = append(lost, t.Field(i).Name)
		}
	}
	return lost
}

func flashCards(bin, vendor string) int {
	if bin != "" && vendor == "nvidia" && readCaps(bin).TensorSplit {
		return 2
	}
	return 1
}

func (e *EngineCfg) fitKV(m *Supported, engines []EngineFile) {
	if m == nil || e.KVDtype == "" {
		return
	}
	if v := vendorOfBin(e.Bin, engines); !m.allowsKVFor(v, e.KVDtype) {
		e.KVDtype = m.defaultKV()
	}
}

func (e *EngineCfg) fitCards(m *Supported, engines []EngineFile) {
	if m.Family != "flash" || len(e.Devices) < 2 || len(m.cardCounts(targetOfBin(e.Bin))) > 0 {
		return
	}
	v := engineVendor(e.Bin)
	for i := range engines {
		if engines[i].Path == e.Bin {
			v = engines[i].Vendor
		}
	}
	if keep := flashCards(e.Bin, v); len(e.Devices) > keep {
		e.Devices = e.Devices[:keep]
	}
}

func (e *EngineCfg) switchTo(m *Supported, engines []EngineFile) {
	defer e.fitCards(m, engines)
	defer e.fitKV(m, engines)
	if !m.allowsKV(e.KVDtype) {
		e.KVDtype = m.defaultKV()
	}
	spec := e.Spec
	if spec == "" {
		spec = "off"
	}
	if !m.allowsSpec(spec) {
		e.Spec = m.defaultSpec()
	}
	for _, f := range families {
		if e.ModelID == f.ModelID && f.ID != m.Family {
			e.ModelID = families[m.Family].ModelID
		}
	}
	if e.ModelID == "" {
		e.ModelID = families[m.Family].ModelID
	}
	if e.Bin == "" {
		if m.Vendor != "" {
			if b := engineOfFamily(engines, m.Family, m.Vendor); b != "" {
				e.Bin, e.Devices, e.EmbedHost, e.MaxConcurrency = b, nil, tableDefault(m.Vendor), 0
			}
		}
		return
	}
	cur := familyOfEngine(filepath.Base(e.Bin))
	curV := engineVendor(e.Bin)
	for i := range engines {
		if engines[i].Path == e.Bin {
			curV = engines[i].Vendor
		}
	}
	want := curV
	if m.Vendor != "" {
		want = m.Vendor
	}
	if (cur != "" && cur != m.Family) || (m.Vendor != "" && curV != "" && curV != m.Vendor) {
		if want == "" {
			e.Bin = ""
		} else {
			tgt := ""
			if curV == want {
				tgt = targetOfBin(e.Bin)
			}
			e.Bin = engineOfFamilyFor(engines, m.Family, want, tgt)
		}
		if curV != want {
			e.Devices = nil
			e.MaxConcurrency = 0
			if want != "" {
				e.EmbedHost = tableDefault(want)
			}
		}
	}
	e.fitEngine(m, engines)
	e.fitDevices(m)
}

func (e *EngineCfg) fitDevices(m *Supported) {
	if counts := m.cardCounts(targetOfBin(e.Bin)); len(counts) > 0 && len(e.Devices) > 0 && !containsInt(counts, len(e.Devices)) {
		e.Devices = nil
	}
}

func (e *EngineCfg) fitArch(m *Supported, engines []EngineFile, gpus []GPU) string {
	if e.Bin == "" || len(gpus) == 0 {
		return ""
	}
	gpuTarget := ""
	for _, g := range gpus {
		if g.Target != "" {
			gpuTarget = g.Target
			break
		}
	}
	if gpuTarget == "" {
		return ""
	}
	binTarget := targetOfBin(e.Bin)
	if binTarget == "" || binTarget == gpuTarget {
		return ""
	}
	fam := ""
	if m != nil {
		fam = m.Family
	}
	if fam == "" {
		fam = familyOfEngine(filepath.Base(e.Bin))
	}
	vendor := engineVendor(e.Bin)
	b := engineOfFamilyFor(engines, fam, vendor, gpuTarget)
	if b == "" || b == e.Bin {
		return ""
	}
	was := e.Bin
	e.Bin = b
	return fmt.Sprintf("Changed at start: %s was built for %s but this machine has %s cards, so the matching program is used: %s.",
		engineLabel(filepath.Base(was)), binTarget, gpuTarget, engineLabel(filepath.Base(b)))
}
