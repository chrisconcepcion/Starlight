package main

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

//go:embed ui/index.html
var indexHTML []byte

type UI struct {
	st    *store
	eng   *Engine
	stats *Stats
	px    *Proxy
	idx   *md5Index
	piDir string

	profs   *profileStore
	skinDir string
	bench   *Bench
	gpus    gpuCache
	engs    engineCache
	mux     *http.ServeMux
	onQuit  func()
	watch   *windowWatch
	note    string
}

func newUI(st *store, eng *Engine, stats *Stats, px *Proxy) *UI {
	home, _ := os.UserHomeDir()
	return newUIAt(st, eng, stats, px, filepath.Join(home, ".pi", "agent"))
}

func newUIAt(st *store, eng *Engine, stats *Stats, px *Proxy, piDir string) *UI {
	u := &UI{st: st, eng: eng, stats: stats, px: px, idx: newMD5Index(eng.lg.dir), piDir: piDir}
	eng.idx = u.idx
	setMachineGPUs(u.gpus.get)
	base := filepath.Dir(piDir)
	profPath := ""
	if st.path != "" {
		base = filepath.Dir(st.path)
		profPath = filepath.Join(base, "profiles.json")
	}
	u.skinDir = filepath.Join(base, "skins")
	u.bench = newBench(filepath.Join(base, "bench"), st.get, eng, px, stats)
	var err error
	if u.profs, err = loadProfiles(profPath); err != nil {
		log.Printf("profiles: %v (starting with none; the file is left as it is)", err)
		u.profs = &profileStore{}
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/launcher/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/launcher/" {
			http.NotFound(w, r)
			return
		}
		u.watch.touch()
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'")
		_, _ = w.Write(indexHTML)
	})
	mux.HandleFunc("/launcher/api/state", u.state)
	mux.HandleFunc("/launcher/api/ping", u.ping)
	mux.HandleFunc("/launcher/api/requirements", u.requirements)
	mux.HandleFunc("/launcher/api/fix", u.guard(u.fix))
	mux.HandleFunc("/launcher/api/shortcut", u.guard(u.shortcut))
	mux.HandleFunc("/launcher/api/quit", u.guard(u.quit))
	mux.HandleFunc("/launcher/api/bye", u.bye)
	mux.HandleFunc("/launcher/api/pick-folder", u.guard(u.pickFolder))
	mux.HandleFunc("/launcher/api/config", u.guard(u.config))
	mux.HandleFunc("/launcher/api/start", u.guard(u.start))
	mux.HandleFunc("/launcher/api/stop", u.guard(u.stop))
	mux.HandleFunc("/launcher/api/pi-models", u.guard(u.piModels))
	mux.HandleFunc("/launcher/api/pi-extension", u.guard(u.piExtension))
	mux.HandleFunc("/launcher/api/pi-setup", u.guard(u.piSetup))
	mux.HandleFunc("/pi/setup.js", u.piSetupScript)
	mux.HandleFunc("/pi/repair_compaction.js", u.piExtensionFile)
	mux.HandleFunc("/launcher/api/people", u.guard(u.people))
	mux.HandleFunc("/launcher/api/apikey", u.guard(u.apiKey))
	mux.HandleFunc("/launcher/api/try", u.guard(u.tryIt))
	mux.HandleFunc("/launcher/api/profiles", u.guard(u.profiles))
	mux.HandleFunc("/launcher/api/skin-upload", u.guard(u.skinUpload))
	mux.HandleFunc("/launcher/api/skin", u.guard(u.skinDelete))
	mux.HandleFunc("/launcher/skin/", u.skinServe)
	mux.HandleFunc("/launcher/api/bench", u.benchState)
	mux.HandleFunc("/launcher/api/bench-start", u.guard(u.benchStart))
	mux.HandleFunc("/launcher/api/bench-stop", u.guard(u.benchStop))
	mux.HandleFunc("/launcher/api/bench-delete", u.guard(u.benchDelete))
	mux.HandleFunc("/launcher/api/bench-compare", u.guard(u.benchCompare))
	mux.HandleFunc("/launcher/bench/", u.benchFile)
	mux.HandleFunc("/launcher/api/failures", u.failures)
	mux.HandleFunc("/launcher/api/requests", u.requests)
	mux.HandleFunc("/launcher/failures.jsonl", u.failuresFile)
	u.mux = mux
	return u
}

func (u *UI) ServeHTTP(w http.ResponseWriter, r *http.Request) { u.mux.ServeHTTP(w, r) }

func (u *UI) Close() {
	u.bench.Stop()
	if u.stats != nil {
		u.stats.reqs.close()
	}
}

func (u *UI) guard(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeErr(w, http.StatusMethodNotAllowed, "POST only", "method")
			return
		}
		if !u.hostOK(r) {
			writeErr(w, http.StatusForbidden, "the launcher only takes commands addressed to localhost", "host")
			return
		}
		if o := r.Header.Get("Origin"); o != "" {
			ou, err := url.Parse(o)
			if err != nil || ou.Host != r.Host {
				writeErr(w, http.StatusForbidden, "cross-site request refused", "origin")
				return
			}
		}
		if r.Header.Get("X-Launcher") != "1" {
			writeErr(w, http.StatusForbidden, "missing X-Launcher header", "header")
			return
		}
		h(w, r)
	}
}

func (u *UI) hostOK(r *http.Request) bool {
	host, _, err := net.SplitHostPort(r.Host)
	if err != nil {
		host = r.Host
	}
	local := host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]"
	return local
}

func jsonOut(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func (u *UI) state(w http.ResponseWriter, r *http.Request) {
	u.watch.touch()
	c := u.st.get()
	akv := c.apiKeyView()
	e := c.Engine
	full := e
	hasKey := e.APIKey != ""
	e.APIKey = ""
	e.ExtraArgs = nil
	c.Engine = e
	family := ""
	if m := currentModel(u.idx, e.Model); m != nil {
		family = m.Family
	}
	caps := readCaps(e.Bin)
	people := u.peopleView(c, e.windowSent(caps))
	pinfo := u.peopleInfo(c, caps, family)
	c.People, c.PeopleKeys = nil, PeopleKeys{}
	models, hidden := scanModelsHidden(c.ModelDirs, u.idx, e.Model)
	mi := readText("/proc/meminfo")
	jsonOut(w, obj{
		"config":                c,
		"has_key":               hasKey,
		"api_key":               akv,
		"people":                people,
		"people_info":           pinfo,
		"models":                models,
		"models_hidden":         hidden,
		"models_missing":        missingModels(models),
		"models_checking":       u.idx.pendingN(),
		"supported":             supportedNames(),
		"drafters":              scanDrafters(c.ModelDirs),
		"loop_adapters":         scanLoopAdapters(c.ModelDirs),
		"drafter_list":          listDrafters(c.ModelDirs, currentModel(u.idx, e.Model), engineVendor(e.Bin)),
		"drafter_missing":       missingDrafters(c.ModelDirs, currentModel(u.idx, e.Model), engineVendor(e.Bin)),
		"engine":                u.eng.Status(),
		"proxy":                 u.stats.snapshot(int(u.px.window.Load())),
		"base_url":              "http://" + r.Host + "/v1",
		"lan":                   lanState(c, portOf(r.Host), lanAddrs()),
		"pi_extension":          u.extStatus(),
		"pi":                    u.piStatus(c),
		"gpus":                  u.gpus.get(),
		"engine_vendor":         engineVendor(c.Engine.Bin),
		"engines":               capPerMaker(u.engs.get(engineDirs(c)), 12),
		"engine_dirs":           engineDirs(c),
		"profiles":              u.profs.summaries(),
		"skins":                 listSkins(u.skinsDir()),
		"skin_dir":              u.skinsDir(),
		"sampling_refused":      samplingRefusedFor(c),
		"sampling_none":         samplingNoneFor(c),
		"sampling_own":          samplingOwn(),
		"sampling_fixed":        samplingFixedFor(c),
		"engine_caps":           engineCapsJSON(c.Engine.Bin, c.Engine.Model),
		"ram_box":               ramBoxJSONFor(c.Engine, currentModel(u.idx, e.Model), vendorOfBin(c.Engine.Bin, u.engs.get(engineDirs(c))), caps, kbField(mi, "MemTotal:"), kbField(mi, "MemAvailable:"), u.eng.RamGiBSent()),
		"lanes_rules":           lanesRulesJSON(c.Engine.Model),
		"flash_lanes_rules":     flashLanesRulesJSON(),
		"picture_chat_ram":      full.pictureChatRAM(caps, engineVendor(full.Bin), full.windowSent(caps), currentModel(u.idx, e.Model)),
		"window_suggest":        c.Engine.windowSuggestion(currentModel(u.idx, e.Model), vendorOfBin(c.Engine.Bin, u.engs.get(engineDirs(c)))),
		"native_context":        nativeContext,
		"kv_offer":              obj{"model": e.Model, "kv": c.Engine.kvOffer(currentModel(u.idx, e.Model), vendorOfBin(c.Engine.Bin, u.engs.get(engineDirs(c))))},
		"pictures_row":          c.Engine.picturesRow(currentModel(u.idx, e.Model), vendorOfBin(c.Engine.Bin, u.engs.get(engineDirs(c))), readCaps(c.Engine.Bin)),
		"pictures_cut":          c.Engine.picturesCutNow(currentModel(u.idx, e.Model), vendorOfBin(c.Engine.Bin, u.engs.get(engineDirs(c))), readCaps(c.Engine.Bin)),
		"pictures_mib":          pictureCostMiB,
		"engine_note":           u.note,
		"bench_running":         u.bench.Running(),
		"queue_wait_default":    defaultQueueWaitSeconds,
		"idle_lane_ttl_default": defaultIdleLaneTTLMinutes,
		"shortcut":              shortcutInstalled(),
		"can_pick_folder":       canPickFolder(),
	})
}

func engineCapsJSON(bin, model string) obj {
	if bin == "" {
		return obj{}
	}
	c := readCaps(bin)
	formats := []string{}
	if t, ok := fileTokens(bin, scanTokens()); ok {
		for _, m := range supportedCatalog.all() {
			for _, n := range m.Needs {
				if t[n] && !contains(formats, n) {
					formats = append(formats, n)
				}
			}
		}
	}
	sort.Strings(formats)
	ven := engineVendor(bin)
	is1CardFlash := familyOfEngine(filepath.Base(bin)) == "flash"
	return obj{"embed_host": !c.LacksEmbedHost, "no_embed_host": c.NoEmbedHost, "car": c.CAR, "spec_keep": c.SpecKeep, "stoch": c.Stoch, "kv_host_tier": c.KVHostTier, "queue_wait": c.QueueWait, "idle_lane_ttl": c.IdleLaneTTL, "formats": formats,
		"tensor_split":         c.TensorSplit && ven == "nvidia",
		"max_concurrency":      c.MaxConc && (ven == "nvidia" || (ven == "amd" && is1CardFlash)),
		"api_keys":             c.Keys && ven != "",
		"d2_one_lane":          c.D2OneLane && ven != "amd",
		"d2_pictures":          c.D2Pictures && ven == "nvidia",
		"d2_pictures_one_card": c.D2PicsOneCard && ven != "",
		"picture_chats":        c.PictureChats && ven == "nvidia",
		"loop_adapter":         c.LoopAdapter && ven != "amd",
		"loop1_draft":          c.Loop1Draft && ven != "amd",
	}
}

func lanesRulesJSON(model string) []obj {
	var out []obj
	for _, cards := range []int{1, 2} {
		for _, spec := range []string{"off", "mtp", "dflash2"} {
			r := lanesFor(cards, spec)
			if cards == 1 {
				r = lanesForConfig(EngineCfg{Model: model, Devices: []int{0}, Spec: spec})
			}
			out = append(out, obj{"cards": cards, "spec": spec, "min": r.Min, "max": r.Max, "auto": r.Auto})
		}
	}
	return out
}

func flashLanesRulesJSON() []obj {
	var out []obj
	for _, cards := range []int{1, 2} {
		for _, spec := range []string{"off", "mtp", "dflash2"} {
			r := lanesForFamily(cards, spec, "flash")
			out = append(out, obj{"cards": cards, "spec": spec, "min": r.Min, "max": r.Max, "auto": r.Auto})
		}
	}
	return out
}

func (u *UI) ping(w http.ResponseWriter, r *http.Request) {
	jsonOut(w, obj{"launcher": "starlight-launcher", "pid": os.Getpid(), "build": buildID()})
}

func (u *UI) shortcut(w http.ResponseWriter, r *http.Request) {
	var p struct {
		Action string `json:"action"`
	}
	_ = json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&p)
	switch p.Action {
	case "install":
		path, err := installShortcutWith(u.st.path)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "shortcut")
			return
		}
		acceptShortcut(u.st.path)
		jsonOut(w, obj{"ok": true, "installed": true, "path": path})
	case "remove":
		if err := removeShortcut(); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "shortcut")
			return
		}
		declineShortcut(u.st.path)
		jsonOut(w, obj{"ok": true, "installed": false})
	default:
		writeErr(w, http.StatusBadRequest, "action is install or remove", "shortcut")
	}
}

func (u *UI) quit(w http.ResponseWriter, r *http.Request) {
	jsonOut(w, obj{"ok": true})
	if u.onQuit != nil {
		go func() {
			time.Sleep(300 * time.Millisecond)
			u.onQuit()
		}()
	}
}

type cfgPatch struct {
	EngineBin          *string      `json:"engine_bin"`
	Model              *string      `json:"model"`
	MaxContext         *int         `json:"max_context"`
	WindowAuto         *bool        `json:"window_auto"`
	KVCapacity         *string      `json:"kv_capacity"`
	KVDtype            *string      `json:"kv_dtype"`
	Spec               *string      `json:"spec"`
	LoopPasses         *int         `json:"loop_passes"`
	LoopAdapter        *string      `json:"loop_adapter"`
	Loop1Draft         *bool        `json:"loop1_draft"`
	LoopCDOmega        *string      `json:"loop_cd_omega"`
	DraftTokens        *int         `json:"draft_tokens"`
	MaxConcurrency     *int         `json:"max_concurrency"`
	PictureChatMiB     *int         `json:"chat_ram_mib"`
	Sidecar            *string      `json:"sidecar"`
	Vision             *bool        `json:"vision"`
	RAMGiB             *string      `json:"ram_gib"`
	ExpertsGguf        *string      `json:"experts_gguf"`
	NoSwap             *bool        `json:"no_swap"`
	ReserveMIB         *int         `json:"reserve_mib"`
	CAR                *string      `json:"car"`
	SpecKeep           *string      `json:"spec_keep"`
	SpecKeepServe      *string      `json:"spec_keep_serve"`
	DFlashKeep         *string      `json:"dflash_keep"`
	StochDraft         *string      `json:"stoch_draft"`
	EmbedHost          *bool        `json:"embed_host"`
	KVHostTier         *bool        `json:"kv_host_tier"`
	KVHostTierFlash    *bool        `json:"kv_host_tier_flash"`
	QueueWaitSeconds   *int         `json:"queue_wait_seconds"`
	IdleLaneTTLMinutes *string      `json:"idle_lane_ttl_minutes"`
	PrefixReuse        *bool        `json:"prefix_reuse"`
	PreserveThinking   *bool        `json:"preserve_thinking"`
	ReasoningEffort    *string      `json:"reasoning_effort"`
	Port               *int         `json:"port"`
	LAN                *bool        `json:"lan"`
	APIKey             *string      `json:"api_key"`
	RepairEnabled      *bool        `json:"repair_enabled"`
	Clamp              *bool        `json:"clamp"`
	ThinkingOnly       *bool        `json:"thinking_only"`
	HistoryClean       *bool        `json:"history_clean"`
	ToolCalls          *bool        `json:"tool_calls"`
	Summary            *bool        `json:"summary"`
	LoopGuard          *bool        `json:"loop_guard"`
	EchoGuard          *bool        `json:"echo_guard"`
	StepOff            *bool        `json:"step_off"`
	StepDown           *bool        `json:"step_down"`
	LoopLower          *bool        `json:"loop_lower"`
	LowerStyle         *string      `json:"lower_style"`
	BufferStreams      *bool        `json:"buffer_streams"`
	SummaryMaxChars    *int         `json:"summary_max_chars"`
	SummaryNoThink     *bool        `json:"summary_no_think"`
	SummaryCondense    *bool        `json:"summary_condense"`
	SummaryPins        *bool        `json:"summary_pins"`
	SharpTerse         *bool        `json:"sharp_terse"`
	RunawayTokens      *int         `json:"runaway_tokens"`
	PenaltySteps       *[]float64   `json:"penalty_steps"`
	Devices            *[]int       `json:"devices"`
	Cards              *CardPick    `json:"cards"`
	ModelDirs          *[]string    `json:"model_dirs"`
	Skin               *SkinPatch   `json:"skin"`
	Sampling           *SamplingCfg `json:"sampling"`
	Bench              *BenchCfg    `json:"bench"`
}

type CardPick struct {
	Vendor  string `json:"vendor"`
	Target  string `json:"target,omitempty"`
	Devices []int  `json:"devices"`
}

func vendorName(v string) string {
	if v == "nvidia" {
		return "NVIDIA"
	}
	if v == "amd" {
		return "AMD"
	}
	return v
}

func vendorOfBin(bin string, engines []EngineFile) string {
	v := engineVendor(bin)
	for i := range engines {
		if engines[i].Path == bin {
			v = engines[i].Vendor
		}
	}
	return v
}

const nativeContext = 262144

const windowMargin = 3072

func (e EngineCfg) windowSuggestion(m *Supported, vendor string) int {
	_, n := e.windowRow(m, vendor)
	return n
}

func (e EngineCfg) picturesRow(m *Supported, vendor string, caps engineCaps) bool {
	l, _, _, pics := e.windowRowPics(m, vendor, caps)
	return l != nil && pics
}

func (e EngineCfg) windowRow(m *Supported, vendor string) (*Largest, int) {
	return e.windowRowCaps(m, vendor, readCaps(e.Bin))
}

func (e EngineCfg) startKey(m *Supported, vendor string) (spec, drafter string, cards, lanes int) {
	spec = e.Spec
	if spec == "" {
		spec = "off"
	}
	if spec == "dflash2" {
		if e.Sidecar != "" {
			drafter = canonicalDrafterFile(filepath.Base(e.Sidecar))
		} else {
			drafter = m.drafterFile(vendor)
		}
	}
	cards, lanes = 1, e.lanesNow()
	if vendor == "nvidia" {
		cards = e.cardCount()
	}
	if vendor != "nvidia" && !(vendor == "amd" && m.Family == "flash") {
		lanes = 1
	} else if m.Family == "flash" {
		if cards == 1 || (cards == 2 && m.twoCardChats("nvidia")) {
			lanes = e.flashLanesNow()
		} else {
			lanes = 1
		}
	}
	return spec, drafter, cards, lanes
}

func (e EngineCfg) kvOffer(m *Supported, vendor string) []string {
	if m == nil {
		return nil
	}
	spec, drafter, cards, lanes := e.startKey(m, vendor)
	return m.kvMeasured(vendor, cards, spec, drafter, lanes)
}

func (e EngineCfg) windowRowCaps(m *Supported, vendor string, caps engineCaps) (*Largest, int) {
	l, text, cut, pics := e.windowRowPics(m, vendor, caps)
	if l != nil && e.Vision && pics {
		return l, text - cut
	}
	return l, text
}

func (e EngineCfg) windowRowPics(m *Supported, vendor string, caps engineCaps) (l *Largest, text, cut int, pics bool) {
	if m == nil || vendor == "" {
		return nil, 0, 0, false
	}
	spec, drafter, cards, lanes := e.startKey(m, vendor)
	tier := e.tierOn(caps)
	step := 1024
	if tier {
		step = hostTierStep
	}
	kv := e.KVDtype
	if kv == "" {
		kv = m.defaultKV()
	}
	target := targetOfBin(e.Bin)
	for i := range m.Largest {
		r := &m.Largest[i]
		if r.Vendor == vendor && (r.Target == "" || target == "" || r.Target == target) && r.Spec == spec && r.Drafter == drafter && r.Tier == tier && r.cardsN() == cards && r.lanesN() == lanes && r.kvOf(*m) == kv {
			var n int
			if r.Suggest > 0 {
				n = r.Suggest / step * step
			} else if n = (r.Tokens - windowMargin) / step * step; n < step {
				continue
			}
			c, known := e.pictureCut(m, r, kv, cards)
			return r, n, c, known && n-c >= step
		}
	}
	return nil, 0, 0, false
}

func (c CardPick) apply(e *EngineCfg, m *Supported, engines []EngineFile) error {
	if c.Vendor != "amd" && c.Vendor != "nvidia" {
		return errors.New("cards: the maker is amd or nvidia")
	}
	if err := checkDevices(c.Devices); err != nil {
		return err
	}
	if m != nil {
		if m.Vendor != "" && m.Vendor != c.Vendor {
			return fmt.Errorf("%s only runs on %s cards", m.Title, vendorName(m.Vendor))
		}
		if err := checkTargets(m, c.Target); err != nil {
			return err
		}
		if err := checkCardCounts(c.Devices, m, c.Target); err != nil {
			return err
		}
		if need := m.cardsNeed(c.Target); len(c.Devices) > 0 && len(c.Devices) < need {
			return fmt.Errorf("%s needs %d or more cards: tick more", m.Title, need)
		}
	}
	curV := vendorOfBin(e.Bin, engines)
	if e.Bin == "" || curV != c.Vendor || !targetFits(targetOfBin(e.Bin), c.Target) {
		fam := "27b"
		if m != nil {
			fam = m.Family
		}
		b := engineOfFamilyFor(engines, fam, c.Vendor, c.Target)
		if b == "" {
			return fmt.Errorf("no engine program for %s cards was found (the launcher looks next to itself, in ~/artifacts_bin, on PATH and in \"engine_dirs\" of its config)", vendorName(c.Vendor))
		}
		e.Bin, e.EmbedHost = b, tableDefault(c.Vendor)
		e.MaxConcurrency = 0
		if m != nil {
			e.fitEngine(m, engines)
		}
	}
	if m != nil && m.EmbedHost {
		e.EmbedHost = true
	}
	if err := checkFlashCards(c.Devices, m, c.Target, e.Bin, c.Vendor); err != nil {
		return err
	}
	e.Devices = append([]int{}, c.Devices...)
	return nil
}

var wordRe = regexp.MustCompile(`^[A-Za-z0-9_.\-]{0,40}$`)

func isFile(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.Mode().IsRegular()
}

func (p cfgPatch) apply(c *Config, skinDir string, engines []EngineFile, idx *md5Index) error {
	e := &c.Engine
	before := *e
	if p.Model != nil {
		if *p.Model == "" {
			e.Model = ""
		} else {
			v, err := checkFile(idx, *p.Model, false)
			if err != nil {
				return err
			}
			changed := e.Model != *p.Model
			e.Model = *p.Model
			e.switchTo(v.M, engines)
			if changed {
				if e.useModelDefaults(v.M) {
					e.startsWithoutItsDrafter(c.ModelDirs, v.M)
				}
				if v.M.Family != "flash" {
					e.LoopPasses = 0
					e.Loop1Draft = false
					e.LoopAdapter = ""
					e.LoopCDOmega = ""
				}
			}
		}
	}
	if p.EngineBin != nil {
		b := filepath.Clean(*p.EngineBin)
		var found *EngineFile
		for i := range engines {
			if engines[i].Path == b {
				found = &engines[i]
			}
		}
		if found == nil && b != e.Bin {
			return errors.New("that file is not one of the engine programs the launcher found (it looks for starlight-serve files next to itself, in ~/artifacts_bin, on PATH and in \"engine_dirs\" of its config)")
		}
		if found != nil {
			if cur := currentModel(idx, e.Model); cur != nil && found.Family != cur.Family {
				return fmt.Errorf("%s is a %s model; %q is an engine program for %s", cur.Title, families[cur.Family].Name, found.Label, families[found.Family].Name)
			}
			oldV := engineVendor(e.Bin)
			for i := range engines {
				if engines[i].Path == e.Bin {
					oldV = engines[i].Vendor
				}
			}
			if oldV != found.Vendor {
				e.Devices = nil
				e.MaxConcurrency = 0
				if found.Vendor != "" {
					e.EmbedHost = tableDefault(found.Vendor)
				}
			}
			e.Bin = found.Path
			if found.Latest {
				e.BinPicked = ""
			} else {
				e.BinPicked = found.Path
			}
		}
	}
	if p.Cards != nil {
		if err := p.Cards.apply(e, currentModel(idx, e.Model), engines); err != nil {
			return err
		}
	}
	if p.MaxContext != nil {
		if *p.MaxContext < 1024 || *p.MaxContext > 4_000_000 {
			return errors.New("context length must be between 1,024 and 4,000,000 tokens")
		}
		if *p.MaxContext != e.MaxContext {
			e.WindowAuto = false
		}
		e.MaxContext = *p.MaxContext
	}
	if p.WindowAuto != nil {
		e.WindowAuto = *p.WindowAuto
	}
	if p.KVCapacity != nil {
		if v := *p.KVCapacity; v != "" && v != "auto" && !regexp.MustCompile(`^[0-9]{3,8}$`).MatchString(v) {
			return errors.New("KV capacity must be empty, auto, or a token count")
		}
		e.KVCapacity = *p.KVCapacity
	}
	m := currentModel(idx, e.Model)
	if p.KVDtype != nil {
		kv := *p.KVDtype
		if !wordRe.MatchString(kv) {
			return errors.New("bad KV type")
		}
		if v := vendorOfBin(e.Bin, engines); m != nil && kv != "" && !m.allowsKVFor(v, kv) {
			return fmt.Errorf("%s supports these cache types%s: %s", m.Title, onMakerCards(v), strings.Join(m.kvFor(v), ", "))
		}
		if m == nil && kv != "" && !knownKV(kv) {
			return fmt.Errorf("%q is not a cache type any supported model uses (%s)", kv, strings.Join(allKV(), ", "))
		}
		e.KVDtype = kv
	}
	if p.Spec != nil {
		sp := *p.Spec
		if sp != "" && sp != "off" && sp != "mtp" && sp != "dflash2" {
			return errors.New("speculative decoding must be off, mtp or dflash2")
		}
		norm := sp
		if norm == "" {
			norm = "off"
		}
		if m != nil && !m.allowsSpec(norm) {
			return fmt.Errorf("%s supports these speculative modes: %s", m.Title, specNames(m.Spec))
		}
		if sp == "off" {
			sp = ""
		}
		e.Spec = sp
	}
	if p.DraftTokens != nil {
		if *p.DraftTokens < 1 || *p.DraftTokens > 32 {
			return errors.New("draft tokens must be 1..32")
		}
		if e.Spec == "mtp" {
			e.MTPDraft = *p.DraftTokens
		} else {
			e.DraftTokens = *p.DraftTokens
		}
	}
	if p.LoopPasses != nil {
		lp := *p.LoopPasses
		if lp < 1 || lp > 3 {
			return errors.New("loop passes must be 1, 2 or 3")
		}
		if m != nil && m.Family != "flash" && lp > 1 {
			return fmt.Errorf("%s does not support looped depth (Flash only)", m.Title)
		}
		if lp <= 1 {
			e.LoopPasses = 1
			e.Loop1Draft = false
		} else {
			e.LoopPasses = lp
		}
	}
	if p.LoopAdapter != nil {
		v := strings.TrimSpace(*p.LoopAdapter)
		if v != "" && !isFile(v) {
			return fmt.Errorf("loop adapter file %q does not exist", v)
		}
		e.LoopAdapter = v
	}
	if p.Loop1Draft != nil {
		if *p.Loop1Draft {
			if m != nil && m.Family != "flash" {
				return fmt.Errorf("%s does not support Loop-1 speculative drafting (Flash only)", m.Title)
			}
			if e.LoopPasses < 2 {
				return errors.New("Loop-1 speculative drafting needs 2 or 3 loops")
			}
		}
		e.Loop1Draft = *p.Loop1Draft
	}
	if p.LoopCDOmega != nil {
		v := strings.TrimSpace(*p.LoopCDOmega)
		if v != "" {
			if _, err := strconv.ParseFloat(v, 64); err != nil {
				return fmt.Errorf("loop_cd_omega must be a number (got %q)", v)
			}
		}
		e.LoopCDOmega = v
	}
	if p.MaxConcurrency != nil {
		if n := *p.MaxConcurrency; n < 0 || n > 4 {
			return errors.New("chats at once must be 0 (automatic) or 1 to 4")
		}
		e.MaxConcurrency = *p.MaxConcurrency
	}
	if p.PictureChatMiB != nil {
		if !validPictureChatMiB(*p.PictureChatMiB) {
			return errors.New("RAM for chat memory must be Standard, Double or Four times")
		}
		e.PictureChatMiB = normalPictureChatMiB(*p.PictureChatMiB)
	}
	if p.DraftTokens == nil && e.Spec == "dflash2" && before.Spec == "dflash2" && e.DraftTokens == recommendedDraft(before.KVDtype, before.lanesNow(), before.cardCount()) {
		e.DraftTokens = recommendedDraft(e.KVDtype, e.lanesNow(), e.cardCount())
	}
	if p.Vision != nil {
		e.Vision = *p.Vision
	}
	if p.APIKey != nil {
		v := strings.TrimSpace(*p.APIKey)
		if v != "" && !apiKeyRe.MatchString(v) {
			return errors.New("the API key may use letters, digits and these signs . _ ~ + / = : - (no spaces), 1 to 200 characters")
		}
		e.APIKey = v
	}
	if p.RAMGiB != nil {
		if v := strings.TrimSpace(*p.RAMGiB); v != "" && !ramGiBRe.MatchString(v) {
			return errors.New("system RAM for the experts must be a number of GiB")
		}
		e.RAMGiB = strings.TrimSpace(*p.RAMGiB)
		if strings.EqualFold(e.RAMGiB, "auto") {
			e.RAMGiB = ""
		}
	}
	if p.ExpertsGguf != nil {
		v := strings.TrimSpace(*p.ExpertsGguf)
		if v != "" && !isFile(v) {
			return fmt.Errorf("experts file %q is missing", v)
		}
		e.ExpertsGguf = v
	}
	if p.ReserveMIB != nil {
		if *p.ReserveMIB < 0 || *p.ReserveMIB > 8192 {
			return errors.New("VRAM reserve must be between 0 and 8192 MiB")
		}
		e.ReserveMIB = *p.ReserveMIB
	}
	if p.CAR != nil {
		v, err := normalizeCAR(*p.CAR)
		if err != nil {
			return err
		}
		e.CAR = v
	}
	if p.SpecKeep != nil {
		v, err := normalizeSpecKeep(*p.SpecKeep)
		if err != nil {
			return err
		}
		e.SpecKeep = v
	}
	if p.SpecKeepServe != nil {
		raw := strings.ToLower(strings.TrimSpace(*p.SpecKeepServe))
		v, err := normalizeSpecKeep(raw)
		if err != nil {
			return err
		}
		e.SpecKeepServe = v
	}
	if p.DFlashKeep != nil {
		v, err := normalizeDFlashKeep(*p.DFlashKeep)
		if err != nil {
			return err
		}
		e.DFlashKeep = v
	}
	if p.StochDraft != nil {
		v, err := normalizeStoch(*p.StochDraft)
		if err != nil {
			return err
		}
		e.StochDraft = v
	}
	if p.Sidecar != nil {
		if *p.Sidecar != "" && !isFile(*p.Sidecar) {
			return fmt.Errorf("drafter file %q does not exist", *p.Sidecar)
		}
		e.Sidecar = *p.Sidecar
	}
	if p.NoSwap != nil {
		v := *p.NoSwap
		e.NoSwap = &v
	}
	if p.KVHostTier != nil {
		v := *p.KVHostTier
		e.KVHostTier = &v
	}
	if p.KVHostTierFlash != nil {
		v := *p.KVHostTierFlash
		e.KVHostTierFlash = &v
	}
	if p.QueueWaitSeconds != nil {
		if *p.QueueWaitSeconds < 0 || *p.QueueWaitSeconds > 86400 {
			return errors.New("the engine timeout must be 1 to 86,400 seconds (empty or 0 = the default)")
		}
		e.QueueWaitSeconds = *p.QueueWaitSeconds
	}
	if p.IdleLaneTTLMinutes != nil {
		v, _, err := normalizeIdleLaneTTL(*p.IdleLaneTTLMinutes)
		if err != nil {
			return err
		}
		e.IdleLaneTTLMinutes = v
	}
	if p.EmbedHost != nil {
		e.EmbedHost = *p.EmbedHost
	}
	if p.PrefixReuse != nil {
		e.PrefixReuse = *p.PrefixReuse
	}
	if p.PreserveThinking != nil {
		e.PreserveThinking = *p.PreserveThinking
	}
	if p.ReasoningEffort != nil {
		if !wordRe.MatchString(*p.ReasoningEffort) {
			return errors.New("bad reasoning effort")
		}
		e.ReasoningEffort = *p.ReasoningEffort
	}
	if p.Port != nil {
		if *p.Port < 1024 || *p.Port > 65535 {
			return errors.New("engine port must be 1024..65535")
		}
		e.Port = *p.Port
	}
	r := &c.Repair
	set := func(dst *bool, v *bool) {
		if v != nil {
			*dst = *v
		}
	}
	set(&r.Enabled, p.RepairEnabled)
	set(&r.Clamp, p.Clamp)
	set(&r.ThinkingOnly, p.ThinkingOnly)
	set(&r.HistoryClean, p.HistoryClean)
	set(&r.ToolCalls, p.ToolCalls)
	set(&r.Summary, p.Summary)
	set(&r.LoopGuard, p.LoopGuard)
	set(&r.EchoGuard, p.EchoGuard)
	set(&r.StepDown, p.StepDown)
	set(&r.StepOff, p.StepOff)
	set(&r.LoopLower, p.LoopLower)
	if p.LowerStyle != nil {
		r.LowerStyle = cleanLowerStyle(*p.LowerStyle)
	}
	set(&r.BufferStreams, p.BufferStreams)
	set(&r.SummaryNoThink, p.SummaryNoThink)
	set(&r.SummaryCondense, p.SummaryCondense)
	set(&r.SummaryPins, p.SummaryPins)
	set(&r.SharpTerse, p.SharpTerse)
	if p.RunawayTokens != nil {
		if r.RunawayTokens = *p.RunawayTokens; r.RunawayTokens < 0 {
			r.RunawayTokens = 0
		}
	}
	if p.SummaryMaxChars != nil {
		if *p.SummaryMaxChars < 0 {
			return errors.New("summary limit must be 0 (off) or more")
		}
		r.SummaryMaxChars = *p.SummaryMaxChars
	}
	if p.LAN != nil {
		v := *p.LAN
		c.LAN = &v
	}
	if p.ModelDirs != nil {
		dirs, err := cleanModelDirs(*p.ModelDirs)
		if err != nil {
			return err
		}
		c.ModelDirs = dirs
	}
	if p.Devices != nil {
		if err := checkDevices(*p.Devices); err != nil {
			return err
		}
		if m != nil {
			if err := checkCardCounts(*p.Devices, m, targetOfBin(e.Bin)); err != nil {
				return err
			}
			if err := checkFlashCards(*p.Devices, m, targetOfBin(e.Bin), e.Bin, vendorOfBin(e.Bin, engines)); err != nil {
				return err
			}
		}
		e.Devices = append([]int{}, *p.Devices...)
	}
	if p.Skin != nil {
		if err := p.Skin.apply(&c.Skin, skinDir); err != nil {
			return err
		}
	}
	if p.Sampling != nil {
		if err := p.Sampling.validate(); err != nil {
			return err
		}
		c.Sampling = *p.Sampling
	}
	if p.Bench != nil {
		if err := p.Bench.validate(); err != nil {
			return err
		}
		c.Bench = *p.Bench
	}
	if p.PenaltySteps != nil {
		if n := len(*p.PenaltySteps); n < 1 || n > 6 {
			return errors.New("penalty steps: 1 to 6 values")
		}
		for _, s := range *p.PenaltySteps {
			if s < 1.0 || s > 2.0 {
				return errors.New("repetition penalty must be between 1.0 and 2.0")
			}
		}
		r.PenaltySteps = *p.PenaltySteps
	}
	e.normalizeLanes()
	if p.KVDtype == nil && (p.Model != nil || p.Spec != nil || p.Sidecar != nil || p.Cards != nil || p.Devices != nil || p.MaxConcurrency != nil || p.EngineBin != nil) {
		if mm := currentModel(idx, e.Model); mm != nil && mm.Family == "27b" && e.KVDtype != "" {
			if v := vendorOfBin(e.Bin, engines); v != "" && !contains(e.kvOffer(mm, v), e.KVDtype) {
				e.KVDtype = mm.defaultKV()
			}
		}
	}
	if e.WindowAuto && (p.MaxContext == nil || p.WindowAuto != nil) {
		if n := e.windowSuggestion(currentModel(idx, e.Model), vendorOfBin(e.Bin, engines)); n != 0 {
			e.MaxContext = n
		}
	}
	if e.tierOn(readCaps(e.Bin)) && e.MaxContext > 0 && e.MaxContext%hostTierStep != 0 {
		if e.MaxContext = e.MaxContext / hostTierStep * hostTierStep; e.MaxContext < hostTierStep {
			e.MaxContext = hostTierStep
		}
	}
	return nil
}

func (u *UI) applyPatch(w http.ResponseWriter, r *http.Request) (Config, bool) {
	var p cfgPatch
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if len(bytes.TrimSpace(b)) > 0 {
		if err := json.Unmarshal(b, &p); err != nil {
			writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error(), "json")
			return Config{}, false
		}
	}
	c := u.st.get()
	if err := p.apply(&c, u.skinsDir(), u.engs.get(engineDirs(c)), u.idx); err != nil {
		writeErr(w, http.StatusBadRequest, err.Error(), "invalid")
		return Config{}, false
	}
	if err := u.st.set(c); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "save")
		return Config{}, false
	}
	if !u.px.fixed {
		_ = u.px.setUpstream(fmt.Sprintf("http://127.0.0.1:%d", c.Engine.Port))
	}
	return c, true
}

func (u *UI) config(w http.ResponseWriter, r *http.Request) {
	if _, ok := u.applyPatch(w, r); ok {
		jsonOut(w, obj{"ok": true})
	}
}

func (u *UI) start(w http.ResponseWriter, r *http.Request) {
	if _, ok := u.applyPatch(w, r); !ok {
		return
	}
	if err := u.eng.Start(); err != nil {
		writeErr(w, http.StatusConflict, err.Error(), "start")
		return
	}
	jsonOut(w, obj{"ok": true})
}

func (u *UI) stop(w http.ResponseWriter, r *http.Request) {
	u.bench.Stop()
	u.eng.Stop()
	jsonOut(w, obj{"ok": true})
}

func (u *UI) piModels(w http.ResponseWriter, r *http.Request) {
	var body struct {
		MaxTokens int    `json:"max_tokens"`
		Name      string `json:"name"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<16))
	_ = json.Unmarshal(b, &body)
	c := u.st.get()
	path := filepath.Join(u.piDir, "models.json")
	base := piLocalBase(r, c)
	pe := c.Engine
	pe.APIKey = c.localKey()
	if err := writePiModels(path, piProviderName, base, pe, body.Name, body.MaxTokens); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "pi_models")
		return
	}
	jsonOut(w, obj{"ok": true, "path": path, "provider": piProviderName, "base_url": base})
}

func hostPort(listen string) string {
	h, p, err := net.SplitHostPort(listen)
	if err != nil {
		return listen
	}
	if h == "" || h == "0.0.0.0" {
		h = "127.0.0.1"
	}
	return net.JoinHostPort(h, p)
}

func writePiModels(path, provider, baseURL string, e EngineCfg, name string, maxTokens int) error {
	root := obj{}
	var orig []byte
	if b, err := os.ReadFile(path); err == nil {
		orig = b
		dec := json.NewDecoder(bytes.NewReader(b))
		dec.UseNumber()
		if err := dec.Decode(&root); err != nil {
			return fmt.Errorf("%s is not valid JSON, left untouched: %w", path, err)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	if root == nil {
		root = obj{}
	}
	providers := asObj(root["providers"])
	if providers == nil {
		providers = obj{}
		root["providers"] = providers
	}
	key := e.APIKey
	if key == "" {
		key = "starlight-local"
	}
	entry := piProviderEntry(baseURL, e, name, maxTokens, key)
	if provider == piProviderName {
		if _, hadLegacy := providers[legacyProviderName]; !hadLegacy && providers[provider] != nil {
			have, _ := json.Marshal(providers[provider])
			want, _ := json.Marshal(entry)
			if bytes.Equal(have, want) {
				return nil
			}
		}
		delete(providers, legacyProviderName)
	}
	providers[provider] = entry
	out, err := json.MarshalIndent(root, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	if orig != nil {
		if err := os.WriteFile(path+".bak-"+time.Now().Format("20060102-150405"), orig, 0o600); err != nil {
			return err
		}
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(out, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func (u *UI) profiles(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Action string `json:"action"`
		Name   string `json:"name"`
		Start  bool   `json:"start"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<14))
	if err := json.Unmarshal(b, &body); err != nil {
		writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error(), "json")
		return
	}
	body.Name = strings.TrimSpace(body.Name)
	switch body.Action {
	case "save":
		if err := u.profs.save(body.Name, u.st.get()); err != nil {
			writeErr(w, http.StatusBadRequest, err.Error(), "profile")
			return
		}
		jsonOut(w, obj{"ok": true})
	case "load":
		p, ok := u.profs.get(body.Name)
		if !ok {
			writeErr(w, http.StatusNotFound, "no profile called "+body.Name, "profile")
			return
		}
		c := u.st.get()
		p.applyTo(&c)
		if m := currentModel(u.idx, c.Engine.Model); m != nil {
			c.Engine.switchTo(m, u.engs.get(engineDirs(c)))
		}
		if err := checkDevices(c.Engine.Devices); err != nil {
			writeErr(w, http.StatusBadRequest, "the profile holds bad card numbers: "+err.Error(), "profile")
			return
		}
		if err := u.st.set(c); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "save")
			return
		}
		note := ""
		if _, err := os.Stat(c.Engine.Model); err != nil {
			note = "the model file of this profile is not there any more: " + c.Engine.Model
		}
		if body.Start {
			if note != "" {
				writeErr(w, http.StatusConflict, note, "profile")
				return
			}
			u.eng.Stop()
			if err := u.eng.Start(); err != nil {
				writeErr(w, http.StatusConflict, err.Error(), "start")
				return
			}
		}
		jsonOut(w, obj{"ok": true, "note": note})
	case "delete":
		found, err := u.profs.delete(body.Name)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "profile")
			return
		}
		jsonOut(w, obj{"ok": true, "deleted": found})
	default:
		writeErr(w, http.StatusBadRequest, `action must be "save", "load" or "delete"`, "profile")
	}
}

func cleanModelDirs(in []string) ([]string, error) {
	home, _ := os.UserHomeDir()
	var out []string
	seen := map[string]bool{}
	for _, d := range in {
		d = strings.TrimSpace(d)
		if d == "" {
			continue
		}
		if d == "~" || strings.HasPrefix(d, "~/") {
			d = filepath.Join(home, strings.TrimPrefix(d, "~"))
		}
		if !filepath.IsAbs(d) {
			return nil, fmt.Errorf("model folder %q: give the whole path (it starts with / or ~/)", d)
		}
		d = filepath.Clean(d)
		if fi, err := os.Stat(d); err != nil || !fi.IsDir() {
			return nil, fmt.Errorf("model folder %q does not exist", d)
		}
		if !seen[d] {
			seen[d] = true
			out = append(out, d)
		}
	}
	if len(out) > 16 {
		return nil, errors.New("at most 16 model folders")
	}
	if len(out) == 0 {
		out = []string{filepath.Join(home, "models")}
	}
	return out, nil
}
