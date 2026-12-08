package main

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
)

type Config struct {
	Listen     string      `json:"listen"`
	Expose     bool        `json:"expose"`
	LAN        *bool       `json:"lan,omitempty"`
	ModelDirs  []string    `json:"model_dirs"`
	EngineDirs []string    `json:"engine_dirs"`
	Engine     EngineCfg   `json:"engine"`
	Repair     RepairCfg   `json:"repair"`
	Donate     Donate      `json:"donate"`
	Skin       SkinCfg     `json:"skin"`
	LogDir     string      `json:"log_dir"`
	Sampling   SamplingCfg `json:"sampling"`
	Bench      BenchCfg    `json:"bench"`
	People     []Person    `json:"people,omitempty"`
	PeopleKeys PeopleKeys  `json:"people_keys,omitempty"`
}

type Donate struct {
	Label string `json:"label"`
	URL   string `json:"url"`
}

type EngineCfg struct {
	Bin                string   `json:"bin"`
	BinPicked          string   `json:"bin_picked,omitempty"`
	Model              string   `json:"model"`
	Port               int      `json:"port"`
	ModelID            string   `json:"model_id"`
	MaxContext         int      `json:"max_context"`
	WindowAuto         bool     `json:"window_auto"`
	KVCapacity         string   `json:"kv_capacity"`
	Devices            []int    `json:"devices"`
	KVDtype            string   `json:"kv_dtype"`
	Spec               string   `json:"spec"`
	LoopPasses         int      `json:"loop_passes,omitempty"`
	LoopAdapter        string   `json:"loop_adapter,omitempty"`
	Loop1Draft         bool     `json:"loop1_draft,omitempty"`
	LoopCDOmega        string   `json:"loop_cd_omega,omitempty"`
	DraftTokens        int      `json:"draft_tokens"`
	MaxConcurrency     int      `json:"max_concurrency"`
	IdleLaneTTLMinutes string   `json:"idle_lane_ttl_minutes"`
	PictureChatMiB     int      `json:"chat_ram_mib"`
	MTPDraft           int      `json:"mtp_draft"`
	Sidecar            string   `json:"sidecar"`
	Vision             bool     `json:"vision"`
	RAMGiB             string   `json:"ram_gib"`
	twoCard            bool     `json:"-"`
	ReserveMIB         int      `json:"reserve_mib"`
	ExpertsGguf        string   `json:"experts_gguf,omitempty"`
	NoSwap             *bool    `json:"no_swap"`
	CAR                string   `json:"car"`
	SpecKeep           string   `json:"spec_keep"`
	SpecKeepServe      string   `json:"spec_keep_serve"`
	DFlashKeep         string   `json:"dflash_keep"`
	StochDraft         string   `json:"stoch_draft"`
	EmbedHost          bool     `json:"embed_host"`
	VisionMaxTokens    int      `json:"vision_max_tokens,omitempty"`
	QueueWaitSeconds   int      `json:"queue_wait_seconds"`
	KVHostTier         *bool    `json:"kv_host_tier"`
	KVHostHeadroomMB   int      `json:"kv_host_headroom_mb"`
	KVHostTierFlash    *bool    `json:"kv_host_tier_flash"`
	PrefixReuse        bool     `json:"prefix_reuse"`
	PreserveThinking   bool     `json:"preserve_thinking"`
	ReasoningEffort    string   `json:"reasoning_effort"`
	APIKey             string   `json:"api_key"`
	ExtraArgs          []string `json:"extra_args"`

	KeysFile string `json:"-"`
	AdminKey string `json:"-"`
}

type RepairCfg struct {
	Enabled       bool   `json:"enabled"`
	Clamp         bool   `json:"clamp"`
	ThinkingOnly  bool   `json:"thinking_only"`
	ToolCalls     bool   `json:"tool_calls"`
	Summary       bool   `json:"summary"`
	LoopGuard     bool   `json:"loop_guard"`
	EchoGuard     bool   `json:"echo_guard"`
	MaxRetries    int    `json:"max_retries"`
	HistoryClean  bool   `json:"history_clean"`
	RunawayTokens int    `json:"runaway_tokens"`
	WatchReasks   bool   `json:"watch_reasks"`
	BufferStreams bool   `json:"buffer_streams"`
	StepOff       bool   `json:"step_off"`
	StepDown      bool   `json:"step_down"`
	LoopLower     bool   `json:"loop_lower"`
	LowerStyle    string `json:"lower_style"`

	SummaryMaxChars int  `json:"summary_max_chars"`
	SummaryCondense bool `json:"summary_condense"`
	SummaryPins     bool `json:"summary_pins"`
	SummaryNoThink  bool `json:"summary_no_think"`

	RunThreshold     int       `json:"run_threshold"`
	PeriodMinChars   int       `json:"period_min_chars"`
	PeriodMinRepeats int       `json:"period_min_repeats"`
	MaxPeriod        int       `json:"max_period"`
	PenaltySteps     []float64 `json:"penalty_steps"`
	RepeatAdvise     int       `json:"repeat_advise"`
	RepeatStop       int       `json:"repeat_stop"`

	SharpTerse bool `json:"sharp_terse"`
}

func findEngineBin() string {
	if exe, err := os.Executable(); err == nil {
		p := filepath.Join(filepath.Dir(exe), "starlight-serve")
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
			return p
		}
	}
	if p, err := exec.LookPath("starlight-serve"); err == nil {
		return p
	}
	return ""
}

func defaultConfig() Config {
	home, _ := os.UserHomeDir()
	return Config{
		Listen:    "127.0.0.1:8190",
		ModelDirs: []string{filepath.Join(home, "models")},
		LogDir:    filepath.Join(home, ".local", "state", "starlight-launcher"),
		Engine: EngineCfg{
			Bin:         findEngineBin(),
			Port:        8192,
			ModelID:     "qwen3.8-27b",
			MaxContext:  98304,
			WindowAuto:  true,
			KVDtype:     "q4_0",
			Spec:        "mtp",
			DraftTokens: 7,
			MTPDraft:    3,
			RAMGiB:      "",
			ReserveMIB:  1024,
			PrefixReuse: true,
		},
		Repair: RepairCfg{
			Enabled: true, Clamp: true, ThinkingOnly: true, ToolCalls: true, Summary: true, LoopGuard: true, HistoryClean: true,
			MaxRetries: 2, RunawayTokens: 40000, WatchReasks: true, SummaryMaxChars: 40000, SummaryNoThink: true, SummaryCondense: true, SummaryPins: true, RunThreshold: 1024, PeriodMinChars: 600, PeriodMinRepeats: 6, MaxPeriod: 400,
			PenaltySteps: []float64{1.05, 1.1, 1.2}, RepeatAdvise: defaultRepeatAdvise, RepeatStop: defaultRepeatStop,
		},
		Donate: Donate{Label: "Support the project"},
		Skin:   defaultSkin(),
		Bench:  defaultBench(),
	}
}

func (c RepairCfg) loopParams() loopParams {
	return loopParams{RunThreshold: c.RunThreshold, PeriodMinChars: c.PeriodMinChars, PeriodMinRepeats: c.PeriodMinRepeats, MaxPeriod: c.MaxPeriod}
}

type store struct {
	mu   sync.RWMutex
	path string
	cfg  Config
}

func loadStore(path string) (*store, error) {
	s := &store{path: path, cfg: defaultConfig()}
	b, err := os.ReadFile(path)
	if err == nil {
		if err := json.Unmarshal(b, &s.cfg); err != nil {
			return nil, err
		}
		var probe struct {
			Engine map[string]json.RawMessage `json:"engine"`
		}
		if json.Unmarshal(b, &probe) == nil {
			_, has := probe.Engine["window_auto"]
			_, typed := probe.Engine["max_context"]
			if !has && typed {
				s.cfg.Engine.WindowAuto = false
			}
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	return s, nil
}

func (s *store) get() Config {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.cfg
}

func (s *store) set(c Config) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cfg = c
	if s.path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return err
	}
	b, _ := json.MarshalIndent(c, "", "  ")
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}
