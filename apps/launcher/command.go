package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

type engineCaps struct {
	NoEmbedHost     bool
	LacksEmbedHost  bool
	CAR             bool
	SpecKeep        bool
	Stoch           bool
	QueueWait       bool
	VisionMaxTokens bool
	KVHostTier      bool
	ReasoningEffort bool
	MaxConc         bool
	IdleLaneTTL     bool
	D2OneLane       bool
	D2Pictures      bool
	D2PicsOneCard   bool
	PictureChats    bool
	CheckServes     bool
	Keys            bool
	LacksRepetition bool
	TensorSplit     bool
	LoopAdapter     bool
	Loop1Draft      bool
}

func readCaps(bin string) engineCaps {
	t, ok := fileTokens(bin, scanTokens())
	c := engineCaps{NoEmbedHost: t["--no-embed-host"], CAR: t["--car\x00"], SpecKeep: t["--spec-keep-p\x00"], Stoch: t[stochEnvName], KVHostTier: t["--kv-host-tier\x00"], QueueWait: t["--pending-timeout-ms\x00"], ReasoningEffort: t["--reasoning-effort\x00"], VisionMaxTokens: t["--vision-max-tokens\x00"], MaxConc: t["--max-concurrency\x00"], IdleLaneTTL: t["--idle-lane-ttl-s\x00"], D2OneLane: t[d2OneLaneToken], D2Pictures: t[d2PicturesToken] || t[d2PicturesOneCardToken], D2PicsOneCard: t[d2PicturesOneCardToken], PictureChats: t[pictureChatsToken], CheckServes: t["--check-serves\x00"],
		TensorSplit: t["--tp2\x00"] && t["--pp-device\x00"], Keys: t["--api-keys-file\x00"] && t["--admin-key\x00"],
		LoopAdapter: t["--loop-adapter\x00"] && t["--loop-passes\x00"], Loop1Draft: t["--drafter loop1 needs"]}
	c.LacksEmbedHost = ok && !t["--embed-host"]
	c.LacksRepetition = ok && !t["repetition_penalty"]
	return scopedCaps(bin, c, t, ok)
}

func tableDefault(vendor string) bool { return vendor == "amd" }

func orDefault(v, d int) int {
	if v <= 0 {
		return d
	}
	return v
}

func buildArgs(c EngineCfg) []string {
	a, _ := buildCommand(c, "27b", "", engineCaps{})
	return a
}

func buildCommand(c EngineCfg, family, vendor string, caps engineCaps) (args []string, env []string) {
	if family == "flash" {
		return buildFlash(c, vendor, caps)
	}
	if vendor == "amd" {
		caps.MaxConc = false
		caps.PictureChats = false
	}
	return build27B(c, caps), append(stochEnv(c, caps), tp2Env(c, vendor)...)
}

const d2OneLaneToken = "need lanes in [1,"

const d2PicturesToken = "one card cannot read pictures with DFlash2"

const d2PicturesOneCardToken = "DFlash2 reads pictures on one card"

const pictureChatsToken = "took its chat back from the RAM copy"

const (
	pictureChatMiB   = 1024
	pictureChatSlots = 2
)

func pictureChatsCopy(chats, perChatMiB int) (mib, slots int) {
	return chats * perChatMiB, chats * pictureChatSlots
}

func tp2Env(c EngineCfg, vendor string) []string {
	if len(c.Devices) < 2 || vendor == "amd" {
		return nil
	}
	return []string{"STARLIGHT_ALLOW_NVFP4_TP2=1"}
}

func argsHave(args []string, flag string) bool {
	for _, a := range args {
		if a == flag || strings.HasPrefix(a, flag+"=") {
			return true
		}
	}
	return false
}

func appendEnvOnce(env []string, extra ...string) []string {
	have := map[string]bool{}
	for _, kv := range env {
		if k, _, ok := strings.Cut(kv, "="); ok {
			have[k] = true
		}
	}
	for _, kv := range extra {
		if k, _, ok := strings.Cut(kv, "="); ok {
			if have[k] {
				continue
			}
			have[k] = true
		}
		env = append(env, kv)
	}
	return env
}

const (
	stochEnvName    = "STARLIGHT_D2_STOCH_TAU"
	defaultStochTau = "1"
)

var stochNumRe = regexp.MustCompile(`^([0-9]+(\.[0-9]{1,3})?|\.[0-9]{1,3})$`)

func normalizeStoch(s string) (string, error) {
	v := strings.ToLower(strings.TrimSpace(s))
	switch v {
	case "", "on", "default", "auto":
		return "", nil
	case "off", "0", "no", "none", "plain":
		return "off", nil
	}
	if stochNumRe.MatchString(v) {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			if f == 0 {
				return "off", nil
			}
			if f >= 0.05 && f <= 4 {
				return strconv.FormatFloat(f, 'f', -1, 64), nil
			}
		}
	}
	return "", fmt.Errorf("stochastic drafting must be on (empty), off, or a strength from 0.05 to 4 (the default is %s); got %q", defaultStochTau, s)
}

func (c EngineCfg) dflashOneCard() bool {
	return c.Spec == "dflash2" && c.cardCount() == 1
}

var dflashKeepNumRe = regexp.MustCompile(`^([0-9]+(\.[0-9]{1,3})?|\.[0-9]{1,3})$`)

func normalizeDFlashKeep(s string) (string, error) {
	v := strings.ToLower(strings.TrimSpace(s))
	switch v {
	case "", "off", "0", "no", "none", "exact":
		return "", nil
	case "on", "default", "auto", "yes":
		return "on", nil
	}
	if dflashKeepNumRe.MatchString(v) {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 && f <= 1 {
			return v, nil
		}
	}
	return "", fmt.Errorf("the DFlash confidence tick must be off (empty), on, or a number above 0 and at most 1 (on is %s); got %q", defaultSpecKeep, s)
}

func (c EngineCfg) dflashConfidence(caps engineCaps) bool {
	if !caps.SpecKeep || !c.dflashOneCard() {
		return false
	}
	dk, err := normalizeDFlashKeep(c.DFlashKeep)
	return err == nil && dk != ""
}

func (c EngineCfg) serveKeep() (string, error) {
	if c.Spec != "dflash2" {
		return normalizeSpecKeep(c.SpecKeepServe)
	}
	dk, err := normalizeDFlashKeep(c.DFlashKeep)
	if err != nil {
		return "", err
	}
	switch dk {
	case "":
		return "off", nil
	case "on":
		return defaultSpecKeep, nil
	}
	return normalizeSpecKeep(dk)
}

func stochEnv(c EngineCfg, caps engineCaps) []string {
	if c.Spec != "dflash2" || !caps.Stoch {
		return nil
	}
	v, err := normalizeStoch(c.StochDraft)
	if err != nil {
		return nil
	}
	if c.dflashConfidence(caps) {
		return []string{stochEnvName + "=0"}
	}
	if v == "off" {
		return []string{stochEnvName + "=0"}
	}
	if v == "" {
		v = defaultStochTau
	}
	return []string{stochEnvName + "=" + v}
}

const (
	hostTierStep       = 4096
	hostTierHeadroomMB = 384
)

func (c EngineCfg) tierOn(caps engineCaps) bool {
	return caps.KVHostTier && c.KVDtype == "q4_0" && len(c.Devices) < 2 && (c.KVHostTier == nil || *c.KVHostTier)
}

func (c EngineCfg) tierOnFlash(caps engineCaps) bool {
	kv := c.KVDtype
	if kv == "" {
		kv = "q4"
	}
	return caps.KVHostTier && kv == "q4" && c.KVHostTierFlash != nil && *c.KVHostTierFlash
}

func (c EngineCfg) windowSent(caps engineCaps) int {
	maxCtx := c.MaxContext
	if maxCtx <= 0 {
		maxCtx = 98304
	}
	if c.tierOn(caps) {
		if maxCtx = maxCtx / hostTierStep * hostTierStep; maxCtx < hostTierStep {
			maxCtx = hostTierStep
		}
	}
	return maxCtx
}

func build27B(c EngineCfg, caps engineCaps) []string {
	maxCtx := c.windowSent(caps)
	tier := c.tierOn(caps)
	a := []string{c.Model, "--host", "127.0.0.1", "--port", strconv.Itoa(c.Port), "--model-id", c.ModelID, "--max-context", strconv.Itoa(maxCtx)}
	if c.KVCapacity != "" && !tier {
		a = append(a, "--kv-capacity", c.KVCapacity)
	} else {
		a = append(a, "--kv-capacity", strconv.Itoa(maxCtx))
	}
	if c.KVDtype != "" {
		a = append(a, "--kv-dtype", c.KVDtype)
	}
	if tier {
		a = append(a, "--kv-host-tier", "--kv-host-tier-headroom-mb", strconv.Itoa(orDefault(c.KVHostHeadroomMB, hostTierHeadroomMB)))
	}
	if len(c.Devices) > 0 {
		ids := make([]string, len(c.Devices))
		for i, d := range c.Devices {
			ids[i] = strconv.Itoa(d)
		}
		a = append(a, "--devices", strings.Join(ids, ","))
	}
	if n := lanesToSend(c, caps); n > 0 {
		a = append(a, "--max-concurrency", strconv.Itoa(n))
	}
	switch c.Spec {
	case "", "off":
	case "mtp":
		a = append(a, "--spec", "mtp", "--draft-tokens", strconv.Itoa(orDefault(c.MTPDraft, 3)))
	default:
		a = append(a, "--spec", c.Spec, "--draft-tokens", strconv.Itoa(orDefault(c.DraftTokens, 7)))
		if c.Sidecar != "" {
			a = append(a, "--dflash2-sidecar", c.Sidecar)
		}
	}
	if caps.SpecKeep && (c.Spec == "mtp" || c.dflashOneCard()) {
		if sk, err := c.serveKeep(); err == nil {
			a = append(a, "--spec-keep-p", specKeepValueServe(sk))
		}
	}
	if c.Vision && (c.Spec != "dflash2" || len(c.Devices) >= 2 || caps.D2PicsOneCard) {
		a = append(a, "--vision")
		if caps.VisionMaxTokens {
			a = append(a, "--vision-max-tokens", strconv.Itoa(orDefault(c.VisionMaxTokens, orDefault(visionBudgetForModel(c.Model), pictureBudget("27b")))))
		}
		if pictureChatsCopyShown(c, caps) && !argsHave(c.ExtraArgs, "--host-kv-mib") {
			mib, slots := pictureChatsCopy(lanesToSend(c, caps), c.pictureChatMiBNow())
			a = append(a, "--host-kv-mib", strconv.Itoa(mib), "--host-state-slots", strconv.Itoa(slots))
		}
	}
	if c.EmbedHost {
		if !caps.LacksEmbedHost {
			a = append(a, "--embed-host")
		}
	} else if caps.NoEmbedHost {
		a = append(a, "--no-embed-host")
	}
	if !c.PrefixReuse {
		a = append(a, "--no-prefix-reuse")
	}
	if c.PreserveThinking {
		a = append(a, "--preserve-thinking")
	}
	if c.ReasoningEffort != "" {
		a = append(a, "--reasoning-effort", c.ReasoningEffort)
	}
	if c.APIKey != "" {
		a = append(a, "--api-key", c.APIKey)
	}
	if c.KeysFile != "" {
		a = append(a, "--api-keys-file", c.KeysFile)
		if c.AdminKey != "" {
			a = append(a, "--admin-key", c.AdminKey)
		}
	}
	if caps.QueueWait || c.QueueWaitSeconds > 0 {
		a = append(a, "--pending-timeout-ms", strconv.Itoa(1000*orDefault(c.QueueWaitSeconds, defaultQueueWaitSeconds)))
	}
	return append(a, c.ExtraArgs...)
}

const defaultQueueWaitSeconds = 60

const flashPictureFile = "mmproj-Qwen3.8-Flash-Next-BF16.gguf"

const flashPictureDir = "flash_next_vision"

func flashPictureFileFor(model string) string {
	dirs := []string{filepath.Dir(model)}
	if real, err := filepath.EvalSymlinks(model); err == nil && filepath.Dir(real) != dirs[0] {
		dirs = append(dirs, filepath.Dir(real))
	}
	var cand []string
	for _, d := range dirs {
		cand = append(cand, filepath.Join(d, flashPictureFile), filepath.Join(d, flashPictureDir, flashPictureFile))
	}
	cand = append(cand, filepath.Join(filepath.Dir(filepath.Dir(model)), flashPictureDir, flashPictureFile))
	for _, p := range cand {
		if isFile(p) {
			return p
		}
	}
	return ""
}

const visionHelperName = "flash_vision_cpu"

func visionHelperFor(bin string, extra []string) string {
	for i, a := range extra {
		if a == "--vision-helper" && i+1 < len(extra) {
			if isExecutable(extra[i+1]) {
				return extra[i+1]
			}
			return ""
		}
	}
	real := bin
	if r, err := filepath.EvalSymlinks(bin); err == nil {
		real = r
	}
	if p := filepath.Join(filepath.Dir(real), visionHelperName); isExecutable(p) {
		return p
	}
	return ""
}

func isExecutable(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.Mode().IsRegular() && fi.Mode().Perm()&0o111 != 0
}

var ramGiBRe = regexp.MustCompile(`(?i)^(auto|[0-9]{1,3}(\.[0-9]{1,2})?)$`)

func argAfter(args []string, flag string) (string, bool) {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1], true
		}
	}
	return "", false
}

var carNumRe = regexp.MustCompile(`^([0-9]+(\.[0-9]{1,3})?|\.[0-9]{1,3})$`)

func normalizeCAR(s string) (string, error) {
	v := strings.ToLower(strings.TrimSpace(s))
	switch v {
	case "", "on", "default", "auto":
		return "", nil
	case "off", "0", "no", "none", "plain":
		return "off", nil
	}
	if carNumRe.MatchString(v) {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			if f == 0 {
				return "off", nil
			}
			if f >= 0.05 && f <= 2 {
				return strconv.FormatFloat(f, 'f', -1, 64), nil
			}
		}
	}
	return "", fmt.Errorf("cache-aware routing (CAR) must be on (empty), off, or a strength from 0.05 to 2 (the engine's own is 0.4); got %q", s)
}

const defaultSpecKeep = "0.15"

var specKeepNumRe = regexp.MustCompile(`^([0-9]+(\.[0-9]{1,3})?|\.[0-9]{1,3})$`)

func normalizeSpecKeep(s string) (string, error) {
	v := strings.ToLower(strings.TrimSpace(s))
	switch v {
	case "", "off", "0", "no", "none", "exact":
		return "off", nil
	case "on", "default", "auto":
		return defaultSpecKeep, nil
	}
	if specKeepNumRe.MatchString(v) {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			if f == 0 {
				return "off", nil
			}
			if f > 0 && f <= 1 {
				return strconv.FormatFloat(f, 'f', -1, 64), nil
			}
		}
	}
	return "", fmt.Errorf("the confidence setting must be off (empty) = the exact rule, on, or a number above 0 and at most 1; got %q", s)
}

func specKeepValue(kept string) string {
	switch kept {
	case "", "off":
		return "0"
	}
	return kept
}

func specKeepValueServe(kept string) string {
	if kept == "" || kept == "off" {
		return "0"
	}
	return kept
}

func buildFlash(c EngineCfg, vendor string, caps engineCaps) (args []string, env []string) {
	target := targetOfBin(c.Bin)
	maxCtx := c.MaxContext
	if maxCtx <= 0 {
		maxCtx = 98304
	}
	a := []string{"--gguf", c.Model}
	loopAdapter := resolveLoopAdapterForCfg(c)
	if c.LoopPasses > 1 && caps.LoopAdapter && loopAdapter != "" {
		a = append(a, "--loop-adapter", loopAdapter, "--loop-passes", strconv.Itoa(c.LoopPasses))
		if omega := strings.TrimSpace(c.LoopCDOmega); omega != "" {
			a = append(a, "--loop-cd-omega", omega)
		}
	}
	if c.LoopPasses > 1 && c.Loop1Draft && caps.Loop1Draft {
		a = append(a, "--drafter", "loop1", "--spec", strconv.Itoa(orDefault(c.MTPDraft, 3)))
	} else if c.Spec == "mtp" {
		a = append(a, "--drafter", "mtp", "--spec", strconv.Itoa(orDefault(c.MTPDraft, 3)))
	}
	a = append(a, "--serve", strconv.Itoa(c.Port), "--host", "127.0.0.1", "--model-id", c.ModelID, "--max-ctx", strconv.Itoa(maxCtx))
	two := flashTP2(c, vendor, caps)
	if two {
		a = append(a, "--host-arena-gib", "0")
	}
	if len(c.Devices) > 0 {
		a = append(a, "--device", strconv.Itoa(c.Devices[0]))
		if two {
			a = append(a, "--tp2", "--pp-device", strconv.Itoa(c.Devices[1]))
		}
	}
	c.twoCard = two
	availAtStart := memAvailableGiB()
	ram := ramNumberForStart(c, availAtStart)
	if ram != "" && ramGiBRe.MatchString(ram) && ramBoxUsed(c) {
		a = append(a, "--ram-gib", ram)
	}
	if p := strings.TrimSpace(c.ExpertsGguf); p != "" {
		a = append(a, "--experts-gguf", p)
	}
	if car, err := normalizeCAR(c.CAR); err == nil && car != "" && caps.CAR {
		a = append(a, "--car", car)
	}
	if caps.SpecKeep {
		if sk, err := normalizeSpecKeep(c.SpecKeep); err == nil {
			a = append(a, "--spec-keep-p", specKeepValue(sk))
		}
	}
	if c.Vision {
		if mm := flashPictureFileFor(c.Model); mm != "" {
			a = append(a, "--vision-mmproj", mm, "--vision-threads", "6", "--vision-max-tokens", strconv.Itoa(pictureBudget("flash")))
		}
	}
	if c.tierOnFlash(caps) && !two {
		a = append(a, "--kv-host-tier")
	}
	if n := flashLanesToSend(c, caps, vendor); n > 1 {
		a = append(a, "--lanes", strconv.Itoa(n))
		if caps.IdleLaneTTL {
			if _, ttlSec, err := normalizeIdleLaneTTL(c.IdleLaneTTLMinutes); err == nil {
				a = append(a, "--idle-lane-ttl-s", strconv.Itoa(ttlSec))
			}
		}
	}
	if caps.Keys && c.KeysFile != "" {
		a = append(a, "--api-keys-file", c.KeysFile)
		if c.AdminKey != "" {
			a = append(a, "--admin-key", c.AdminKey)
		}
		if c.APIKey != "" {
			a = append(a, "--api-key", c.APIKey)
		}
	}
	a = append(a, c.ExtraArgs...)
	kv := c.KVDtype
	if kv == "" {
		kv = "q4"
	}
	res := c.ReserveMIB
	if res <= 0 {
		res = 1024
	}
	env = []string{"STARLIGHT_FN_KV_DTYPE=" + kv}
	if target == targetRDNA3 {
		if res < 1024 {
			res = 1024
		}
		env = append(env, fmt.Sprintf("STARLIGHT_FN_RESERVE_MIB=%d", res), "STARLIGHT_FN_QUEUE_PRIME=0", "STARLIGHT_FN_ZEROCOPY=0")
	}
	switch {
	case two:
		env = append(env, flashTP2Env(c, ram)...)
	case vendor == "amd":
		env = append(env, "STARLIGHT_FN_SEL_ROW=1")
	case vendor == "nvidia":
		env = append(env, "STARLIGHT_FN_COPY=8,7")
	}
	if pin, ok := declaredPinGiB(c); ok {
		env = append(env, "STARLIGHT_FN_PIN_GIB="+pin)
	}
	return a, env
}

var activeGPUArchHook func() string

var detectGPUsHereHook func() []GPU

func detectGPUsForCheck() []GPU {
	if detectGPUsHereHook != nil {
		return detectGPUsHereHook()
	}
	return detectGPUsHere(runCmd)
}

func makerOfTarget(t string) string {
	switch t {
	case targetBlackwell:
		return "nvidia"
	case targetRDNA4, targetRDNA3:
		return "amd"
	}
	return ""
}

func activeGPUArchFor(binTarget string) string {
	want := makerOfTarget(binTarget)
	if want == "" && (binTarget == "amd" || binTarget == "nvidia") {
		want = binTarget
	}
	if activeGPUArchHook != nil {
		t := activeGPUArchHook()
		if m := makerOfTarget(t); m != "" && want != "" && m != want {
			return ""
		}
		return t
	}
	for _, g := range detectGPUsForCheck() {
		if want != "" && g.Vendor != want {
			continue
		}
		if g.Target != "" {
			return g.Target
		}
	}
	return ""
}

func checkRun(c EngineCfg, m *Supported, bin string) error {
	if err := checkRunStatic(c, m, bin); err != nil {
		return err
	}
	return engineServes(c, m, bin)
}

func checkRunStatic(c EngineCfg, m *Supported, bin string) error {
	fam := familyOfEngine(filepath.Base(bin))
	if fam != "" && fam != m.Family {
		return fmt.Errorf("%s is a %s model and %q is an engine program for %s: choose an engine program for %s", m.Title, families[m.Family].Name, filepath.Base(bin), families[fam].Name, families[m.Family].Name)
	}
	if ev := engineVendor(bin); m.Vendor != "" && ev != "" && ev != m.Vendor {
		return fmt.Errorf("%s is made for %s cards; the engine program %q is built for %s cards", m.Title, makerName(m.Vendor), filepath.Base(bin), makerName(ev))
	}
	if binTarget := targetOfBin(bin); binTarget != "" {
		if tgt := activeGPUArchFor(binTarget); tgt != "" && binTarget != tgt {
			return fmt.Errorf("this engine program was built for %s cards, but the active card is %s: choose the %s engine program on the page", binTarget, tgt, tgt)
		}
	}
	if bad := missingFormats(bin, m.Needs); len(bad) > 0 {
		return fmt.Errorf("this engine program was built without %s, so it cannot open %s: choose the latest engine program on the page", strings.Join(bad, ", "), m.Title)
	}
	kv := c.KVDtype
	if kv == "" {
		kv = m.defaultKV()
	}
	if ev := engineVendor(bin); !m.allowsKVFor(ev, kv) {
		return fmt.Errorf("%s supports these cache types%s: %s (the settings say %q)", m.Title, onMakerCards(ev), strings.Join(m.kvFor(ev), ", "), c.KVDtype)
	}
	spec := c.Spec
	if spec == "" {
		spec = "off"
	}
	if !m.allowsSpec(spec) {
		return fmt.Errorf("%s supports these speculative modes: %s (the settings say %q)", m.Title, specNames(m.Spec), c.Spec)
	}
	tgt := targetOfBin(bin)
	if need, n := m.cardsNeed(tgt), len(c.Devices); n < need && need > 1 && len(m.cardCounts(tgt)) == 0 {
		return fmt.Errorf("%s needs %d or more cards (it is bigger than one card holds): tick them under Start the model", m.Title, need)
	}
	if err := checkTargets(m, tgt); err != nil {
		return err
	}
	if err := checkCardCounts(c.Devices, m, tgt); err != nil {
		return err
	}
	if m.Family == "flash" && len(c.Devices) > 1 && len(m.cardCounts(tgt)) == 0 && !flashTP2(c, engineVendor(bin), readCaps(bin)) {
		return errors.New(flashCardsMsg)
	}
	if err := checkLanes(c, readCaps(bin), m.Family == "flash", engineVendor(bin)); err != nil {
		return err
	}
	if m.Family != "flash" && engineVendor(bin) != "amd" {
		if err := checkDraft(c, kv); err != nil {
			return err
		}
		if err := checkBatchedKV(c, kv); err != nil {
			return err
		}
	}
	if spec == "dflash2" && c.Sidecar == "" {
		return errors.New(noDrafterMessage(m, engineVendor(bin)))
	}
	if c.Vision && spec == "dflash2" && len(c.Devices) >= 2 && engineVendor(bin) == "amd" {
		return errors.New("pictures and DFlash2 on the AMD cards run on one card: tick one card, choose MTP, or switch pictures off")
	}
	if c.Vision && spec == "dflash2" && len(c.Devices) >= 2 && !readCaps(bin).D2Pictures {
		return errors.New("this engine program cannot read pictures with DFlash2 (it is older than that): choose a newer program, choose MTP, or switch pictures off")
	}
	if c.Vision && spec == "dflash2" && len(c.Devices) < 2 && !readCaps(bin).D2PicsOneCard {
		return errors.New("this engine program cannot read pictures with DFlash2 on one card (it is older than that): choose a newer program, tick both cards (NVIDIA), choose MTP, or switch pictures off")
	}
	if c.Vision && spec == "dflash2" && !c.picturesRow(m, engineVendor(bin), readCaps(bin)) {
		return errors.New("DFlash2 with pictures is confirmed only for the starts the list has a window for with pictures on (this maker's cards, a file, a cache type, a drafter and a number of cards and chats that were measured; a window measured without pictures gives up what the picture part takes, known for the q4_0 cache on one card); this start is not one of them: choose another one, choose MTP, or switch pictures off")
	}
	if c.Vision && m.Family == "flash" && flashPictureFileFor(c.Model) == "" {
		return fmt.Errorf("pictures need the file %s next to the model (or in a folder %s beside it), and it is not there", flashPictureFile, flashPictureDir)
	}
	if c.Vision && m.Family == "flash" && visionHelperFor(bin, c.ExtraArgs) == "" {
		return fmt.Errorf("pictures need the image reader program %s next to the engine program (%s), and it is not there or cannot run: put it there (tools/vision/build_flash_vision_cpu.sh makes it), or switch pictures off", visionHelperName, filepath.Dir(bin))
	}
	if m.Family != "flash" {
		stoch, err := normalizeStoch(c.StochDraft)
		if err != nil {
			return err
		}
		if stoch != "" && spec == "dflash2" && !readCaps(bin).Stoch {
			return fmt.Errorf("this engine program has no stochastic drafting: choose a newer build, or set it back to on (the settings say %q)", c.StochDraft)
		}
		sks, err := normalizeSpecKeep(c.SpecKeepServe)
		if err != nil {
			return err
		}
		if sks != "off" && spec == "mtp" && !readCaps(bin).SpecKeep {
			return fmt.Errorf("this engine program has no confidence setting (--spec-keep-p): choose a newer build, or leave the confidence setting unticked (the settings say %q)", c.SpecKeepServe)
		}
		dk, err := normalizeDFlashKeep(c.DFlashKeep)
		if err != nil {
			return err
		}
		if dk != "" && spec == "dflash2" && !readCaps(bin).SpecKeep {
			return fmt.Errorf("this engine program has no confidence setting (--spec-keep-p), so the DFlash confidence tick cannot be on: choose a newer build, or untick it (the settings say %q)", c.DFlashKeep)
		}
	}
	if m.Family == "flash" && c.RAMGiB != "" && !ramGiBRe.MatchString(strings.TrimSpace(c.RAMGiB)) {
		return fmt.Errorf("system RAM for the experts must be a number of GiB (the settings say %q)", c.RAMGiB)
	}
	if m.Family == "flash" {
		if p := strings.TrimSpace(c.ExpertsGguf); p != "" && !isFile(p) {
			return fmt.Errorf("experts file %q is missing", p)
		}
	}
	if m.Family == "flash" {
		car, err := normalizeCAR(c.CAR)
		if err != nil {
			return err
		}
		if car != "" && !readCaps(bin).CAR {
			return fmt.Errorf("this Flash engine program has no switch for cache-aware routing (CAR): choose a newer build, or set CAR back to on (the settings say %q)", c.CAR)
		}
		sk, err := normalizeSpecKeep(c.SpecKeep)
		if err != nil {
			return err
		}
		if sk != "" && sk != "off" && !readCaps(bin).SpecKeep {
			return fmt.Errorf("this Flash engine program has no confidence setting (--spec-keep-p): choose a newer build, or set it back to on (the settings say %q)", c.SpecKeep)
		}
		if _, _, err := normalizeIdleLaneTTL(c.IdleLaneTTLMinutes); err != nil {
			return err
		}
		if c.LoopPasses < 0 || c.LoopPasses > 3 {
			return fmt.Errorf("loop passes must be 1, 2 or 3 (got %d)", c.LoopPasses)
		}
		if c.Loop1Draft && c.LoopPasses < 2 {
			return errors.New("Loop-1 speculative drafting needs 2 or 3 loops")
		}
		if c.LoopPasses > 1 {
			caps := readCaps(bin)
			if !caps.LoopAdapter {
				return errors.New("this Flash engine program does not support looped depth (--loop-adapter / --loop-passes): choose a newer build or set Loops to 1")
			}
			if c.Loop1Draft && !caps.Loop1Draft {
				return errors.New("this Flash engine program does not support --drafter loop1: choose a newer build or turn Loop-1 drafting off")
			}
			if p := strings.TrimSpace(c.LoopAdapter); p != "" && !isFile(p) {
				return fmt.Errorf("loop adapter file %q is missing", p)
			}
			if resolveLoopAdapterForCfg(c) == "" {
				return errors.New("looped depth needs ckpt_final.safetensors (under looped_qwen3_8_flash_next in your model folders, or LoopAdapter set)")
			}
		}
	} else if c.LoopPasses > 1 || c.Loop1Draft || strings.TrimSpace(c.LoopAdapter) != "" {
		return errors.New("looped depth is only supported for Qwen Flash models")
	}
	return nil
}

func resolveLoopAdapterForCfg(c EngineCfg) string {
	if p := strings.TrimSpace(c.LoopAdapter); p != "" {
		if isFile(p) {
			return p
		}
		return ""
	}
	return resolveLoopAdapter(nil, c.Model)
}

const defaultIdleLaneTTLMinutes = 15

func normalizeIdleLaneTTL(raw string) (norm string, seconds int, err error) {
	v := strings.ToLower(strings.TrimSpace(raw))
	if v == "" {
		return "", defaultIdleLaneTTLMinutes * 60, nil
	}
	if v == "off" || v == "none" || v == "no" || v == "0" {
		return "off", 0, nil
	}
	n, convErr := strconv.Atoi(v)
	if convErr != nil || n < 1 || n > 1440 {
		return "", 0, fmt.Errorf("idle chat expiry must be empty (%d minutes), off/0, or 1 to 1,440 minutes (got %q)", defaultIdleLaneTTLMinutes, raw)
	}
	return strconv.Itoa(n), n * 60, nil
}

func checkCardCounts(devices []int, m *Supported, target string) error {
	if counts := m.cardCounts(target); len(counts) > 0 {
		if n := len(devices); n != 0 && !containsInt(counts, n) {
			return fmt.Errorf("%s runs on %s dies at once on %s cards (the program splits the model over them): tick %s", m.Title, countsWords(counts), targetName(target), countsWords(counts))
		}
	}
	return nil
}

const flashCardsMsg = "Flash runs on one card with this engine program: tick only one (two cards need the NVIDIA Flash program that has the tensor split, and exactly two cards)"

func checkFlashCards(devices []int, m *Supported, target, bin, vendor string) error {
	if m != nil && m.Family == "flash" && len(m.cardCounts(target)) == 0 && len(devices) > flashCards(bin, vendor) {
		return errors.New(flashCardsMsg)
	}
	return nil
}

func checkTargets(m *Supported, target string) error {
	if len(m.Targets) == 0 || target == "" || contains(m.Targets, target) {
		return nil
	}
	names := make([]string, len(m.Targets))
	for i, t := range m.Targets {
		names[i] = targetName(t)
	}
	return fmt.Errorf("%s is made for %s cards; the engine program is built for %s cards", m.Title, strings.Join(names, " or "), targetName(target))
}

func countsWords(c []int) string {
	s := make([]string, len(c))
	for i, n := range c {
		s[i] = strconv.Itoa(n)
	}
	if len(s) > 1 {
		return strings.Join(s[:len(s)-1], ", ") + " or " + s[len(s)-1]
	}
	return s[0]
}

func makerName(v string) string {
	switch v {
	case "amd":
		return "AMD"
	case "nvidia":
		return "NVIDIA"
	}
	return v
}

func onMakerCards(v string) string {
	if v == "" {
		return ""
	}
	return " on " + makerName(v) + " cards"
}

func specNames(l []string) string {
	out := make([]string, len(l))
	for i, s := range l {
		switch s {
		case "mtp":
			out[i] = "MTP"
		case "dflash2":
			out[i] = "DFlash2"
		case "off":
			out[i] = "off"
		default:
			out[i] = s
		}
	}
	return strings.Join(out, ", ")
}
