package main

import (
	"errors"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
)

type lanesRule struct {
	Min, Max int
	Auto     int
}

func lanesFor(cards int, spec string) lanesRule {
	switch {
	case cards >= 2 && spec == "dflash2":
		return lanesRule{Min: 1, Max: 3}
	case cards >= 2:
		return lanesRule{Min: 1, Max: 4}
	default:
		return lanesRule{Min: 1, Max: 1}
	}
}

func lanesForConfig(c EngineCfg) lanesRule {
	return lanesFor(c.cardCount(), c.specOf())
}

func lanesForFamily(cards int, spec, family string) lanesRule {
	if family == "flash" {
		if cards == 2 && spec != "dflash2" {
			return lanesRule{Min: 1, Max: 2}
		}
		if cards == 1 && spec != "dflash2" {
			return lanesRule{Min: 1, Max: 2}
		}
		return lanesRule{Min: 1, Max: 1}
	}
	return lanesFor(cards, spec)
}

func (c EngineCfg) flashLanesNow() int {
	if c.MaxConcurrency <= 1 {
		return 1
	}
	if c.MaxConcurrency > 2 {
		return 2
	}
	return c.MaxConcurrency
}

func (c EngineCfg) cardCount() int {
	if n := len(c.Devices); n > 1 {
		return n
	}
	return 1
}

func (c EngineCfg) specOf() string {
	if c.Spec == "" {
		return "off"
	}
	return c.Spec
}

func lanesToSend(c EngineCfg, caps engineCaps) int {
	if !caps.MaxConc || argsHave(c.ExtraArgs, "--max-concurrency") {
		return 0
	}
	r := lanesForConfig(c)
	if r.Max <= 1 {
		return 0
	}
	n := c.MaxConcurrency
	if n <= 0 {
		n = r.Auto
	}
	if n < 0 {
		n = 0
	}
	return n
}

func flashTwoCardChats(c EngineCfg) bool {
	m := supportedCatalog.byFileName(filepath.Base(c.Model))
	return m != nil && m.twoCardChats("nvidia")
}

func flashLanesToSend(c EngineCfg, caps engineCaps, vendor string) int {
	two := c.cardCount() == 2 && vendor == "nvidia" && flashTwoCardChats(c)
	if (vendor != "nvidia" && vendor != "amd") || (c.cardCount() != 1 && !two) || !caps.MaxConc || argsHave(c.ExtraArgs, "--lanes") || argsHave(c.ExtraArgs, "--max-concurrency") {
		return 0
	}
	if c.MaxConcurrency <= 1 {
		return 0
	}
	if c.MaxConcurrency > 4 {
		return 4
	}
	return c.MaxConcurrency
}

func checkLanes(c EngineCfg, caps engineCaps, flash bool, vendor string) error {
	n := c.MaxConcurrency
	if vendor != "amd" && !flash && c.cardCount() >= 2 && c.specOf() == "dflash2" && c.lanesNow() == 1 && !caps.D2OneLane && caps.MaxConc {
		return errors.New("this engine program cannot run DFlash on two cards with ONE chat (it is from before the fix: it needs two lanes and would pay for the second): choose the newer engine program under Engine program, or set chats at once to 2")
	}
	if n == 0 || (vendor == "amd" && !flash) {
		return nil
	}
	if two := c.cardCount() == 2 && vendor == "nvidia" && flash && flashTwoCardChats(c); two || (flash && (vendor == "nvidia" || vendor == "amd") && c.cardCount() == 1) {
		where := "one card"
		if two {
			where = "two cards"
		}
		if n > 1 && !caps.MaxConc {
			return fmt.Errorf("this Flash engine program has no switch for several chats at once: choose a newer build, or set chats at once back to 1 (the settings say %d)", n)
		}
		if n < 0 || n > 2 {
			return fmt.Errorf("Flash on %s serves 1 to 2 chats at once, not %d: 2 is the count the launcher's lanes-2 row was measured at on %s, and 3 and 4 have no measurement there", where, n, where)
		}
		return nil
	}
	if vendor == "amd" {
		return nil
	}
	if n < 0 || n > 8 {
		return fmt.Errorf("chats at once must be 1 to 4 (the settings say %d)", n)
	}
	if flash || c.cardCount() < 2 {
		return nil
	}
	if !caps.MaxConc {
		return fmt.Errorf("this engine program has no switch for several chats at once: choose a newer build, or set chats at once back to automatic (the settings say %d)", n)
	}
	r := lanesForConfig(c)
	if n < r.Min || n > r.Max {
		what := "this mode"
		if c.specOf() == "dflash2" {
			what = "DFlash2"
		}
		return fmt.Errorf("%s on this card count serves %s chats at once, not %d: set chats at once to %s", what, lanesRange(r), n, lanesRange(r))
	}
	return nil
}

func lanesRange(r lanesRule) string {
	if r.Min == r.Max {
		return strconv.Itoa(r.Min)
	}
	return fmt.Sprintf("%d to %d", r.Min, r.Max)
}

func recommendedDraft(kv string, lanes, cards int) int {
	switch {
	case lanes >= 3:
		return 4
	case cards >= 2 && kv != "q4_0" && kv != "":
		return 5
	}
	return 7
}

func checkDraft(c EngineCfg, kv string) error {
	switch c.specOf() {
	case "mtp":
		most, where := 5, "one card"
		if c.cardCount() >= 2 {
			most, where = 3, "two cards"
		}
		if d := orDefault(c.MTPDraft, 3); d > most {
			return fmt.Errorf("MTP on %s drafts 1 to %d tokens at a time, not %d: set Drafted tokens to %d or less", where, most, d, most)
		}
	case "dflash2":
		d := orDefault(c.DraftTokens, 7)
		if d > 7 {
			return fmt.Errorf("DFlash drafts 1 to 7 tokens at a time, not %d: set Drafted tokens to 7 or less", d)
		}
		if c.cardCount() >= 2 && kv != "q4_0" && kv != "" && d > 5 {
			return fmt.Errorf("with the cache type %s DFlash on two cards drafts 1 to 5 tokens at a time (7 only with q4_0), not %d: set Drafted tokens to 5", kv, d)
		}
	}
	return nil
}

var batchedDFlash2KV = []string{"q4_0", "kvarn_k3v3", "kvarn_k4v2"}

func checkBatchedKV(c EngineCfg, kv string) error {
	if c.specOf() != "dflash2" || c.cardCount() < 2 || c.lanesNow() < 2 || kv == "" {
		return nil
	}
	for _, k := range batchedDFlash2KV {
		if kv == k {
			return nil
		}
	}
	return fmt.Errorf("DFlash on two cards with %d chats at once serves these cache types only: %s (the settings say %s): choose one of them, or set chats at once to 1", c.lanesNow(), strings.Join(batchedDFlash2KV, ", "), kv)
}

func (e *EngineCfg) normalizeLanes() {
	base := filepath.Base(e.Bin)
	isFlash := familyOfEngine(base) == "flash" || strings.HasPrefix(base, "flash_next_gen_")
	if isFlash && e.cardCount() == 1 {
		if e.MaxConcurrency > 4 {
			e.MaxConcurrency = 4
		}
		return
	}
	if isFlash && e.cardCount() == 2 && flashTwoCardChats(*e) {
		if e.MaxConcurrency > 2 {
			e.MaxConcurrency = 2
		}
		return
	}
	r := lanesForConfig(*e)
	switch {
	case r.Max <= 1:
		e.MaxConcurrency = 0
	case e.MaxConcurrency > r.Max:
		e.MaxConcurrency = r.Max
	}
}

func (c EngineCfg) lanesNow() int {
	r := lanesForConfig(c)
	if r.Max <= 1 {
		return 1
	}
	n := c.MaxConcurrency
	if n <= 0 {
		n = r.Auto
	}
	if n < 1 {
		n = 1
	}
	return n
}
