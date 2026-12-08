package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"sort"
	"strings"
)

type SamplingCfg struct {
	Temperature       *float64 `json:"temperature,omitempty"`
	TopP              *float64 `json:"top_p,omitempty"`
	TopK              *int     `json:"top_k,omitempty"`
	MinP              *float64 `json:"min_p,omitempty"`
	PresencePenalty   *float64 `json:"presence_penalty,omitempty"`
	FrequencyPenalty  *float64 `json:"frequency_penalty,omitempty"`
	RepetitionPenalty *float64 `json:"repetition_penalty,omitempty"`
	Seed              *int64   `json:"seed,omitempty"`
	Thinking          string   `json:"thinking,omitempty"`
	ReasoningEffort   string   `json:"reasoning_effort,omitempty"`
	ApplyToClients    bool     `json:"apply_to_clients"`
}

var engineRefuses = map[string]map[string]float64{
	"flash": {"min_p": 0, "frequency_penalty": 0, "repetition_penalty": 1},
}

func programRefuses(c Config) map[string]float64 {
	fam := engineFamily(c)
	out := map[string]float64{}
	for name, only := range engineRefuses[fam] {
		out[name] = only
	}
	if fam == "27b" && c.Engine.Bin != "" && readCaps(c.Engine.Bin).LacksRepetition {
		out["repetition_penalty"] = 1
	}
	return out
}

func programHasNone(c Config) []string {
	if engineFamily(c) == "27b" && c.Engine.Bin != "" && readCaps(c.Engine.Bin).LacksRepetition {
		return []string{"repetition_penalty"}
	}
	return []string{}
}

func samplingOwn() obj {
	think := obj{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
	plain := obj{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
	flash := obj{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
	return obj{
		"27b":   obj{"thinking": think, "non_thinking": plain},
		"flash": obj{"thinking": flash, "non_thinking": flash},
	}
}

func samplingFixed() obj {
	out := obj{}
	for _, fam := range []string{"27b", "flash"} {
		m := obj{}
		for name, only := range engineRefuses[fam] {
			m[name] = only
		}
		out[fam] = m
	}
	return out
}

func samplingFixedFor(c Config) obj {
	out := samplingFixed()
	if fam := engineFamily(c); fam != "" {
		m := obj{}
		for name, only := range programRefuses(c) {
			m[name] = only
		}
		out[fam] = m
	}
	return out
}

func samplingTakes(family, name string, v float64) bool {
	return takes(engineRefuses[family], name, v)
}

func takes(refuses map[string]float64, name string, v float64) bool {
	if neutral, refused := refuses[name]; refused {
		return v == neutral
	}
	return true
}

func (cc *chatCtx) loopPenalty(r obj, step float64) {
	if _, none := cc.refusals()["repetition_penalty"]; !none {
		r["repetition_penalty"] = step
		return
	}
	delete(r, "repetition_penalty")
	p := math.Max(0, math.Min(2, math.Round((step-1)*100)/10))
	floor, has := floatOf(r["presence_penalty"])
	if !has {
		floor = cc.ownPresence(r)
	}
	if floor >= p {
		return
	}
	r["presence_penalty"] = p
}

func (cc *chatCtx) refusals() map[string]float64 {
	if cc.refuses != nil {
		return cc.refuses
	}
	return engineRefuses[cc.family]
}

func (cc *chatCtx) ownPresence(r obj) float64 {
	mode := "thinking"
	if requestThinkingOff(r) {
		mode = "non_thinking"
	}
	own, _ := samplingOwn()[cc.family].(obj)
	v, _ := asObj(own[mode])["presence_penalty"].(float64)
	return v
}

func floatOf(v any) (float64, bool) {
	switch n := v.(type) {
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	case float64:
		return n, true
	case int:
		return float64(n), true
	}
	return 0, false
}

var effortWords = map[string]bool{"": true, "none": true, "minimal": true, "low": true, "medium": true, "high": true, "xhigh": true, "max": true}

func effortsFor(family string) []string {
	switch family {
	case "27b":
		return []string{"none", "low", "medium", "xhigh"}
	case "flash":
		return []string{"none", "low", "medium", "high", "xhigh"}
	}
	return nil
}

func effortTakes(family, e string) bool {
	list := effortsFor(family)
	if list == nil {
		return true
	}
	for _, x := range list {
		if x == e {
			return true
		}
	}
	return false
}

func (s SamplingCfg) validate() error {
	rng := func(name string, v *float64, lo, hi float64) error {
		if v == nil {
			return nil
		}
		if math.IsNaN(*v) || math.IsInf(*v, 0) || *v < lo || *v > hi {
			return fmt.Errorf("%s must be between %g and %g", name, lo, hi)
		}
		return nil
	}
	for _, e := range []error{
		rng("temperature", s.Temperature, 0, 2),
		rng("top_p", s.TopP, 0, 1),
		rng("min_p", s.MinP, 0, 1),
		rng("presence_penalty", s.PresencePenalty, -2, 2),
		rng("frequency_penalty", s.FrequencyPenalty, -2, 2),
	} {
		if e != nil {
			return e
		}
	}
	if s.RepetitionPenalty != nil && (math.IsNaN(*s.RepetitionPenalty) || *s.RepetitionPenalty <= 0 || *s.RepetitionPenalty > 2) {
		return errors.New("repetition_penalty must be above 0 and at most 2 (1.0 = off)")
	}
	if s.TopP != nil && *s.TopP == 0 {
		return errors.New("top_p must be above 0 (1 = off)")
	}
	if s.TopK != nil && (*s.TopK < 0 || *s.TopK > 100000) {
		return errors.New("top_k must be between 0 (off) and 100000")
	}
	if s.Seed != nil && *s.Seed < 0 {
		return errors.New("seed must be 0 or more")
	}
	if s.Thinking != "" && s.Thinking != "on" && s.Thinking != "off" {
		return errors.New("thinking must be empty (the model's own), on or off")
	}
	if !effortWords[s.ReasoningEffort] {
		return errors.New("reasoning effort must be empty, none, minimal, low, medium, high, xhigh or max")
	}
	if s.Thinking == "on" && s.ReasoningEffort == "none" {
		return errors.New("the reasoning level none means thinking off: choose thinking off, or another level")
	}
	if s.Thinking == "off" && s.ReasoningEffort != "" && s.ReasoningEffort != "none" {
		return errors.New("thinking is off, so there is no reasoning level to set: leave it on the engine's own")
	}
	return nil
}

func (s SamplingCfg) fields(family string) (body obj, left []string) {
	return s.fieldsFor(family, engineRefuses[family])
}

func (s SamplingCfg) fieldsFor(family string, refuses map[string]float64) (body obj, left []string) {
	body = obj{}
	num := func(name string, v *float64) {
		if v == nil {
			return
		}
		if takes(refuses, name, *v) {
			if _, refused := refuses[name]; refused {
				return
			}
			body[name] = *v
		} else {
			left = append(left, name)
		}
	}
	num("temperature", s.Temperature)
	num("top_p", s.TopP)
	num("min_p", s.MinP)
	num("presence_penalty", s.PresencePenalty)
	num("frequency_penalty", s.FrequencyPenalty)
	num("repetition_penalty", s.RepetitionPenalty)
	if s.TopK != nil {
		body["top_k"] = *s.TopK
	}
	if s.Seed != nil {
		body["seed"] = *s.Seed
	}
	switch s.Thinking {
	case "on":
		body["enable_thinking"] = true
	case "off":
		body["enable_thinking"] = false
	}
	if e := s.ReasoningEffort; e != "" {
		switch {
		case !effortTakes(family, e):
			left = append(left, "reasoning_effort")
		case family == "27b" && ((s.Thinking == "off" && e != "none") || (s.Thinking == "on" && e == "none")):
			left = append(left, "reasoning_effort")
		default:
			body["reasoning_effort"] = e
		}
	}
	sort.Strings(left)
	return body, left
}

func (s SamplingCfg) fillRequest(req obj, family string) []string {
	return s.fillRequestFor(req, family, engineRefuses[family])
}

func (s SamplingCfg) fillRequestFor(req obj, family string, refuses map[string]float64) []string {
	body, _ := s.fieldsFor(family, refuses)
	var added []string
	off, own := requestThinkingOff(req), requestHasEffort(req)
	names := make([]string, 0, len(body))
	for name := range body {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		v := body[name]
		if cur, ok := req[name]; ok && cur != nil {
			continue
		}
		if name == "enable_thinking" || name == "reasoning_effort" {
			if kw := asObj(req["chat_template_kwargs"]); kw != nil && kw[name] != nil {
				continue
			}
		}
		if family == "27b" {
			if name == "reasoning_effort" && off {
				continue
			}
			if name == "enable_thinking" && own {
				continue
			}
		}
		req[name] = v
		added = append(added, name)
	}
	sort.Strings(added)
	return added
}

func requestThinkingOff(req obj) bool {
	if v, ok := req["enable_thinking"].(bool); ok && !v {
		return true
	}
	if v, ok := asObj(req["chat_template_kwargs"])["enable_thinking"].(bool); ok && !v {
		return true
	}
	return false
}

func requestHasEffort(req obj) bool {
	if str(req["reasoning_effort"]) != "" {
		return true
	}
	return str(asObj(req["chat_template_kwargs"])["reasoning_effort"]) != ""
}

func (s SamplingCfg) summary() string {
	var p []string
	add := func(name string, v *float64) {
		if v != nil {
			p = append(p, fmt.Sprintf("%s %g", name, *v))
		}
	}
	add("temp", s.Temperature)
	add("top_p", s.TopP)
	if s.TopK != nil {
		p = append(p, fmt.Sprintf("top_k %d", *s.TopK))
	}
	add("min_p", s.MinP)
	add("presence", s.PresencePenalty)
	add("frequency", s.FrequencyPenalty)
	add("repetition", s.RepetitionPenalty)
	if s.Seed != nil {
		p = append(p, fmt.Sprintf("seed %d", *s.Seed))
	}
	if s.Thinking != "" {
		p = append(p, "thinking "+s.Thinking)
	}
	if s.ReasoningEffort != "" {
		p = append(p, "effort "+s.ReasoningEffort)
	}
	if len(p) == 0 {
		return "engine defaults"
	}
	return strings.Join(p, ", ")
}

func engineFamily(c Config) string {
	if f := modelFamily(c.Engine.Model); f != "" {
		return f
	}
	return familyOfEngine(filepath.Base(c.Engine.Bin))
}
