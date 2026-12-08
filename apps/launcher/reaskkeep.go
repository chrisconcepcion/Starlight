package main

import "encoding/json"

const keepStartTokens = 8192

func effortOf(req obj) string {
	if e := str(req["reasoning_effort"]); e != "" {
		return e
	}
	return str(asObj(req["chat_template_kwargs"])["reasoning_effort"])
}

func startSurvivesThinkingOff(family string, req obj) bool {
	if family != "flash" {
		return true
	}
	if requestThinkingOff(req) {
		return true
	}
	e := effortOf(req)
	return e == "none" || e == "medium"
}

func promptTokens(req, comp obj) int {
	if n, ok := intOf(asObj(comp["usage"])["prompt_tokens"]); ok && n > 0 {
		return n
	}
	b, _ := json.Marshal(req)
	return len(b) / 4
}

func greedy(req obj) bool {
	if t, ok := floatOf(req["temperature"]); ok && t == 0 {
		return true
	}
	if k, ok := floatOf(req["top_k"]); ok && k == 1 {
		return true
	}
	return false
}

func (cc *chatCtx) keepsStart(req, comp obj, is *issue, n int) bool {
	if n != 1 || cc.family != "flash" || cc.cls == "summarize" || cc.kept[is.kind] {
		return false
	}
	if startSurvivesThinkingOff(cc.family, req) || compFinish(comp) == "length" || is.runaway || greedy(req) {
		return false
	}
	if promptTokens(req, comp) < keepStartTokens {
		return false
	}
	if cc.kept == nil {
		cc.kept = map[string]bool{}
	}
	cc.kept[is.kind] = true
	return true
}

func (cc *chatCtx) turnThinkingOff(r, orig, comp obj, is *issue, n int) {
	if cc.keepsStart(orig, comp, is, n) {
		freshSeed(r, orig, n)
		return
	}
	r["enable_thinking"] = false
	dropEffort(r)
	cc.stepDownArm(promptTokens(orig, comp))
}

func dropEffort(r obj) {
	delete(r, "reasoning_effort")
	if kw := asObj(r["chat_template_kwargs"]); kw != nil {
		delete(kw, "reasoning_effort")
		delete(kw, "enable_thinking")
	}
}

func freshSeed(r, orig obj, n int) {
	a, aok := intOf(r["seed"])
	b, bok := intOf(orig["seed"])
	if aok && bok && a == b {
		reroll(r, n)
	}
}
