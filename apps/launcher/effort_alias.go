package main

import (
	"fmt"
	"strings"
)

var effortAlias27B = map[string]string{"high": "xhigh", "max": "xhigh", "minimal": "low"}

func aliasEffort(req obj, family string) []string {
	if family != "27b" {
		return nil
	}
	var did []string
	fix := func(m obj) {
		if m == nil {
			return
		}
		s, ok := m["reasoning_effort"].(string)
		if !ok {
			return
		}
		w := strings.ToLower(strings.TrimSpace(s))
		if to, hit := effortAlias27B[w]; hit {
			m["reasoning_effort"] = to
			did = append(did, w+">"+to)
		}
	}
	fix(req)
	fix(asObj(req["chat_template_kwargs"]))
	return did
}

func (p *Proxy) noteEffortAlias(did []string) {
	p.stats.count("effort_alias")
	for _, d := range did {
		if _, seen := p.aliasTold.LoadOrStore(d, true); !seen {
			from, to, _ := strings.Cut(d, ">")
			p.stats.event("", "effort_note", fmt.Sprintf("a client sent reasoning_effort %q; the 27B file's template has low, medium and xhigh, so every such request goes on to the engine as %q (it would refuse %q)", from, to, from))
		}
	}
}

func liftThinkingKwargs(req obj, family string) []string {
	if family != "27b" {
		return nil
	}
	kw := asObj(req["chat_template_kwargs"])
	if kw == nil {
		return nil
	}
	var moved []string
	for _, name := range []string{"enable_thinking", "reasoning_effort"} {
		v, has := kw[name]
		if !has {
			continue
		}
		okType := false
		switch v.(type) {
		case bool:
			okType = name == "enable_thinking"
		case string:
			okType = name == "reasoning_effort"
		}
		if !okType {
			continue
		}
		if top, set := req[name]; !set || top == nil {
			req[name] = v
			moved = append(moved, name)
		}
		delete(kw, name)
	}
	return moved
}

func (p *Proxy) noteKwargsLift(moved []string) {
	p.stats.count("kwargs_lift")
	for _, name := range moved {
		if _, seen := p.aliasTold.LoadOrStore("kwargs:"+name, true); !seen {
			p.stats.event("", "kwargs_note", fmt.Sprintf("a client put %s inside chat_template_kwargs; the 27B engine reads it only at the top of the request (it ignores it, or refuses it, inside), so every such request goes on to the engine with it at the top", name))
		}
	}
}
