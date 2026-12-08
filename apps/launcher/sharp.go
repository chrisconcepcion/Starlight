package main

import "strings"

const (
	sharpLeadThinking = "Answer directly, after thinking. Lead with the answer, then only what it needs to be correct and usable."
	sharpLeadFast     = "Answer directly and concisely. Give the answer with only what it needs to be correct and usable."
	sharpCore         = "Never: open with preamble or pleasantries; restate the question; add filler transitions; hedge with niceties; or repeat a point you've already made.\n" +
		"Always: keep essential steps, caveats, uncertainties, and specifics \u2014 never drop correctness or a needed warning for brevity. Keep the final answer lean. Use the least structure that conveys it (plain prose when short; lists or code only when they earn their place). If genuinely uncertain, say so and explain why \u2014 never omit uncertainty for the sake of brevity.\n" +
		"If a user request is genuinely ambiguous, ask a sharp question, don't guess."
	sharpMarker = "Never: open with preamble or pleasantries"
)

func sharpText(thinking bool) string {
	if thinking {
		return sharpLeadThinking + "\n" + sharpCore
	}
	return sharpLeadFast + "\n" + sharpCore
}

func thinkingWanted(req obj) bool {
	if v, ok := req["enable_thinking"].(bool); ok && !v {
		return false
	}
	if e, ok := req["reasoning_effort"].(string); ok {
		switch strings.ToLower(strings.TrimSpace(e)) {
		case "none", "off":
			return false
		}
	}
	return true
}

func applySharp(req obj, family string) (applied, changed bool) {
	if family != "27b" {
		return false, false
	}
	if kw := asObj(req["chat_template_kwargs"]); kw != nil {
		if v, has := kw["terse"]; has {
			delete(kw, "terse")
			changed = true
			if b, ok := v.(bool); ok && !b {
				return false, true
			}
		}
	}
	text := sharpText(thinkingWanted(req))
	msgs := asList(req["messages"])
	end := -1
	for i, m := range msgs {
		role := str(asObj(m)["role"])
		if role != "system" && role != "developer" {
			break
		}
		if hasSharp(asObj(m)) {
			return false, changed
		}
		end = i
	}
	if end >= 0 {
		if appendToSystem(asObj(msgs[end]), text) {
			return true, true
		}
		return false, changed
	}
	req["messages"] = append([]any{obj{"role": "system", "content": text}}, msgs...)
	return true, true
}

func hasSharp(m obj) bool {
	switch c := m["content"].(type) {
	case string:
		return strings.Contains(c, sharpMarker)
	case []any:
		for _, part := range c {
			if po := asObj(part); po != nil {
				if s, ok := po["text"].(string); ok && strings.Contains(s, sharpMarker) {
					return true
				}
			}
		}
	}
	return false
}

func appendToSystem(m obj, text string) bool {
	switch c := m["content"].(type) {
	case nil:
		m["content"] = text
		return true
	case string:
		base := strings.TrimRight(c, " \t\r\n")
		if strings.Contains(base, sharpMarker) {
			return false
		}
		if strings.TrimSpace(base) == "" {
			m["content"] = text
		} else {
			m["content"] = base + "\n\n" + text
		}
		return true
	case []any:
		last := -1
		for i, part := range c {
			po := asObj(part)
			if po == nil {
				continue
			}
			if s, ok := po["text"].(string); ok {
				if strings.Contains(s, sharpMarker) {
					return false
				}
				last = i
			}
		}
		if last < 0 {
			m["content"] = append(c, obj{"type": "text", "text": text})
			return true
		}
		lo := asObj(c[last])
		base := strings.TrimRight(str(lo["text"]), " \t\r\n")
		lo["text"] = base
		if strings.TrimSpace(base) == "" {
			m["content"] = append(c, obj{"type": "text", "text": text})
		} else {
			m["content"] = append(c, obj{"type": "text", "text": "\n\n" + text})
		}
		return true
	}
	return false
}

func (p *Proxy) noteSharp(setting, applied bool) {
	if applied {
		p.stats.count("sharp_terse")
	}
	want := int32(1)
	if setting {
		want = 2
	}
	was := p.sharpState.Swap(want)
	switch {
	case setting && was != 2:
		p.stats.event("", "sharp_note", "the Sharp chat template is on: every chat request for the 27B now carries Sharp's paragraph at the end of its system prompt (apart from summaries); the first request after this one reads its chat again from the start, because the start of the prompt changed")
	case !setting && was == 2:
		p.stats.event("", "sharp_note", "the Sharp chat template is off: requests go to the engine as the client wrote them")
	}
}
