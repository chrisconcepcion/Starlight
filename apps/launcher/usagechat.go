package main

import "encoding/json"

func (cc *chatCtx) sawPrompt(comp obj) {
	n, ok := intOf(asObj(comp["usage"])["prompt_tokens"])
	if !ok || n <= 0 {
		return
	}
	if cc.enginePrompt == 0 || n < cc.enginePrompt {
		cc.enginePrompt = n
	}
}

func (cc *chatCtx) chatSizeUsage(comp obj, body []byte) []byte {
	if cc.cls == "summarize" || cc.enginePrompt <= 0 {
		return body
	}
	u := asObj(comp["usage"])
	if u == nil {
		return body
	}
	n, ok := intOf(u["prompt_tokens"])
	if !ok || n <= cc.enginePrompt {
		return body
	}
	written, _ := intOf(u["completion_tokens"])
	u["prompt_tokens"] = cc.enginePrompt
	u["total_tokens"] = cc.enginePrompt + written
	cc.p.stats.count("usage_chat_size")
	b, err := json.Marshal(comp)
	if err != nil {
		return body
	}
	return b
}
