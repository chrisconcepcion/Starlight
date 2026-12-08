package main

import "fmt"

const noRoomMargin = 64

const clientRoomMax = 8192

const clientRoomMargin = 6144

func (cc *chatCtx) windowFullClient(req, comp obj) bool {
	if cc.p == nil || cc.p.cfg == nil || cc.cls == "summarize" || compFinish(comp) != "length" {
		return false
	}
	w := cc.p.windowLimit()
	_, room, ok := maxTokensOf(req)
	if w <= 0 || !ok || room <= 0 || room > clientRoomMax {
		return false
	}
	if cc.tinyAsk(req, comp) {
		return false
	}
	u := asObj(comp["usage"])
	if ct, _ := intOf(u["completion_tokens"]); ct > 0 && ct < room-noRoomMargin {
		return false
	}
	pt := promptTokens(req, comp)
	if pt <= 0 || pt+room < w-clientRoomMargin {
		return false
	}
	over := w / 10
	if n, _ := intOf(u["prompt_tokens"]); n > 0 {
		over = noRoomMargin
	}
	if pt > w+over {
		return false
	}
	cc.p.stats.event(cc.id, "window_full_kept", fmt.Sprintf("the reply stopped at the length limit with %d tokens of room on a chat of about %d tokens in a window of %d: the client's own clamp left no more, so the reply is passed on, not asked again, and the client can make room", room, pt, w))
	return true
}

func (cc *chatCtx) windowFull(comp obj) bool {
	if cc.p == nil || compFinish(comp) != "length" {
		return false
	}
	w := int(cc.p.window.Load())
	if w <= 0 {
		return false
	}
	u := asObj(comp["usage"])
	pt, _ := intOf(u["prompt_tokens"])
	ct, _ := intOf(u["completion_tokens"])
	if pt <= 0 || ct <= 0 || pt+ct < w-noRoomMargin {
		return false
	}
	cc.p.stats.event(cc.id, "window_full_kept", fmt.Sprintf("the reply stopped because the window is full (%d prompt + %d reply of %d): it is passed on, not asked again, so the client can make room", pt, ct, w))
	return true
}
