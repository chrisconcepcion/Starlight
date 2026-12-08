package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
)

func (st *streamState) hasUsableAnswer(loop *issue) bool {
	if len(st.toolCalls) > 0 {
		return true
	}
	c := st.chans["content"]
	if c == nil {
		return false
	}
	text := c.det.text
	if loop != nil && loop.chan_ == "content" && loop.clean >= 0 && loop.clean < len(text) {
		text = text[:loop.clean]
	}
	return !blank(string(text))
}

func reaskErrorMessage(res *result, err error) (msg, code string) {
	why := reaskFailureWhy(res, err)
	var closed *engineClosedError
	switch {
	case errors.As(err, &closed):
		return "502 bad gateway: " + why, "engine_closed"
	case err != nil:
		return "502 bad gateway: " + why, "engine_unreachable"
	case res != nil && (res.status >= 500 || res.status == http.StatusTooManyRequests):
		return fmt.Sprintf("server error: %s", why), "engine_error"
	case res != nil && res.status != http.StatusOK:
		return why, "engine_error"
	default:
		return "502 bad gateway: " + why, "engine_unreachable"
	}
}

func (cc *chatCtx) endInError(out *sseWriter, res *result, err error) {
	msg, code := reaskErrorMessage(res, err)
	cc.endedErr = reaskFailureWhy(res, err)
	cc.p.stats.event(cc.id, "reask_ended_in_error", "the re-ask gave no answer and the client holds no answer or tool call, so the reply was ended with an error (not a clean stop) to be asked again: "+shorten(msg, 220))
	b, _ := json.Marshal(obj{"error": obj{"message": msg, "type": "proxy_error", "code": code}})
	_ = out.data(string(b))
}
