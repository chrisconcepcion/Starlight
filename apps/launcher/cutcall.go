package main

func (cc *chatCtx) cutCallInLoop(req obj, st *streamState, is *issue) bool {
	if is == nil || is.kind != "loop" || is.chan_ != "content" || !cc.cfg.ToolCalls || len(asList(req["tools"])) == 0 || len(st.toolCalls) > 0 {
		return false
	}
	c := st.chans["content"]
	if c == nil {
		return false
	}
	found, _ := toolMarkupIn(string(c.det.text))
	return found
}
