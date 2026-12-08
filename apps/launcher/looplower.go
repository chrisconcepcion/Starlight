package main

import (
	"os"
	"strconv"
	"strings"
	"sync/atomic"
)

const lowerTailChars = 8000

func lowerTailLimit() int {
	if v, err := strconv.Atoi(strings.TrimSpace(os.Getenv("STARLIGHT_LOWER_TAIL_CHARS"))); err == nil && v > 0 {
		return v
	}
	return lowerTailChars
}

const (
	lowerNoteHead    = "[NEW INSTRUCTION FOR YOUR NEXT REPLY. Your earlier reasoning about this request "
	lowerWhyLoop     = "got stuck repeating itself, so it was stopped."
	lowerWhyCap      = "ran very long without an answer, so it was stopped."
	lowerWordsMedium = " Reasoning effort is now set to medium: think through the key points only and keep your thinking short."
	lowerWordsLow    = " Reasoning effort is now set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
	lowerDo          = "\nDo exactly this:\n1. Do NOT start your reasoning over and do NOT repeat the reasoning written below: it is already done.\n2. Write at most 10 numbered steps, a few words each. Nothing longer.\n3. "
	lowerActTools    = "Then act at once, in this same reply: call the tool you need, or give a short final answer. Do not think again after the steps."
	lowerActPlain    = "Then give a short final answer at once, in this same reply. Do not think again after the steps."
	lowerNoteMid     = "\nYour reasoning so far, which may be incomplete:\n"
	lowerNoteEnd     = "\n]"
)

const (
	loopStyleDo    = "\nYou were looping, so stop repeating yourself and do not start over. Use what you already worked out (written below), pick the next concrete step, and do it now. "
	loopStyleTools = "In this same reply: call the tool you need, or give a short final answer."
	loopStylePlain = "In this same reply: give the final answer."
)

var lowerStyleSetting atomic.Value

var lowerStyleNames = map[string]bool{"loop": true, "steps": true, "notepad": true, "ownvoice": true, "continue": true, "message": true}

func cleanLowerStyle(s string) string {
	if s = strings.TrimSpace(strings.ToLower(s)); lowerStyleNames[s] {
		return s
	}
	return ""
}

func setLowerStyle(s string) { lowerStyleSetting.Store(cleanLowerStyle(s)) }

func lowerStyle() string {
	if e := os.Getenv("STARLIGHT_LOWER_STYLE"); e != "" {
		return e
	}
	s, _ := lowerStyleSetting.Load().(string)
	return s
}
func lowerStyleLoop() bool { return lowerStyle() == "loop" }

const (
	stepsStyleDo   = "\nWe are looping, break down the tasks into small steps and resolve them 1 by 1 in a way you can manage without looping again. "
	notepadStyleDo = "\nWe are looping. Use a notepad to keep track of your thoughts so we can restructure the task in a way that won't cause the loop to reoccur. "
	ownerActTools  = "When the steps are done, act in this same reply: call the tool you need, or give exactly what the request asked for."
	ownerActPlain  = "When the steps are done, give exactly what the request asked for, in the form it asked for (the answer itself, not a description of it), in this same reply."
)

func lowerStyleOwner() bool {
	s := lowerStyle()
	return s == "steps" || s == "notepad" || s == "message"
}

const messageStyleText = "we need thinking long enough, take what we have now and make sure we have our checklist in order before continuing"

func lowerStyleMessage() bool { return lowerStyle() == "message" }

func messageText() string {
	if e := strings.TrimSpace(os.Getenv("STARLIGHT_LOWER_TEXT")); e != "" {
		return e
	}
	return messageStyleText
}

const (
	ownVoiceClosePlain = "Wait, I'm starting to repeat myself. I need to stop reasoning and give the answer now, exactly as the request asked for it, using what I already worked out above."
	ownVoiceCloseTools = "Wait, I'm starting to repeat myself. I need to stop reasoning and act now: call the tool I need, or give the answer exactly as the request asked for it, using what I already worked out above."
	ownVoiceChars      = 24000
)

func lowerStyleOwnVoice() bool { return lowerStyle() == "ownvoice" }

func lowerStyleContinue() bool { return lowerStyle() == "continue" }

func lowerOwnTurn() bool { return lowerStyleOwnVoice() || lowerStyleContinue() }

const continueField = "continue_final_message"

func ownVoiceText(r obj, thoughts []rune) string {
	closing := ownVoiceClosePlain
	if len(asList(r["tools"])) > 0 {
		closing = ownVoiceCloseTools
	}
	t := strings.TrimSpace(string(thoughts))
	if rs := []rune(t); len(rs) > ownVoiceChars {
		t = "..." + strings.TrimSpace(string(rs[len(rs)-ownVoiceChars:]))
	}
	if t == "" {
		return closing
	}
	return t + "\n\n" + closing
}

func isOwnVoiceTurn(m obj) bool {
	if str(m["role"]) != "assistant" {
		return false
	}
	if c, ok := m["content"].(string); !ok || c != "" {
		return false
	}
	rc, ok := m["reasoning_content"].(string)
	return ok && (strings.HasSuffix(rc, ownVoiceClosePlain) || strings.HasSuffix(rc, ownVoiceCloseTools))
}

func ownTurnOf(r obj) string {
	msgs := asList(r["messages"])
	if n := len(msgs); n > 0 {
		if m := asObj(msgs[n-1]); isOwnVoiceTurn(m) {
			return str(m["reasoning_content"])
		}
	}
	return ""
}

func lowerHandsThoughtsBack() bool {
	return !lowerStyleOwner() || lowerStyleMessage() || os.Getenv("STARLIGHT_LOWER_THOUGHTS") == "1"
}

func lowerEffort(family string, req obj) (string, bool) {
	if effortsFor(family) == nil || requestThinkingOff(req) {
		return "", false
	}
	switch strings.ToLower(strings.TrimSpace(effortOf(req))) {
	case "", "xhigh", "high", "max":
		return "medium", true
	case "medium":
		return "low", true
	}
	return "", false
}

func lowerTail(thoughts []rune) string {
	s := strings.TrimSpace(string(thoughts))
	if s == "" {
		return ""
	}
	rs := []rune(s)
	if n := lowerTailLimit(); len(rs) > n {
		return "..." + strings.TrimSpace(string(rs[len(rs)-n:]))
	}
	return s
}

func lowerLevelFor(family string, req obj) (string, bool) {
	if lowerStyleLoop() || lowerStyleOwner() || lowerOwnTurn() {
		if requestThinkingOff(req) {
			return "", false
		}
		return lowerStyle(), true
	}
	return lowerEffort(family, req)
}

func lowerHow(e string) string {
	switch e {
	case "loop":
		return "with a note that it was looping"
	case "steps":
		return "with a note that asks for small steps"
	case "notepad":
		return "with a note that asks for a notepad"
	case "message":
		return "with your follow-up message"
	case "ownvoice":
		return "with its own reasoning handed back as its own turn"
	case "continue":
		return "with its thinking continued from its last clean words"
	}
	return "with thinking one level lower (" + e + ")"
}

func lowerNoteText(r obj, e, why string, thoughts []rune) string {
	if lowerOwnTurn() {
		return ownVoiceText(r, thoughts)
	}
	var b strings.Builder
	b.WriteString(lowerNoteHead)
	b.WriteString(why)
	if lowerStyleOwner() {
		switch lowerStyle() {
		case "notepad":
			b.WriteString(notepadStyleDo)
		case "message":
			b.WriteString("\n" + messageText())
		default:
			b.WriteString(stepsStyleDo)
		}
		if lowerStyleMessage() {
		} else if len(asList(r["tools"])) > 0 {
			b.WriteString(ownerActTools)
		} else {
			b.WriteString(ownerActPlain)
		}
	} else if lowerStyleLoop() {
		b.WriteString(loopStyleDo)
		if len(asList(r["tools"])) > 0 {
			b.WriteString(loopStyleTools)
		} else {
			b.WriteString(loopStylePlain)
		}
	} else {
		if e == "low" {
			b.WriteString(lowerWordsLow)
		} else {
			b.WriteString(lowerWordsMedium)
		}
		b.WriteString(lowerDo)
		if len(asList(r["tools"])) > 0 {
			b.WriteString(lowerActTools)
		} else {
			b.WriteString(lowerActPlain)
		}
	}
	if t := lowerTail(thoughts); t != "" && lowerHandsThoughtsBack() {
		b.WriteString(lowerNoteMid)
		b.WriteString(t)
	}
	b.WriteString(lowerNoteEnd)
	return b.String()
}

func appendLowerNote(r obj, note string) {
	if lowerOwnTurn() {
		appendMessage(r, obj{"role": "assistant", "content": "", "reasoning_content": note})
		if lowerStyleContinue() {
			r[continueField] = true
		}
		return
	}
	appendMessage(r, obj{"role": "user", "content": note})
}

func isLowerNote(m obj) bool {
	if isOwnVoiceTurn(m) {
		return true
	}
	c, ok := m["content"].(string)
	return ok && str(m["role"]) == "user" && strings.HasPrefix(c, lowerNoteHead)
}

func endsWithLowerNote(r obj) bool {
	msgs := asList(r["messages"])
	n := len(msgs)
	return n > 0 && isLowerNote(asObj(msgs[n-1]))
}

const lowerTryCapDivisor = 4

func lowerTryCap(capChars int) int {
	if capChars > 0 && !lowerStyleMessage() {
		return capChars / lowerTryCapDivisor
	}
	return capChars
}

func dropLowerNote(r obj) bool {
	msgs := asList(r["messages"])
	if n := len(msgs); n > 0 && isLowerNote(asObj(msgs[n-1])) {
		r["messages"] = msgs[:n-1]
		delete(r, continueField)
		return true
	}
	return false
}

func cleanThoughts(comp obj, is *issue) []rune {
	rs := []rune(compReasoning(comp))
	if is != nil && is.chan_ == "reasoning" && !is.runaway && is.clean >= 0 && is.clean <= len(rs) {
		rs = rs[:is.clean]
	}
	return rs
}

func (cc *chatCtx) askedAs(how, what string) {
	if !cc.cfg.LoopLower {
		return
	}
	if n := len(cc.fails); n > 0 {
		cc.fails[n-1].Asked = how
	}
	if cc.p != nil {
		cc.p.stats.count("loop_lower_" + strings.Fields(how)[0])
		cc.p.stats.event(cc.id, "loop_lower", what+" was asked again "+how)
	}
}

func (cc *chatCtx) lowerLoopTry(req obj, is *issue, step float64, thoughts []rune) obj {
	if !cc.cfg.LoopLower || is.chan_ != "reasoning" {
		return nil
	}
	e, ok := lowerLevelFor(cc.family, req)
	if !ok {
		return nil
	}
	r := deepCopy(req)
	cc.loopPenalty(r, step)
	if sd, ok := intOf(r["seed"]); ok {
		r["seed"] = sd + 1
	}
	cc.putLowerNote(r, lowerNoteText(r, e, lowerWhyLoop, thoughts))
	cc.loopLower = true
	cc.askedAs(lowerHow(e), "a loop in the thinking")
	return r
}

func (cc *chatCtx) putLowerNote(r obj, note string) {
	appendLowerNote(r, note)
	if lowerOwnTurn() {
		cc.ownNote = note
	}
}

func (cc *chatCtx) keepFor(res *result) string {
	if res != nil && res.own != "" {
		return res.own
	}
	if lowerOwnTurn() {
		return cc.ownNote
	}
	return ""
}

func (cc *chatCtx) lowerCapTry(r, comp obj, is *issue, n int) bool {
	if !cc.cfg.LoopLower || !is.runaway || cc.loopLower {
		return false
	}
	e, ok := lowerLevelFor(cc.family, r)
	if !ok {
		return false
	}
	reroll(r, n)
	cc.putLowerNote(r, lowerNoteText(r, e, lowerWhyCap, cleanThoughts(comp, is)))
	cc.loopLower = true
	cc.askedAs(lowerHow(e), "a stop at the cap")
	return true
}

func (cc *chatCtx) loopLadder(r, orig, comp obj, is *issue, n, asked int) {
	if !cc.cfg.LoopLower || is.chan_ != "reasoning" {
		return
	}
	if requestThinkingOff(r) {
		if cc.loopLower {
			cc.askedAs("without thinking", "a loop in the thinking")
		}
		return
	}
	if cc.loopLower {
		if cc.kept == nil {
			cc.kept = map[string]bool{}
		}
		cc.kept[is.kind] = true
		cc.turnThinkingOff(r, orig, comp, is, n)
		cc.askedAs("without thinking", "a loop in the thinking")
		return
	}
	if asked >= 2 {
		if e, ok := lowerLevelFor(cc.family, r); ok {
			if endsWithLoopNote(r) {
				r["messages"] = asList(r["messages"])[:len(asList(r["messages"]))-1]
			}
			cc.putLowerNote(r, lowerNoteText(r, e, lowerWhyLoop, cleanThoughts(comp, is)))
			cc.loopLower = true
			cc.askedAs(lowerHow(e), "a loop in the thinking")
		}
	}
}
