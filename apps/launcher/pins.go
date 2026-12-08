package main

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

const (
	pinBegin = "<!-- pinned:begin -->"
	pinEnd   = "<!-- pinned:end -->"

	pinTitleUsers = "### User messages (verbatim, oldest first; a later message overrides an earlier one)"
	pinTitleCmds  = "### Commands run (most recent last)"
	pinTitleFails = "### Failure and error lines seen in command output"
	pinTitleShort = "### Short command outputs (verbatim)"

	capUsers, capCmds, capFails, capShort = 9000, 4000, 6000, 5000
)

var (
	noiseCmdRe   = regexp.MustCompile(`^\s*(grep|rg|cat|head|tail|sed|awk|find|ls|wc|tree|git (log|diff|show|status|blame))\b`)
	errLineRe    = regexp.MustCompile(`(Error|Exception|Traceback|FAILED|FATAL|fatal|deadlock|panic|timed out|Timeout|refused|denied|cannot |not found|No such file|segfault|exit code [1-9])`)
	codeLineRe   = regexp.MustCompile(`^(>|def |class |import |from |\s*at )`)
	markerRe     = regexp.MustCompile(`(?m)^\[(User|Assistant thinking|Assistant|Assistant tool calls|Tool result)\]: `)
	bashCallRe   = regexp.MustCompile(`(?:bash|powershell)\(command=("(?:[^"\\]|\\.)*")`)
	pinBlockRe   = regexp.MustCompile(`(?s)` + regexp.QuoteMeta(pinBegin) + `.*?` + regexp.QuoteMeta(pinEnd))
	fileListRe   = regexp.MustCompile(`(?s)<(read|modified)-files>.*?</(read|modified)-files>`)
	newlineRunRe = regexp.MustCompile(`\n+`)
)

type pinSet struct {
	users, cmds, fails, shorts []string
}

func (p pinSet) empty() bool {
	return len(p.users)+len(p.cmds)+len(p.fails)+len(p.shorts) == 0
}

func clip(s string, head, tail int) string {
	r := []rune(s)
	if len(r) <= head+tail+40 {
		return s
	}
	return string(r[:head]) + fmt.Sprintf("\n[... %d chars omitted ...]\n", len(r)-head-tail) + string(r[len(r)-tail:])
}

func oneLine(s string) string {
	return strings.Join(strings.Fields(strings.ReplaceAll(s, "\n", " ")), " ")
}

type convBlock struct{ kind, text string }

func conversationBlocks(conv string) []convBlock {
	idx := markerRe.FindAllStringSubmatchIndex(conv, -1)
	out := make([]convBlock, 0, len(idx))
	for i, m := range idx {
		end := len(conv)
		if i+1 < len(idx) {
			end = idx[i+1][0]
		}
		out = append(out, convBlock{kind: conv[m[2]:m[3]], text: strings.TrimSpace(conv[m[1]:end])})
	}
	return out
}

func tail(items []string, cap int) []string {
	n, i := 0, len(items)
	for i > 0 && n+len(items[i-1])+1 <= cap {
		i--
		n += len(items[i]) + 1
	}
	return items[i:]
}

func extractPins(conv string) pinSet {
	var ps pinSet
	var users []string
	seen := map[string]int{}
	var cmds []string
	type call struct{ cmd string }
	var queue []call
	failSeen := map[string]bool{}
	for _, b := range conversationBlocks(conv) {
		switch b.kind {
		case "User":
			if b.text != "" {
				users = append(users, oneLine(clip(b.text, 450, 200)))
			}
		case "Assistant tool calls":
			queue = queue[:0]
			for _, c := range scanCalls(b.text) {
				queue = append(queue, call{cmd: c})
				if c != "" && !noiseCmdRe.MatchString(c) {
					if _, dup := seen[c]; dup {
						for i, x := range cmds {
							if x == c {
								cmds = append(cmds[:i], cmds[i+1:]...)
								break
							}
						}
					}
					seen[c] = 1
					cmds = append(cmds, c)
				}
			}
		case "Tool result":
			var cmd string
			if len(queue) > 0 {
				cmd = queue[0].cmd
				queue = queue[1:]
			}
			if cmd == "" || noiseCmdRe.MatchString(cmd) {
				continue
			}
			t := strings.TrimSpace(b.text)
			var lines []string
			for _, l := range strings.Split(t, "\n") {
				if l = strings.TrimSpace(l); l != "" && errLineRe.MatchString(l) && !codeLineRe.MatchString(l) {
					lines = append(lines, l)
				}
			}
			if len(lines) > 0 {
				pick := []string{}
				add := func(l string) {
					for _, x := range pick {
						if x == l {
							return
						}
					}
					pick = append(pick, l)
				}
				for i := 0; i < len(lines) && i < 2; i++ {
					add(lines[i])
				}
				for i := max(0, len(lines)-2); i < len(lines); i++ {
					add(lines[i])
				}
				for _, l := range pick {
					f := "- " + clip(l, 200, 40)
					if !failSeen[f] {
						failSeen[f] = true
						ps.fails = append(ps.fails, f)
					}
				}
			}
			if t != "" && len([]rune(t)) <= 420 {
				ps.shorts = append(ps.shorts, "- `"+clip(cmd, 90, 20)+"` -> "+newlineRunRe.ReplaceAllString(t, " | "))
			}
		}
	}
	for i, c := range cmds {
		cmds[i] = "- `" + clip(c, 150, 40) + "`"
	}
	ps.users = users
	ps.cmds = cmds
	return ps
}

func scanCalls(text string) []string {
	var out []string
	i := 0
	for i < len(text) {
		for i < len(text) && (text[i] == ';' || text[i] == ' ' || text[i] == '\n') {
			i++
		}
		start := i
		for i < len(text) && text[i] != '(' {
			i++
		}
		if i >= len(text) {
			break
		}
		name := strings.TrimSpace(text[start:i])
		depth, inStr, esc := 0, false, false
		j := i
		for ; j < len(text); j++ {
			c := text[j]
			switch {
			case inStr && esc:
				esc = false
			case inStr && c == '\\':
				esc = true
			case c == '"':
				inStr = !inStr
			case !inStr && c == '(':
				depth++
			case !inStr && c == ')':
				depth--
			}
			if depth == 0 && !inStr && j > i {
				break
			}
		}
		call := text[start:min(j+1, len(text))]
		i = min(j+1, len(text))
		cmd := ""
		if name == "bash" || name == "powershell" {
			if m := bashCallRe.FindStringSubmatch(call); m != nil {
				var c string
				if json.Unmarshal([]byte(m[1]), &c) == nil {
					cmd = strings.Join(strings.Fields(c), " ")
				}
			}
		}
		out = append(out, cmd)
	}
	return out
}

var numberedRe = regexp.MustCompile(`^\d+\.\s+`)

func parsePinBlock(block string) pinSet {
	var ps pinSet
	var cur *[]string
	for _, l := range strings.Split(block, "\n") {
		t := strings.TrimRight(l, " \t\r")
		switch {
		case strings.HasPrefix(t, "### User messages"):
			cur = &ps.users
		case strings.HasPrefix(t, "### Commands run"):
			cur = &ps.cmds
		case strings.HasPrefix(t, "### Failure and error lines"):
			cur = &ps.fails
		case strings.HasPrefix(t, "### Short command outputs"):
			cur = &ps.shorts
		case strings.HasPrefix(t, "#"), t == "", strings.HasPrefix(t, "<!--"):
		case cur == nil:
		case cur == &ps.users:
			if strings.HasPrefix(t, "[... ") {
				continue
			}
			*cur = append(*cur, numberedRe.ReplaceAllString(t, ""))
		default:
			*cur = append(*cur, t)
		}
	}
	return ps
}

func stripPinned(s string) (string, pinSet) {
	var old pinSet
	for _, b := range pinBlockRe.FindAllString(s, -1) {
		old = mergePins(old, parsePinBlock(b))
	}
	s = pinBlockRe.ReplaceAllString(s, "")
	s = fileListRe.ReplaceAllString(s, "")
	return strings.TrimSpace(s), old
}

func dedupeKeepLast(items []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(items))
	for i := len(items) - 1; i >= 0; i-- {
		if !seen[items[i]] {
			seen[items[i]] = true
			out = append(out, items[i])
		}
	}
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return out
}

func mergePins(old, nw pinSet) pinSet {
	var m pinSet
	m.users = append(append([]string{}, old.users...), nw.users...)
	m.cmds = dedupeKeepLast(append(append([]string{}, old.cmds...), nw.cmds...))
	m.fails = dedupeKeepLast(append(append([]string{}, old.fails...), nw.fails...))
	m.shorts = dedupeKeepLast(append(append([]string{}, old.shorts...), nw.shorts...))
	m.users = dedupeAdjacent(m.users)
	return m
}

func dedupeAdjacent(items []string) []string {
	out := items[:0:0]
	for _, x := range items {
		if len(out) > 0 && out[len(out)-1] == x {
			continue
		}
		out = append(out, x)
	}
	return out
}

func sumLen(items []string) int {
	n := 0
	for _, s := range items {
		n += len(s) + 1
	}
	return n
}

func (p pinSet) render() string {
	if p.empty() {
		return ""
	}
	users := append([]string{}, p.users...)
	omitted := 0
	for sumLen(users) > capUsers && len(users) > 4 {
		users = append(users[:2], users[3:]...)
		omitted++
	}
	var numbered []string
	for i, u := range users {
		if omitted > 0 && i == 2 {
			numbered = append(numbered, fmt.Sprintf("[... %d older user messages omitted ...]", omitted))
		}
		numbered = append(numbered, fmt.Sprintf("%d. %s", i+1, u))
	}
	var sec []string
	if len(numbered) > 0 {
		sec = append(sec, pinTitleUsers+"\n"+strings.Join(numbered, "\n"))
	}
	if c := tail(p.cmds, capCmds); len(c) > 0 {
		sec = append(sec, pinTitleCmds+"\n"+strings.Join(c, "\n"))
	}
	if f := tail(p.fails, capFails); len(f) > 0 {
		sec = append(sec, pinTitleFails+"\n"+strings.Join(f, "\n"))
	}
	if s := tail(p.shorts, capShort); len(s) > 0 {
		sec = append(sec, pinTitleShort+"\n"+strings.Join(s, "\n"))
	}
	return pinBegin + "\n## Pinned facts (copied from the session by the compaction tool, not written by a model)\n\n" + strings.Join(sec, "\n\n") + "\n" + pinEnd
}
