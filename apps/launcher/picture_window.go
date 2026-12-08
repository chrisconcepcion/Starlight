package main

import "strings"

const (
	pictureCostMiB = 66
)

var pictureCuts = map[string]int{"q4_0": 4096}

func (e EngineCfg) pictureCut(m *Supported, l *Largest, kv string, cards int) (int, bool) {
	if m == nil || m.Family != "27b" || l == nil || l.Tier || strings.HasPrefix(l.Note, "pictures on") {
		return 0, true
	}
	if n, ok := pictureCuts[kv]; ok && cards == 1 {
		return n, true
	}
	return 0, false
}

func (e EngineCfg) picturesCutNow(m *Supported, vendor string, caps engineCaps) int {
	if l, _, cut, pics := e.windowRowPics(m, vendor, caps); l != nil && pics {
		return cut
	}
	return 0
}

func (e EngineCfg) picturesWindow(m *Supported, vendor string, caps engineCaps) int {
	if l, text, cut, pics := e.windowRowPics(m, vendor, caps); l != nil && pics {
		return text - cut
	}
	return 0
}
