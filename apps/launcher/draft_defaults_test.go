package main

import (
	"strings"
	"testing"
)

// Owner msg-561 (2026-12-08): a 27B start with DFlash2 must default to 7 drafted tokens and
// MTP to 3 - he had seen above 130 tok/s weighted decode at 7 and found a start running at 3.
// The defaults live in defaultConfig and in the orDefault fallbacks of the built command; these
// cells pin both, for an untouched page and for a settings file that names no draft numbers.

func draftWord(args string) string {
	f := strings.Fields(args)
	for i, w := range f {
		if w == "--draft-tokens" && i+1 < len(f) {
			return f[i+1]
		}
	}
	return ""
}

func TestDraftDefaults27B(t *testing.T) {
	e := defaultConfig().Engine
	if e.DraftTokens != 7 {
		t.Errorf("untouched settings: DFlash2 draft tokens = %d, want 7", e.DraftTokens)
	}
	if e.MTPDraft != 3 {
		t.Errorf("untouched settings: MTP draft tokens = %d, want 3", e.MTPDraft)
	}
}

func TestDraftCommand27B(t *testing.T) {
	for _, vendor := range []string{"amd", "nvidia"} {
		d := defaultConfig().Engine
		d.Model, d.Spec, d.Sidecar = "/m/iqa.starlight", "dflash2", "/d/hyb3.sidecar.json"
		if got := draftWord(line0(d, vendor)); got != "7" {
			t.Errorf("%s: untouched DFlash2 start drafts %q, want 7", vendor, got)
		}
		m := defaultConfig().Engine
		m.Model, m.Spec, m.Sidecar = "/m/iqa.starlight", "mtp", ""
		if got := draftWord(line0(m, vendor)); got != "3" {
			t.Errorf("%s: untouched MTP start drafts %q, want 3", vendor, got)
		}
		// a settings file that names no draft numbers drafts the same
		z := EngineCfg{Model: "/m/iqa.starlight", Port: 8192, ModelID: "qwen3.8-27b", MaxContext: 65536, Spec: "dflash2", Sidecar: "/d/hyb3.sidecar.json"}
		if got := draftWord(line0(z, vendor)); got != "7" {
			t.Errorf("%s: numberless DFlash2 settings draft %q, want 7", vendor, got)
		}
		z.Spec, z.Sidecar = "mtp", ""
		if got := draftWord(line0(z, vendor)); got != "3" {
			t.Errorf("%s: numberless MTP settings draft %q, want 3", vendor, got)
		}
	}
}

func line0(c EngineCfg, vendor string) string {
	args, _ := buildCommand(c, "27b", vendor, engineCaps{})
	return strings.Join(args, " ")
}
