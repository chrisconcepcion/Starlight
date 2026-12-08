package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type OfferCell struct {
	ID           string   `json:"id"`
	Title        string   `json:"title"`
	Group        string   `json:"group"`
	Family       string   `json:"family"`
	File         string   `json:"file"`
	MD5          string   `json:"md5"`
	Vendor       string   `json:"vendor"`
	Cards        int      `json:"cards"`
	Spec         string   `json:"spec"`
	Drafter      string   `json:"drafter,omitempty"`
	DrafterLabel string   `json:"drafter_label,omitempty"`
	KV           string   `json:"kv"`
	Chats        int      `json:"chats"`
	Lanes        int      `json:"lanes"`
	Tier         bool     `json:"tier"`
	Window       int      `json:"window"`
	Row          *Largest `json:"row,omitempty"`
	Fresh        bool     `json:"fresh"`
	Default      bool     `json:"default"`
	AblOf        string   `json:"abl_of,omitempty"`
	Gap          string   `json:"gap,omitempty"`
	Args         []string `json:"args,omitempty"`
	PicWindow    int      `json:"pictures_window,omitempty"`

	cfg *EngineCfg
}

type offerEngines func(family, vendor string) string

func offerCells(engine offerEngines, assume bool) []OfferCell {
	var out []OfferCell
	for _, e := range supportedCatalog.all() {
		if e.Hidden {
			continue
		}
		e := e
		makers := []string{"amd", "nvidia"}
		if e.Vendor != "" {
			makers = []string{e.Vendor}
		}
		for _, v := range makers {
			cardCounts := []int{1}
			if v == "nvidia" {
				cardCounts = append(cardCounts, 2)
			}
			bin := engine(e.Family, v)
			caps := readCaps(bin)
			if assume {
				caps = engineCaps{MaxConc: true, KVHostTier: true, QueueWait: true}
			}
			for _, nc := range cardCounts {
				if e.cards() > nc {
					continue
				}
				for _, spec := range e.Spec {
					type draft struct{ file, label string }
					drafters := []draft{{}}
					if spec == "dflash2" {
						drafters = nil
						known := map[string]drafterKnown{}
						for _, k := range knownDrafters() {
							known[k.File] = k
						}
						for _, r := range e.drafterRules() {
							if r.forVendor(v) {
								f := canonicalDrafterFile(r.File)
								lab := drafterLabel(f)
								if k, ok := known[f]; ok {
									lab = k.Label
								}
								drafters = append(drafters, draft{r.File, lab})
							}
						}
					}
					chats := []int{1}
					if v == "nvidia" && nc >= 2 && e.Family == "27b" {
						r := lanesFor(nc, spec)
						chats = nil
						for i := r.Min; i <= r.Max; i++ {
							chats = append(chats, i)
						}
					} else if (v == "nvidia" || v == "amd") && nc == 1 && e.Family == "flash" {
						chats = []int{1, 2}
					} else if nc == 2 && e.Family == "flash" && e.twoCardChats(v) {
						chats = []int{1, 2}
					}
					for _, d := range drafters {
						for _, n := range chats {
							base := EngineCfg{Bin: bin, Spec: spec, Devices: []int{0}}
							if nc == 2 {
								base.Devices = []int{0, 1}
							}
							if len(e.Files) > 0 {
								base.Model = "/x/" + e.Files[0]
							}
							if (nc == 2 && v == "nvidia" && e.Family == "27b") || (nc == 1 && (v == "nvidia" || v == "amd") && e.Family == "flash") || (nc == 2 && e.Family == "flash" && e.twoCardChats(v)) {
								base.MaxConcurrency = n
							}
							if d.file != "" {
								base.Sidecar = "/x/" + d.file
							}
							for _, kv := range base.kvOffer(&e, v) {
								variants := []bool{true}
								if caps.KVHostTier && kv == "q4_0" && nc == 1 && e.Family == "27b" {
									variants = []bool{true, false}
								}
								for vi, tierWanted := range variants {
									cfg := base
									cfg.KVDtype = kv
									if len(variants) > 1 {
										t := tierWanted
										cfg.KVHostTier = &t
									}
									row, win := cfg.windowRowCaps(&e, v, caps)
									picWin := cfg.picturesWindow(&e, v, caps)
									lanes := 1
									if nc == 2 && v == "nvidia" && e.Family == "27b" {
										lanes = cfg.lanesNow()
									} else if (nc == 1 && (v == "nvidia" || v == "amd") && e.Family == "flash") || (nc == 2 && e.twoCardChats(v)) {
										lanes = cfg.flashLanesNow()
									}
									cfgKept := cfg
									cfgKept.VisionMaxTokens = e.VisionBudget
									c := OfferCell{ID: e.ID, Title: e.Title, Group: e.Group, Family: e.Family, AblOf: e.AblOf, Vendor: v, Cards: nc, Spec: spec, Drafter: canonicalDrafterFile(d.file), DrafterLabel: d.label,
										KV: kv, Chats: n, Lanes: lanes, Tier: cfg.tierOn(caps), Window: win, PicWindow: picWin, cfg: &cfgKept}
									if len(e.Files) > 0 {
										c.File = e.Files[0]
									}
									if len(e.MD5) > 0 && len(e.MD5[0]) >= 8 {
										c.MD5 = e.MD5[0][:8]
									}
									if row != nil {
										r := *row
										c.Row = &r
									}
									c.Fresh = vi == 0 && kv == e.defaultKV() && n == chats[0]
									c.Default = c.Fresh && spec == e.defaultSpec() && (d.file == "" || d.file == e.drafterFile(v))
									if why, ok := declaredGaps[fmt.Sprintf("%s|%s|%d|%s|%s", c.ID, c.Vendor, c.Cards, c.Spec, c.Drafter)]; ok && c.Window == 0 {
										c.Gap = why
									}
									out = append(out, c)
								}
							}
						}
					}
				}
			}
		}
	}
	return out
}

var declaredGaps = map[string]string{}

const iqaAMDGap = "no window of this start on an RX 9070 XT yet (IQ-A's measured rows on that card, 2026-11-03: DFlash2 with the default drafter and the hosted cache on; DFlash2 and MTP on the card's own memory); the card's next window measures it"

func init() {
	for _, id := range []string{"27b-iqa", "27b-iqa-abl"} {
		for _, c := range []string{"mtp|", "off|", "dflash2|qwen38_27b_dflash2_zlab_q4g64_pruned.sidecar.json"} {
			declaredGaps[id+"|amd|1|"+c] = iqaAMDGap
		}
	}
	declaredGaps["27b-7900xtx-q4mix|amd|1|dflash2|qwen38_27b_dflash2_zlab_q4g64_pruned.sidecar.json"] =
		"the standard 4-bit drafter's own file is not on this machine and no window of it is measured on this artifact; a machine that holds the file measures this cell - L3 keeps the drafter in the list, the page greys it when the file is absent"
}

func offerDigest(cells []OfferCell) string {
	lines := make([]string, 0, len(cells))
	for _, c := range cells {
		lines = append(lines, fmt.Sprintf("%s|%s|%d|%s|%s|%s|%d|%d|%t|%d", c.ID, c.Vendor, c.Cards, c.Spec, c.Drafter, c.KV, c.Chats, c.Lanes, c.Tier, c.Window))
	}
	sort.Strings(lines)
	sum := sha256.Sum256([]byte(strings.Join(lines, "\n")))
	return hex.EncodeToString(sum[:])[:12]
}

func (c OfferCell) pictureArgs() []string {
	if c.cfg == nil || c.Family != "27b" || c.PicWindow <= 0 {
		return nil
	}
	cfg := *c.cfg
	d := defaultConfig().Engine
	cfg.Port, cfg.ModelID, cfg.PrefixReuse, cfg.DraftTokens, cfg.MTPDraft = d.Port, d.ModelID, d.PrefixReuse, d.DraftTokens, d.MTPDraft
	cfg.Model = "<MODEL>"
	cfg.MaxContext = c.PicWindow
	cfg.Vision = true
	cfg.EmbedHost = tableDefault(c.Vendor)
	args, _ := buildCommand(cfg, c.Family, c.Vendor, engineCaps{MaxConc: true, KVHostTier: true, QueueWait: true, VisionMaxTokens: true, D2Pictures: true, D2PicsOneCard: true})
	return args
}

func listOffer(dirs []string) error {
	if len(dirs) == 0 {
		dirs = engineDirs(Config{})
	}
	engines := scanEngines(dirs, engineVendor)
	cells := offerCells(func(family, vendor string) string { return engineOfFamily(engines, family, vendor) }, true)
	for i := range cells {
		cells[i].Args = cells[i].pictureArgs()
	}
	have := map[string]string{}
	for _, f := range []string{"27b", "flash"} {
		for _, v := range []string{"amd", "nvidia"} {
			if b := engineOfFamily(engines, f, v); b != "" {
				have[f+"/"+v] = filepath.Base(b)
			}
		}
	}
	b, err := json.MarshalIndent(map[string]any{"engines": have, "digest": offerDigest(cells), "cells": cells}, "", " ")
	if err != nil {
		return err
	}
	fmt.Fprintln(os.Stdout, string(b))
	if len(have) == 0 {
		return fmt.Errorf("no engine program was found in %s: the windows below say what a start WITHOUT the hosted cache and without chats at once is suggested", strings.Join(dirs, ", "))
	}
	return nil
}
