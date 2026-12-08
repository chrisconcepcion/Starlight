package main

import (
	"fmt"
	"math"
	"path/filepath"
	"strconv"
	"strings"
)

func ramBoxUsed(c EngineCfg) bool {
	return true
}

const ramDetectWord = "detect"

const (
	ramWorkingSetGiB = 8.0
	ramAutoLeaveGiB  = 16.0
)

const (
	ramFromRow      = "row"
	ramFromBoard    = "board"
	ramFromThisPC   = "this_pc"
	ramFromTwoCard  = "two_cards"
	ramFromEngine   = "engine_auto"
	ramFromCardKind = "card_16gb"
)

var hostMemTotalGiBHook func() float64

func hostMemTotalGiB() float64 {
	if hostMemTotalGiBHook != nil {
		return hostMemTotalGiBHook()
	}
	return kbField(readText("/proc/meminfo"), "MemTotal:")
}

func thisPCsRamGiB(totalGiB float64) (string, bool) {
	if totalGiB <= 0 {
		return "", false
	}
	return trimGiB(math.Max(0, math.Floor((totalGiB-ramAutoLeaveGiB)*2)/2)), true
}

func (c EngineCfg) ramTyped() string {
	v := strings.TrimSpace(c.RAMGiB)
	if strings.EqualFold(v, "auto") {
		return ""
	}
	return v
}

func declaredRamAt(c EngineCfg, availGiB int) (number, kind string) {
	target := targetOfBin(c.Bin)
	if r, ok := ramRowFor(target, c.Model); ok {
		return trimGiB(r.RAMGiB), ramFromRow
	}
	fb := ""
	if t, err := ramRows(); err == nil {
		fb = strings.TrimSpace(t.Fallback[target])
	}
	if fb != "" && fb != "auto" && fb != ramDetectWord {
		return fb, ramFromBoard
	}
	if c.twoCard {
		if availGiB < 0 {
			availGiB = memAvailableGiB()
		}
		return trimGiB(ramWorkingSetGiB + float64(flashPinGiB(availGiB))), ramFromTwoCard
	}
	if n, ok := thisPCsRamGiB(hostMemTotalGiB()); ok {
		if cardRamStart(c) != "" {
			return trimGiB(flashDefaultRamGiB), ramFromCardKind
		}
		return n, ramFromThisPC
	}
	return "auto", ramFromEngine
}

func declaredRam(c EngineCfg) (number, kind string) {
	return declaredRamAt(c, -1)
}

func declaredRamGiB(c EngineCfg) string {
	n, _ := declaredRam(c)
	return n
}

func ramNumberFor(c EngineCfg) string {
	if ram := c.ramTyped(); ram != "" {
		return ram
	}
	n, _ := declaredRam(c)
	return n
}

func ramNumberForStart(c EngineCfg, availGiB int) string {
	if ram := c.ramTyped(); ram != "" {
		return ram
	}
	n, _ := declaredRamAt(c, availGiB)
	return n
}

func ramBoxWords(c EngineCfg) string {
	if t := targetOfBin(c.Bin); familyOfEngine(filepath.Base(c.Bin)) == "flash" && (t == targetRDNA4 || t == targetBlackwell) {
		return "Set a number for this card: it goes to the engine as --ram-gib. The engine keeps 8 GiB of measured working set and pins the rest of the number as the pinned expert tier, in half-GiB steps of whole expert layers; when this PC cannot hold that it cuts the tier down, it never refuses the start. 0 means no pinned tier." + declaredWordsSentence(c)
	}
	return ""
}

func declaredWordsSentence(c EngineCfg) string {
	if r, ok := ramRowFor(targetOfBin(c.Bin), c.Model); ok {
		tier := "and no expert tier is pinned"
		if r.PinGiB != nil {
			tier = fmt.Sprintf("with %.1f GiB of expert tier pinned", *r.PinGiB)
		}
		disk, diskClass := diskPlacementOf(c.Model)
		return fmt.Sprintf(" Left empty, the number is the product's declared allowance for this model: %s GiB, %s; the model has to sit on a %s disk, and the engine's scope is capped at that number.%s", trimGiB(r.RAMGiB), tier, r.MinDiskClass, diskPlacementWords(r.MinDiskClass, disk, diskClass))
	}
	n, kind := declaredRam(c)
	switch kind {
	case ramFromThisPC:
		if n == "0" {
			return " Untouched, the box shows 0 GiB: this PC has no more memory than the 16 GiB the engine leaves for the system, so nothing is pinned as the expert tier. The Detect this PC button puts it back after you type another. The product has no measured row for this card yet, so the number is UNVERIFIED."
		}
		return fmt.Sprintf(" Untouched, the box shows this PC's number: its memory (%.1f GiB) minus 16 GiB for the OS, the desktop and the page cache, rounded down to half a GiB = %s GiB. That is exactly what the engine's own auto would take on this PC, now written out; the Detect this PC button puts it back after you type another. The product has no measured row for this card yet, so the number is UNVERIFIED.", hostMemTotalGiB(), n)
	case ramFromCardKind:
		pc, _ := thisPCsRamGiB(hostMemTotalGiB())
		return fmt.Sprintf(" Untouched, the box shows %s GiB: the number of the 16 GB cards rule (all 16 GB cards get the same value, and the speed tests took 48): the 8 GiB working set plus 40 GiB pinned expert tier; the engine cuts that to what this PC can hold and never refuses the start. This PC's own number would be %s GiB (the Detect this PC button puts it in the box).", n, pc)
	case ramFromTwoCard:
		return fmt.Sprintf(" Untouched, the box shows %s GiB: the 8 GiB working set plus a pinned tier sized from the memory this PC has available right now, minus the 32 GiB the launcher keeps free for the rest of the computer, at most 40 GiB. The number is read once more when you press Start and the engine gets that one; the live line shows the number it was started with. The Detect this PC button puts it back after you type another. The product has no measured row for these cards yet, so the number is UNVERIFIED.", n)
	case ramFromEngine:
		return " This PC's memory cannot be read here, so the box stays empty and the engine's own rule applies: this PC's memory minus 16 GiB for the OS, the desktop and the page cache. The product has no measured row for this card yet, so that is UNVERIFIED."
	default:
		return fmt.Sprintf(" Left empty, the product's declared fallback for this board is %s GiB: the working set, with no pinned expert tier.", n)
	}
}

func ramBoxJSON(c EngineCfg) obj {
	return ramBoxJSONFor(c, nil, engineVendor(c.Bin), engineCaps{}, 0, 0, "")
}

func ramBoxJSONFor(c EngineCfg, m *Supported, vendor string, caps engineCaps, totalGiB, availGiB float64, sent string) obj {
	c.twoCard = flashTP2(c, vendor, caps)
	shown, detected := "", ""
	if ramBoxUsed(c) {
		avail := int(availGiB)
		if avail <= 0 {
			avail = memAvailableGiB()
		}
		n, kind := declaredRamAt(c, avail)
		switch kind {
		case ramFromThisPC, ramFromTwoCard:
			shown, detected = n, n
		case ramFromRow, ramFromBoard:
			shown = n
		case ramFromCardKind:
			shown = n
			detected, _ = thisPCsRamGiB(hostMemTotalGiB())
		}
	}
	o := obj{"used": ramBoxUsed(c), "words": ramBoxWords(c), "math": ramPinMath(c, m, vendor, caps, totalGiB, availGiB), "shown": shown, "detected": detected}
	if sent != "" {
		o["sent"] = sent
	}
	return o
}

const flashDefaultRamGiB = 48.0

const (
	flashTierIQ3S = 39.98
	flashTierXXS  = 29.88
)

func flashExpertTierGiB(m *Supported) float64 {
	if m == nil {
		return 0
	}
	switch m.ID {
	case "flash-turbo-clean":
		return flashTierIQ3S
	case "flash-xxs-turbo", "flash-xxs-turbo-mini":
		return flashTierXXS
	}
	return 0
}

func ramPinMath(c EngineCfg, m *Supported, vendor string, caps engineCaps, totalGiB, availGiB float64) string {
	if !ramBoxUsed(c) {
		return ""
	}
	if m != nil && m.Family != "flash" {
		return ""
	}
	const workingSetGiB = ramWorkingSetGiB
	const reserveGiB = 6.0
	var b strings.Builder
	b.WriteString("Formula (ram_plan.h): pinned expert tier = RAM setting - 8 GiB working set (capped at available RAM - 6 GiB reserve; remaining RAM stays OS page cache). ")
	fullTier := flashExpertTierGiB(m)
	fullRam := 0.0
	if fullTier > 0 {
		fullRam = workingSetGiB + fullTier
		fmt.Fprintf(&b, "This file's 48/48 expert layers need %.2f GiB pinned: a RAM setting of %.0f GiB is enough for one chat (a bigger number pins nothing more). ", fullTier, fullRam)
		if targetOfBin(c.Bin) == targetRDNA4 {
			b.WriteString("Two chats at once were measured on this card with 48. ")
		}
	}
	raw := c.ramTyped()
	budgetGiB := -1.0
	source := ""
	switch {
	case raw == "":
		if flashTP2(c, vendor, caps) && availGiB > 0 {
			pin := float64(flashPinGiB(int(availGiB)))
			budgetGiB = workingSetGiB + pin
			source = fmt.Sprintf("empty on 2 cards keeps 32 GiB desktop headroom (pins %.0f GiB)", pin)
		} else if n, kind := declaredRam(c); kind == ramFromThisPC {
			if v, err := strconv.ParseFloat(n, 64); err == nil {
				budgetGiB = v
				source = fmt.Sprintf("this PC's number (%.1f total - 16, rounded down to half a GiB = %s GiB)", totalGiB, n)
				if totalGiB <= 0 {
					source = fmt.Sprintf("this PC's number (%s GiB)", n)
				}
			}
		} else if kind == ramFromCardKind {
			if v, err := strconv.ParseFloat(n, 64); err == nil {
				budgetGiB = v
				source = fmt.Sprintf("the 16 GB cards rule (%s GiB)", n)
			}
		} else if kind == ramFromEngine {
			source = "this PC's memory cannot be read here: the engine's own rule, total RAM - 16 GiB"
		} else {
			source = "empty (program default)"
		}
	default:
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v >= 0 {
			budgetGiB = v
			source = fmt.Sprintf("%.0f GiB set", v)
		}
	}
	if budgetGiB >= 0 {
		tier := max(0, budgetGiB-workingSetGiB)
		if availGiB > 0 {
			capTier := max(0, availGiB-reserveGiB)
			if tier > capTier {
				tier = capTier
			}
		}
		if fullTier > 0 {
			if tier+0.05 >= fullTier {
				fmt.Fprintf(&b, "Current (%s): %.2f GiB pinned — all 48/48 layers fit in RAM.", source, min(tier, fullTier))
			} else {
				fmt.Fprintf(&b, "Current (%s): only %.2f of %.2f GiB pinned (%.2f GiB left unpinned in OS page cache/SSD — raise to >= %.0f GiB if RAM allows).", source, tier, fullTier, fullTier-tier, fullRam)
			}
		} else {
			fmt.Fprintf(&b, "Current (%s): up to %.1f GiB pinned tier.", source, tier)
		}
	} else if source != "" {
		fmt.Fprintf(&b, "Current: %s.", source)
	}
	if flashLanesToSend(c, caps, vendor) > 1 {
		b.WriteString(" Note: RAM pins host layers only; --lanes 2 with CAR on keeps primary VRAM slots only (no KV-tail).")
	}
	return b.String()
}
