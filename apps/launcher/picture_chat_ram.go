package main

import (
	"os"
	"strconv"
	"strings"
)

type pictureChatStep struct {
	MiB   int
	Label string
}

var pictureChatSteps = []pictureChatStep{{pictureChatMiB, "Standard"}, {2 * pictureChatMiB, "Double"}, {4 * pictureChatMiB, "Four times"}}

const pictureChatFixedMiB = 147

var pictureChatKiBPerTok = map[string]float64{"q4_0": 9.0}

func validPictureChatMiB(n int) bool {
	if n == 0 {
		return true
	}
	for _, s := range pictureChatSteps {
		if s.MiB == n {
			return true
		}
	}
	return false
}

func normalPictureChatMiB(n int) int {
	if n == pictureChatMiB || !validPictureChatMiB(n) {
		return 0
	}
	return n
}

func (c EngineCfg) pictureChatMiBNow() int {
	for _, s := range pictureChatSteps {
		if c.PictureChatMiB == s.MiB {
			return s.MiB
		}
	}
	return pictureChatMiB
}

func pictureChatWholeTokens(perChatMiB int, kibPerTok float64) int {
	room := float64(perChatMiB)/float64(pictureChatSlots) - pictureChatFixedMiB
	if room <= 0 || kibPerTok <= 0 {
		return 0
	}
	return int(room*1024/kibPerTok) / 500 * 500
}

func pictureChatsCopyShown(c EngineCfg, caps engineCaps) bool {
	return caps.PictureChats && c.Vision && c.Spec == "mtp" && len(c.Devices) >= 2 && lanesToSend(c, caps) >= 2
}

const (
	chatRAMWhyPictures = "pictures"
	chatRAMWhyChats    = "chats"
	chatRAMWhySpeed    = "speed"
	chatRAMWhyProgram  = "program"
)

var chatRAMWhyCodes = []string{chatRAMWhyPictures, chatRAMWhyChats, chatRAMWhySpeed, chatRAMWhyProgram}

func pictureChatWhy(c EngineCfg, caps engineCaps) string {
	switch {
	case pictureChatsCopyShown(c, caps):
		return ""
	case !c.Vision:
		return chatRAMWhyPictures
	case lanesToSend(c, caps) < 2:
		return chatRAMWhyChats
	case c.Spec != "mtp":
		return chatRAMWhySpeed
	case !caps.PictureChats:
		return chatRAMWhyProgram
	}
	return ""
}

func (c EngineCfg) pictureChatRAM(caps engineCaps, vendor string, window int, m *Supported) obj {
	if vendor == "amd" {
		caps.PictureChats = false
	}
	chats := lanesToSend(c, caps)
	kv := c.KVDtype
	if kv == "" && m != nil {
		kv = m.defaultKV()
	}
	kib := pictureChatKiBPerTok[kv]
	steps := []obj{}
	for _, s := range pictureChatSteps {
		whole := pictureChatWholeTokens(s.MiB, kib)
		all := window > 0 && whole > 0 && whole >= window
		if all {
			whole = window
		}
		steps = append(steps, obj{"mib": s.MiB, "label": s.Label, "whole_tokens": whole, "whole_window": all, "ram_mib": 2 * chats * s.MiB})
	}
	return obj{
		"show":          pictureChatsCopyShown(c, caps),
		"why":           pictureChatWhy(c, caps),
		"typed":         argsHave(c.ExtraArgs, "--host-kv-mib"),
		"chats":         chats,
		"kv":            kv,
		"kv_measured":   kib > 0,
		"chosen":        c.pictureChatMiBNow(),
		"steps":         steps,
		"window":        window,
		"free_mib":      freeRAMMiB(),
		"fixed_mib":     pictureChatFixedMiB,
		"kib_per_token": kib,
		"states":        pictureChatSlots,
	}
}

func freeRAMMiB() int {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "MemAvailable:") {
			if f := strings.Fields(line); len(f) >= 2 {
				if kb, err := strconv.Atoi(f[1]); err == nil {
					return kb / 1024
				}
			}
		}
	}
	return 0
}
