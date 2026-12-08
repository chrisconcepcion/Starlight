package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	flashDesktopGiB = 32
	flashMaxPinGiB  = 40
	flashLoanTokens = "32768"
	flashLoanMaxPin = 16

	flashMTPHotEnv = "STARLIGHT_FN_MTP_HOT=512"

	flashPFWindowEnv = "STARLIGHT_FN_PF_WINDOW=0"

	flashABFuseEnv = "STARLIGHT_FN_AB_FUSE=1"
)

func flashTP2(c EngineCfg, vendor string, caps engineCaps) bool {
	return len(c.Devices) == 2 && vendor == "nvidia" && caps.TensorSplit
}

func cardRamStart(c EngineCfg) string {
	if c.twoCard || len(c.Devices) != 1 || !is16GiBCardStart(targetOfBin(c.Bin)) {
		return ""
	}
	if familyOfEngine(filepath.Base(c.Bin)) == "flash" {
		return ramFromCardKind
	}
	return ""
}

var memAvailableGiB = func() int {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "MemAvailable:") {
			f := strings.Fields(line)
			if len(f) >= 2 {
				if kb, err := strconv.ParseInt(f[1], 10, 64); err == nil {
					return int(kb / 1048576)
				}
			}
		}
	}
	return 0
}

func flashPinGiB(availGiB int) int {
	n := availGiB - flashDesktopGiB
	if n > flashMaxPinGiB {
		n = flashMaxPinGiB
	}
	if n < 2 {
		return 0
	}
	return n
}

func flashTP2Env(c EngineCfg, startRAMGiB string) []string {
	env := []string{"STARLIGHT_FN_POPULATE=0", "STARLIGHT_FN_COLD_HINT=2", flashMTPHotEnv, flashPFWindowEnv, flashABFuseEnv}
	pin := -1
	typed := c.ramTyped()
	if typed == "" {
		if n, err := strconv.ParseFloat(startRAMGiB, 64); err == nil && n >= 8 {
			pin = int(n) - 8
		}
		if pin > 0 {
			env = append(env, "STARLIGHT_FN_PIN_GIB="+strconv.Itoa(pin))
		}
	} else if n, err := strconv.ParseFloat(typed, 64); err == nil {
		pin = 0
		if n >= 9 {
			pin = int(n) - 8
		}
	}
	if pin >= 0 && pin <= flashLoanMaxPin {
		env = append(env, "STARLIGHT_FN_PREFILL_LOAN="+flashLoanTokens)
	}
	return env
}
