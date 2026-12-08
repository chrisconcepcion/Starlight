//go:build !windows

package main

import (
	"fmt"
	"os"
	"syscall"
)

func diskPlacementOf(path string) (string, string) {
	st, err := os.Stat(path)
	if err != nil {
		return "", "unknown"
	}
	stt, ok := st.Sys().(*syscall.Stat_t)
	if !ok {
		return "", "unknown"
	}
	major := uint64(stt.Dev>>8)&0xfff | uint64(stt.Dev>>32)&0xffff0000
	minor := uint64(stt.Dev&0xff) | uint64(stt.Dev>>12)&0xfff00
	b, err := os.ReadFile("/proc/mdstat")
	mdstat := ""
	if err == nil {
		mdstat = string(b)
	}
	return diskClassOfSysfs("/sys", fmt.Sprintf("%d:%d", major, minor), mdstat)
}
