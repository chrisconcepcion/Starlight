package main

import (
	"os"
	"path/filepath"
	"strings"
)

func libDirs(bin string) []string {
	cands := []string{bin + ".libs", filepath.Join(filepath.Dir(bin), "lib")}
	if exe, err := os.Executable(); err == nil {
		cands = append(cands, filepath.Join(filepath.Dir(exe), "lib"))
	}
	var out []string
	seen := map[string]bool{}
	for _, d := range cands {
		if seen[d] {
			continue
		}
		seen[d] = true
		if fi, err := os.Stat(d); err == nil && fi.IsDir() {
			out = append(out, d)
		}
	}
	return out
}

func libPathEnv(bin string, environ []string) []string {
	dirs := libDirs(bin)
	if len(dirs) == 0 {
		return nil
	}
	v := strings.Join(dirs, ":")
	for _, kv := range environ {
		if cur, ok := strings.CutPrefix(kv, "LD_LIBRARY_PATH="); ok && cur != "" {
			v += ":" + cur
		}
	}
	return []string{"LD_LIBRARY_PATH=" + v}
}
