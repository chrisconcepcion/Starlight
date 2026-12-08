package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type servesVerdict struct {
	Serves bool   `json:"serves"`
	Why    string `json:"why"`
}

func askEngineServes(bin string, args []string) (servesVerdict, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, append([]string{"--check-serves"}, args...)...).Output()
	var v servesVerdict
	if jerr := json.Unmarshal(out, &v); jerr != nil {
		return v, fmt.Errorf("%s --check-serves printed %q (%v)", bin, strings.TrimSpace(string(out)), err)
	}
	var ee *exec.ExitError
	if err != nil && !(errors.As(err, &ee) && ee.ExitCode() == 3) {
		return v, err
	}
	return v, nil
}

var servesAsked sync.Map

func engineServes(c EngineCfg, m *Supported, bin string) error {
	if bin == "" || m.Family != "27b" || engineVendor(bin) == "amd" {
		return nil
	}
	caps := readCaps(bin)
	if !caps.CheckServes {
		return nil
	}
	fi, err := os.Stat(bin)
	if err != nil {
		return nil
	}
	args, _ := buildCommand(c, m.Family, engineVendor(bin), caps)
	key := fmt.Sprintf("%s|%d|%d|%s", bin, fi.Size(), fi.ModTime().UnixNano(), strings.Join(args, "\x00"))
	var v servesVerdict
	if got, ok := servesAsked.Load(key); ok {
		v = got.(servesVerdict)
	} else {
		if v, err = askEngineServes(bin, args); err != nil {
			return nil
		}
		servesAsked.Store(key, v)
	}
	if !v.Serves {
		return fmt.Errorf("the engine program %s does not serve this start: %s", filepath.Base(bin), v.Why)
	}
	return nil
}
