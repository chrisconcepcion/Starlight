package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

func captureFailedRequest(id, kind string, req obj) {
	dir := os.Getenv("STARLIGHT_CAPTURE_DIR")
	if dir == "" || (kind != "loop" && kind != "thinking_only") || req == nil {
		return
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return
	}
	b, err := json.Marshal(req)
	if err != nil {
		return
	}
	name := fmt.Sprintf("%s_%s_%s.json", time.Now().Format("20060102-150405"), id, kind)
	_ = os.WriteFile(filepath.Join(dir, name), b, 0o600)
}
