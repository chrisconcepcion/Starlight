package main

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

//go:embed ext/repair_compaction.js
var repairExt []byte

const extName = "repair_compaction.js"

func (u *UI) extPath() string { return filepath.Join(u.piDir, "extensions", extName) }

func (u *UI) extStatus() obj {
	p := u.extPath()
	b, err := os.ReadFile(p)
	return obj{"path": p, "installed": err == nil, "current": err == nil && bytes.Equal(b, repairExt)}
}

func (u *UI) installExt() (already bool, backup string, err error) {
	p := u.extPath()
	stamp := time.Now().Format("20060102-150405")
	cur, rerr := os.ReadFile(p)
	if rerr != nil && !os.IsNotExist(rerr) {
		return false, "", rerr
	}
	if rerr == nil && bytes.Equal(cur, repairExt) {
		return true, "", nil
	}
	if rerr == nil {
		backup = p + ".bak-" + stamp
		if err := os.WriteFile(backup, cur, 0o644); err != nil {
			return false, "", err
		}
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return false, backup, err
	}
	tmp := p + ".tmp-" + stamp
	if err := os.WriteFile(tmp, repairExt, 0o644); err != nil {
		return false, backup, err
	}
	return false, backup, os.Rename(tmp, p)
}

func (u *UI) piExtension(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Action string `json:"action"`
	}
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<12))
	_ = json.Unmarshal(b, &body)
	p := u.extPath()
	stamp := time.Now().Format("20060102-150405")
	_, rerr := os.ReadFile(p)
	if rerr != nil && !os.IsNotExist(rerr) {
		writeErr(w, http.StatusInternalServerError, rerr.Error(), "pi_extension")
		return
	}
	switch body.Action {
	case "install":
		already, backup, err := u.installExt()
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "pi_extension")
			return
		}
		if already {
			jsonOut(w, obj{"ok": true, "already": true, "extension": u.extStatus()})
			return
		}
		out := obj{"ok": true, "extension": u.extStatus()}
		if backup != "" {
			out["backup"] = backup
		}
		jsonOut(w, out)
	case "remove":
		if rerr != nil {
			jsonOut(w, obj{"ok": true, "removed": false, "extension": u.extStatus()})
			return
		}
		kept := p + ".off-" + stamp
		if err := os.Rename(p, kept); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "pi_extension")
			return
		}
		jsonOut(w, obj{"ok": true, "removed": true, "kept": kept, "extension": u.extStatus()})
	default:
		writeErr(w, http.StatusBadRequest, `action must be "install" or "remove"`, "pi_extension")
	}
}
