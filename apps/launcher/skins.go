package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

type SkinCfg struct {
	Theme      string  `json:"theme"`
	Background string  `json:"background"`
	Dim        float64 `json:"dim"`
}

func defaultSkin() SkinCfg { return SkinCfg{Theme: "dark", Dim: 0.55} }

var skinExts = map[string]string{
	".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
	".webp": "image/webp", ".avif": "image/avif", ".svg": "image/svg+xml",
}

var skinNameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._\-]{0,79}$`)

const maxSkinBytes = 20 << 20

func cleanSkinName(name string) (string, bool) {
	name = filepath.Base(strings.ReplaceAll(name, "\\", "/"))
	var sb strings.Builder
	for _, r := range name {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '.', r == '-', r == '_':
			sb.WriteRune(r)
		case r == ' ':
			sb.WriteRune('_')
		}
	}
	n := strings.TrimLeft(sb.String(), ".-_")
	if len(n) > 80 {
		ext := filepath.Ext(n)
		n = n[:80-len(ext)] + ext
	}
	if _, ok := skinExts[strings.ToLower(filepath.Ext(n))]; !ok || !skinNameRe.MatchString(n) {
		return "", false
	}
	return n, true
}

func sniffImage(b []byte, ext string) bool {
	switch strings.ToLower(ext) {
	case ".png":
		return bytes.HasPrefix(b, []byte("\x89PNG\r\n\x1a\n"))
	case ".jpg", ".jpeg":
		return bytes.HasPrefix(b, []byte("\xff\xd8\xff"))
	case ".gif":
		return bytes.HasPrefix(b, []byte("GIF87a")) || bytes.HasPrefix(b, []byte("GIF89a"))
	case ".webp":
		return len(b) > 12 && bytes.HasPrefix(b, []byte("RIFF")) && bytes.Equal(b[8:12], []byte("WEBP"))
	case ".avif":
		return len(b) > 12 && bytes.Equal(b[4:8], []byte("ftyp")) && (bytes.Contains(b[8:32], []byte("avif")) || bytes.Contains(b[8:32], []byte("avis")))
	case ".svg":
		head := strings.ToLower(string(b[:min(len(b), 512)]))
		return strings.Contains(head, "<svg") || (strings.HasPrefix(strings.TrimSpace(head), "<?xml") && strings.Contains(strings.ToLower(string(b[:min(len(b), 4096)])), "<svg"))
	}
	return false
}

type skinInfo struct {
	Name string `json:"name"`
	Size int64  `json:"size"`
}

func listSkins(dir string) []skinInfo {
	ents, err := os.ReadDir(dir)
	out := []skinInfo{}
	if err != nil {
		return out
	}
	for _, e := range ents {
		if e.IsDir() || !e.Type().IsRegular() {
			continue
		}
		if _, ok := skinExts[strings.ToLower(filepath.Ext(e.Name()))]; !ok || !skinNameRe.MatchString(e.Name()) {
			continue
		}
		if fi, err := e.Info(); err == nil {
			out = append(out, skinInfo{Name: e.Name(), Size: fi.Size()})
		}
	}
	sort.Slice(out, func(i, j int) bool { return strings.ToLower(out[i].Name) < strings.ToLower(out[j].Name) })
	return out
}

func (u *UI) skinsDir() string { return u.skinDir }

func (u *UI) skinServe(w http.ResponseWriter, r *http.Request) {
	name := strings.TrimPrefix(r.URL.Path, "/launcher/skin/")
	h := w.Header()
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; sandbox")
	if name == "_icon.svg" {
		h.Set("Content-Type", "image/svg+xml")
		h.Set("Cache-Control", "max-age=300")
		_, _ = w.Write([]byte(shortcutIcon))
		return
	}
	if name == "_stars.svg" {
		h.Set("Content-Type", "image/svg+xml")
		h.Set("Cache-Control", "max-age=300")
		_, _ = w.Write([]byte(galaxyStarsSVG))
		return
	}
	if name != filepath.Base(name) || !skinNameRe.MatchString(name) {
		http.NotFound(w, r)
		return
	}
	ctype, ok := skinExts[strings.ToLower(filepath.Ext(name))]
	if !ok {
		http.NotFound(w, r)
		return
	}
	b, err := os.ReadFile(filepath.Join(u.skinsDir(), name))
	if err != nil {
		http.NotFound(w, r)
		return
	}
	h.Set("Content-Type", ctype)
	h.Set("Cache-Control", "max-age=60")
	_, _ = w.Write(b)
}

func (u *UI) skinUpload(w http.ResponseWriter, r *http.Request) {
	name, ok := cleanSkinName(r.URL.Query().Get("name"))
	if !ok {
		writeErr(w, http.StatusBadRequest, "the file name must end in .png .jpg .jpeg .gif .webp .avif or .svg", "skin_name")
		return
	}
	b, err := io.ReadAll(io.LimitReader(r.Body, maxSkinBytes+1))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error(), "skin_read")
		return
	}
	if len(b) > maxSkinBytes {
		writeErr(w, http.StatusRequestEntityTooLarge, "a skin picture is at most 20 MB", "skin_size")
		return
	}
	if !sniffImage(b, filepath.Ext(name)) {
		writeErr(w, http.StatusBadRequest, "that file is not really a "+strings.ToUpper(strings.TrimPrefix(filepath.Ext(name), "."))+" image", "skin_type")
		return
	}
	if err := os.MkdirAll(u.skinsDir(), 0o700); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "skin_dir")
		return
	}
	tmp := filepath.Join(u.skinsDir(), "."+name+".tmp")
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "skin_write")
		return
	}
	if err := os.Rename(tmp, filepath.Join(u.skinsDir(), name)); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "skin_write")
		return
	}
	jsonOut(w, obj{"ok": true, "name": name})
}

func (u *UI) skinDelete(w http.ResponseWriter, r *http.Request) {
	var body struct{ Action, Name string }
	b, _ := io.ReadAll(io.LimitReader(r.Body, 1<<12))
	if err := json.Unmarshal(b, &body); err != nil || body.Action != "delete" {
		writeErr(w, http.StatusBadRequest, `expected {"action":"delete","name":"..."}`, "skin_args")
		return
	}
	if body.Name != filepath.Base(body.Name) || !skinNameRe.MatchString(body.Name) {
		writeErr(w, http.StatusBadRequest, "bad file name", "skin_name")
		return
	}
	if err := os.Remove(filepath.Join(u.skinsDir(), body.Name)); err != nil && !os.IsNotExist(err) {
		writeErr(w, http.StatusInternalServerError, err.Error(), "skin_delete")
		return
	}
	c := u.st.get()
	if c.Skin.Background == body.Name {
		c.Skin.Background = ""
	}
	_ = u.st.set(c)
	jsonOut(w, obj{"ok": true})
}

type SkinPatch struct {
	Theme      *string  `json:"theme"`
	Background *string  `json:"background"`
	Dim        *float64 `json:"dim"`
}

func (p SkinPatch) apply(s *SkinCfg, dir string) error {
	exists := func(n string) bool {
		if n != filepath.Base(n) || !skinNameRe.MatchString(n) {
			return false
		}
		fi, err := os.Stat(filepath.Join(dir, n))
		return err == nil && fi.Mode().IsRegular()
	}
	if p.Theme != nil {
		switch *p.Theme {
		case "dark", "sakura", "light":
			s.Theme = *p.Theme
		default:
			return errBad("theme must be dark, sakura or light")
		}
	}
	if p.Background != nil {
		if *p.Background != "" && !exists(*p.Background) {
			return errBad("background picture " + *p.Background + " is not in the skins folder")
		}
		s.Background = *p.Background
	}
	if p.Dim != nil {
		if *p.Dim < 0 || *p.Dim > 0.9 {
			return errBad("dimming must be between 0 and 0.9")
		}
		s.Dim = *p.Dim
	}
	return nil
}

type badInput string

func (e badInput) Error() string { return string(e) }
func errBad(s string) error      { return badInput(s) }
