package main

import (
	"crypto/sha1"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const (
	legacyConfigFolder = "ninfer-launcher"
	legacyProviderName = "ninfer-launcher"
	legacyModelExt     = ".ninfer"
)

func migrateLegacyConfig(home, newPath string) {
	oldDir := filepath.Join(home, ".config", legacyConfigFolder)
	for _, name := range []string{"config.json", "supported.json"} {
		dst := filepath.Join(filepath.Dir(newPath), name)
		if name == "config.json" {
			dst = newPath
		}
		if _, err := os.Stat(dst); err == nil {
			continue
		}
		b, err := os.ReadFile(filepath.Join(oldDir, name))
		if err != nil {
			continue
		}
		if os.MkdirAll(filepath.Dir(dst), 0o700) == nil {
			_ = os.WriteFile(dst, b, 0o600)
		}
	}
}

func hasModelExt(name, ext string) bool {
	return strings.HasSuffix(name, ext) || (ext == ".starlight" && strings.HasSuffix(name, legacyModelExt))
}

const flashNewExt = ".starlight.gguf"

func isOldFlashName(base string) bool {
	return strings.HasSuffix(base, ".gguf") && !strings.HasSuffix(base, flashNewExt)
}

func currentName(base string) string {
	if strings.HasSuffix(base, legacyModelExt) {
		return strings.TrimSuffix(base, legacyModelExt) + ".starlight"
	}
	if isOldFlashName(base) {
		return strings.TrimSuffix(base, ".gguf") + flashNewExt
	}
	return base
}

func listsName(files []string, name string) bool {
	want := currentName(name)
	for _, f := range files {
		if currentName(f) == want {
			return true
		}
	}
	return false
}

func hasNewTwin(path string) bool {
	if strings.HasSuffix(path, legacyModelExt) {
		_, err := os.Stat(strings.TrimSuffix(path, legacyModelExt) + ".starlight")
		return err == nil
	}
	if isOldFlashName(filepath.Base(path)) {
		old, err := os.Stat(path)
		if err != nil {
			return false
		}
		nw, err := os.Stat(strings.TrimSuffix(path, ".gguf") + flashNewExt)
		return err == nil && (os.SameFile(old, nw) || old.Size() == nw.Size())
	}
	return false
}

func legacyLaneEnv() []string {
	return []string{
		"NINFER_WORKSPACE_MIB=288",
		"NINFER_AR_DEADLINE_MS=1800000",
		"NINFER_HC_TIMEOUT_MS=1800000",
	}
}

func startPath(model, linkDir string) (string, error) {
	if !strings.HasSuffix(model, legacyModelExt) {
		return model, nil
	}
	if twin := strings.TrimSuffix(model, legacyModelExt) + ".starlight"; sameSizeFile(model, twin) {
		return twin, nil
	}
	abs, err := filepath.Abs(model)
	if err != nil {
		return "", err
	}
	sum := sha1.Sum([]byte(abs))
	dir := filepath.Join(linkDir, "model-links")
	link := filepath.Join(dir, strings.TrimSuffix(filepath.Base(abs), legacyModelExt)+"-"+hex.EncodeToString(sum[:4])+".starlight")
	if cur, err := os.Readlink(link); err == nil && cur == abs {
		return link, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("the model %q has the ending this engine program no longer opens (%s) and the launcher could not make its link: %w", model, legacyModelExt, err)
	}
	_ = os.Remove(link)
	if err := os.Symlink(abs, link); err != nil {
		return "", fmt.Errorf("the model %q has the ending this engine program no longer opens (%s) and the launcher could not make its link: %w", model, legacyModelExt, err)
	}
	return link, nil
}

func sameSizeFile(a, b string) bool {
	fa, err := os.Stat(a)
	if err != nil {
		return false
	}
	fb, err := os.Stat(b)
	return err == nil && (os.SameFile(fa, fb) || (fa.Size() == fb.Size() && fa.Size() > 0))
}
