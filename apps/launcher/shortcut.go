package main

import (
	"errors"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

const shortcutName = "starlight-launcher"

const shortcutIcon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#9a82ea"/><stop offset="1" stop-color="#432a86"/></linearGradient></defs><rect width="256" height="256" rx="56" fill="url(#g)"/><path d="M128 40l25 63 67 5-51 44 16 66-57-36-57 36 16-66-51-44 67-5z" fill="#fff"/></svg>
`

func dataHome(home string) string {
	if d := os.Getenv("XDG_DATA_HOME"); d != "" {
		return d
	}
	return filepath.Join(home, ".local", "share")
}

func shortcutFiles(home string) (desktop, icon string) {
	data := dataHome(home)
	return filepath.Join(data, "applications", shortcutName+".desktop"), filepath.Join(data, "icons", "hicolor", "scalable", "apps", shortcutName+".svg")
}

func shortcutPNG(home string, size int) string {
	return filepath.Join(dataHome(home), "icons", "hicolor", fmt.Sprintf("%dx%d", size, size), "apps", shortcutName+".png")
}

func wmClassFor(page string) string {
	u, err := url.Parse(page)
	if err != nil {
		return ""
	}
	name := strings.NewReplacer(`\`, "_", "/", "_", ":", "_", "*", "_", "?", "_", `"`, "_", "<", "_", ">", "_", "|", "_").Replace(u.Hostname() + "_" + u.Path)
	return strings.Trim(name, "_")
}

func defaultPageURL() string { return pageURL(listenAddr(defaultConfig().Listen, "")) }

func execField(p string) string {
	if !strings.ContainsAny(p, " \t\"`$\\%<>~|&;*?#()'") {
		return p
	}
	r := strings.NewReplacer(`\`, `\\\\`, `"`, `\\"`, "`", "\\\\`", `$`, `\\$`, `%`, `%%`)
	return `"` + r.Replace(p) + `"`
}

func desktopEntry(exe, icon, class string) string {
	return desktopEntryExec(execField(exe)+" --open", icon, class)
}

func desktopEntryExec(execLine, icon, class string) string {
	s := "[Desktop Entry]\nType=Application\nVersion=1.0\nName=Starlight\nGenericName=Local AI models\n" +
		"Comment=Start and manage Starlight on this machine\nExec=" + execLine + "\nIcon=" + icon + "\nTerminal=false\n" +
		"Categories=Utility;\nStartupNotify=false\n"
	if class != "" {
		s += "StartupWMClass=" + class + "\n"
	}
	return s
}

func shortcutInstalled() bool {
	home, err := os.UserHomeDir()
	if err != nil {
		return false
	}
	d, _ := shortcutFiles(home)
	_, err = os.Stat(d)
	return err == nil
}

func writeAtomic(path string, data []byte, mode os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp%d", path, os.Getpid())
	if err := os.WriteFile(tmp, data, mode); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

func writeShortcutFiles(home, execLine string) (string, error) {
	d, svg := shortcutFiles(home)
	for _, n := range iconSizes {
		b, err := iconPNG(n)
		if err != nil {
			return "", err
		}
		if err := writeAtomic(shortcutPNG(home, n), b, 0o644); err != nil {
			return "", err
		}
	}
	if err := writeAtomic(svg, []byte(shortcutIcon), 0o644); err != nil {
		return "", err
	}
	if err := writeAtomic(d, []byte(desktopEntryExec(execLine, shortcutName, wmClassFor(defaultPageURL()))), 0o755); err != nil {
		return "", err
	}
	if p, err := exec.LookPath("update-desktop-database"); err == nil {
		_ = exec.Command(p, filepath.Dir(d)).Run()
	}
	return d, nil
}

func exeOnDisk(exe string) string {
	if p := strings.TrimSuffix(exe, " (deleted)"); p != exe {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	return exe
}

func installShortcut() (string, error) { return installShortcutWith("") }

const shortcutDeclinedFile = "shortcut-declined"

func defaultConfigPath(home string) string {
	return filepath.Join(home, ".config", "starlight-launcher", "config.json")
}

func installShortcutWith(configPath string) (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	if r, err := filepath.EvalSymlinks(exe); err == nil {
		exe = r
	}
	exe = exeOnDisk(exe)
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	line := execField(exe)
	if configPath != "" {
		if abs, err := filepath.Abs(configPath); err == nil {
			configPath = abs
		}
		if configPath != defaultConfigPath(home) {
			line += " --config " + execField(configPath)
		}
	}
	return writeShortcutFiles(home, line+" --open")
}

func firstStartShortcut(configPath string, window bool) (bool, error) {
	if !window || shortcutInstalled() {
		return false, nil
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(configPath), shortcutDeclinedFile)); err == nil {
		return false, nil
	}
	if _, err := installShortcutWith(configPath); err != nil {
		return false, err
	}
	return true, nil
}

func declineShortcut(configPath string) {
	dir := filepath.Dir(configPath)
	if os.MkdirAll(dir, 0o755) == nil {
		_ = os.WriteFile(filepath.Join(dir, shortcutDeclinedFile), []byte("the application-menu entry was taken out on the page; the launcher does not add it again by itself\n"), 0o644)
	}
}

func acceptShortcut(configPath string) {
	_ = os.Remove(filepath.Join(filepath.Dir(configPath), shortcutDeclinedFile))
}

func refreshShortcut() (bool, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return false, err
	}
	d, _ := shortcutFiles(home)
	b, err := os.ReadFile(d)
	if err != nil {
		return false, nil
	}
	text := "\n" + string(b)
	if !strings.Contains(text, "\nName=Starlight\n") {
		return false, nil
	}
	execLine := ""
	for _, l := range strings.Split(text, "\n") {
		if strings.HasPrefix(l, "Exec=") {
			execLine = strings.TrimPrefix(l, "Exec=")
			break
		}
	}
	if execLine == "" {
		return false, nil
	}
	if strings.Contains(text, "\nIcon="+shortcutName+"\n") && strings.Contains(text, "\nStartupWMClass="+wmClassFor(defaultPageURL())+"\n") {
		if _, err := os.Stat(shortcutPNG(home, iconSizes[len(iconSizes)-1])); err == nil {
			return false, nil
		}
	}
	if _, err := writeShortcutFiles(home, execLine); err != nil {
		return false, err
	}
	return true, nil
}

func removeShortcut() error {
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	d, svg := shortcutFiles(home)
	files := []string{d, svg}
	for _, n := range iconSizes {
		files = append(files, shortcutPNG(home, n))
	}
	var first error
	for _, f := range files {
		if err := os.Remove(f); err != nil && !errors.Is(err, os.ErrNotExist) && first == nil {
			first = err
		}
	}
	return first
}
