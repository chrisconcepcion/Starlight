package main

import (
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

var appBrowsers = []string{"google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "brave-browser", "microsoft-edge", "vivaldi", "opera"}

func isTerminal(f *os.File) bool {
	var t syscall.Termios
	_, _, e := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), syscall.TCGETS, uintptr(unsafe.Pointer(&t)))
	return e == 0
}

func haveScreen() bool { return os.Getenv("DISPLAY") != "" || os.Getenv("WAYLAND_DISPLAY") != "" }

func pageURL(addr string) string {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return "http://" + addr + "/launcher/"
	}
	if host == "" || host == "0.0.0.0" || host == "::" || host == "[::]" {
		host = "127.0.0.1"
	}
	return "http://" + net.JoinHostPort(host, port) + "/launcher/"
}

func windowCommand(url string, lookPath func(string) (string, error)) (args []string, how string) {
	for _, b := range appBrowsers {
		if p, err := lookPath(b); err == nil {
			return []string{p, "--app=" + url}, "app window"
		}
	}
	if p, err := lookPath("xdg-open"); err == nil {
		return []string{p, url}, "browser"
	}
	return nil, ""
}

var systemBrowserDirs = []string{"/usr/local/bin", "/usr/bin", "/snap/bin", "/opt/google/chrome", "/opt/brave.com/brave", "/opt/microsoft/msedge", "/opt/vivaldi", "/opt/opera"}

func browserDirs(home string) []string {
	dirs := append([]string{}, systemBrowserDirs...)
	if home != "" {
		dirs = append(dirs, filepath.Join(home, ".local", "bin"), filepath.Join(home, "bin"), filepath.Join(home, "local", "chrome", "opt", "google", "chrome"))
	}
	return dirs
}

func lookBrowser(name string) (string, error) {
	if p, err := exec.LookPath(name); err == nil {
		return p, nil
	}
	home, _ := os.UserHomeDir()
	for _, d := range browserDirs(home) {
		p := filepath.Join(d, name)
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() && fi.Mode()&0o111 != 0 {
			return p, nil
		}
	}
	return "", exec.ErrNotFound
}

func openWindow(url string) (string, error) {
	if !haveScreen() {
		return "", errors.New("this session has no screen (DISPLAY and WAYLAND_DISPLAY are not set)")
	}
	args, how := windowCommand(url, lookBrowser)
	if args == nil {
		return "", errors.New("no browser found (chromium, chrome, firefox ...); open " + url + " yourself")
	}
	cmd := exec.Command(args[0], args[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		return "", err
	}
	_ = cmd.Process.Release()
	return how, nil
}

func sameLauncher(addr string) bool {
	resp, err := (&http.Client{Timeout: 2 * time.Second}).Get(pageURL(addr) + "api/ping")
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	var s map[string]any
	if resp.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(resp.Body, 1<<16)).Decode(&s) != nil {
		return false
	}
	return s["launcher"] == "starlight-launcher"
}

func olderLauncher(addr string) bool {
	resp, err := (&http.Client{Timeout: 2 * time.Second}).Get(pageURL(addr))
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<16))
	return resp.StatusCode == http.StatusOK && strings.Contains(strings.ToLower(string(b)), "<title>starlight launcher</title>")
}

func tell(title, body string) {
	if !haveScreen() {
		return
	}
	p, err := exec.LookPath("notify-send")
	if err != nil {
		return
	}
	cmd := exec.Command(p, "--app-name=Starlight", title, body)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if cmd.Start() == nil {
		_ = cmd.Process.Release()
	}
}
