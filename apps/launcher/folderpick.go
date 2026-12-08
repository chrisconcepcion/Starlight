package main

import (
	"context"
	"errors"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"time"
)

func pickerCommand(lookPath func(string) (string, error), start string) []string {
	const title = "Choose the folder that holds your model files"
	if p, err := lookPath("zenity"); err == nil {
		args := []string{p, "--file-selection", "--directory", "--title=" + title}
		if start != "" {
			args = append(args, "--filename="+strings.TrimSuffix(start, "/")+"/")
		}
		return args
	}
	if p, err := lookPath("kdialog"); err == nil {
		if start == "" {
			start = "."
		}
		return []string{p, "--getexistingdirectory", start, "--title", title}
	}
	return nil
}

func canPickFolder() bool { return haveScreen() && pickerCommand(exec.LookPath, "") != nil }

func pickFolderHere(start string) (string, error) {
	args := pickerCommand(exec.LookPath, start)
	if args == nil {
		return "", errors.New("this machine has no folder window (zenity or kdialog); type the folder instead")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	out, err := exec.CommandContext(ctx, args[0], args[1:]...).Output()
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) && ee.ExitCode() == 1 {
			return "", nil
		}
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

func (u *UI) pickFolder(w http.ResponseWriter, r *http.Request) {
	if !haveScreen() {
		writeErr(w, http.StatusConflict, "this session has no screen to show a folder window on; type the folder instead", "pick")
		return
	}
	start := ""
	if d := u.st.get().ModelDirs; len(d) > 0 {
		start = d[len(d)-1]
	}
	if home, err := os.UserHomeDir(); err == nil && (start == "" || !fileExists(start)) {
		start = home
	}
	p, err := pickFolderHere(start)
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error(), "pick")
		return
	}
	jsonOut(w, obj{"path": p, "cancelled": p == ""})
}
