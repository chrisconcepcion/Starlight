package main

import (
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	osuser "os/user"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type reqCheck struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Status string `json:"status"`
	Detail string `json:"detail"`
	Fix    string `json:"fix,omitempty"`
	Cmd    string `json:"cmd,omitempty"`
	CanFix bool   `json:"can_fix,omitempty"`
}

type reqEnv struct {
	root     string
	cfg      Config
	cfgDir   string
	gpus     []GPU
	nModels  int
	engines  []EngineFile
	run      cmdRunner
	listLibs func(bin string, env []string) ([]byte, error)
	freeGB   func(dir string) float64
	environ  []string
}

func newReqEnv(c Config, cfgDir string, gpus []GPU, nModels int, engines []EngineFile) reqEnv {
	return reqEnv{root: "/", cfg: c, cfgDir: cfgDir, gpus: gpus, nModels: nModels, engines: engines, run: runCmd, listLibs: listLibsHere, freeGB: freeGB, environ: os.Environ()}
}

func pciVendors(root string) map[string]int {
	out := map[string]int{}
	devs, _ := filepath.Glob(filepath.Join(root, "sys/bus/pci/devices/*"))
	for _, d := range devs {
		if !strings.HasPrefix(readTrim(filepath.Join(d, "class")), "0x03") {
			continue
		}
		switch readTrim(filepath.Join(d, "vendor")) {
		case "0x10de":
			out["nvidia"]++
		case "0x1002":
			out["amd"]++
		}
	}
	return out
}

func gpuNames(gs []GPU, vendor string) string {
	var n []string
	for _, g := range gs {
		if g.Vendor == vendor {
			n = append(n, g.Name)
		}
	}
	return strings.Join(n, ", ")
}

var dottedRe = regexp.MustCompile(`\d+\.\d+(\.\d+)?`)

func canUse(p string) bool { return syscall.Access(p, 6) == nil }

func gpuChecks(e reqEnv) []reqCheck {
	v := pciVendors(e.root)
	var out []reqCheck
	if v["nvidia"] > 0 {
		c := reqCheck{ID: "gpu_nvidia", Title: "NVIDIA driver"}
		ver := readTrim(filepath.Join(e.root, "proc/driver/nvidia/version"))
		hasLib := haveLibrary(e.root, "libcuda.so.1", e.run)
		switch {
		case ver == "":
			c.Status, c.Detail = "fail", "An NVIDIA card is here but its driver is not loaded."
			c.Fix, c.Cmd = "Install the NVIDIA driver, then restart the computer.  On Ubuntu:", "sudo ubuntu-drivers install"
		case !hasLib:
			c.Status, c.Detail = "fail", "The NVIDIA driver is loaded but its library (libcuda.so.1) is not installed."
			c.Fix = "Install the driver's full package (not the headless / server-only one), then restart the computer."
		default:
			c.Status = "ok"
			c.Detail = "Driver " + dottedRe.FindString(ver)
			if n := gpuNames(e.gpus, "nvidia"); n != "" {
				c.Detail += ": " + n
			}
		}
		out = append(out, c)
	}
	if v["amd"] > 0 {
		c := reqCheck{ID: "gpu_amd", Title: "AMD compute driver"}
		kfd := filepath.Join(e.root, "dev/kfd")
		render, _ := filepath.Glob(filepath.Join(e.root, "dev/dri/renderD*"))
		usable := false
		for _, r := range render {
			usable = usable || canUse(r)
		}
		switch {
		case !fileExists(kfd):
			c.Status, c.Detail = "fail", "An AMD card is here but the compute driver is not active (/dev/kfd is missing)."
			c.Fix = "Install the AMD GPU driver (amdgpu, with its compute part) and restart the computer.  The libraries come with Starlight; only the driver is the machine's."
		case !canUse(kfd) || !usable:
			c.ID = "gpu_access"
			c.Status, c.Detail = "fail", "The driver is there but this account may not use the card (/dev/kfd and the render devices)."
			c.Fix, c.Cmd, c.CanFix = "Add your account to the render and video groups, then log out and back in.  The button does it (the system asks for your password).", "sudo usermod -aG render,video $USER", true
		default:
			c.Status = "ok"
			c.Detail = "Compute driver active"
			if n := gpuNames(e.gpus, "amd"); n != "" {
				c.Detail += ": " + n
			}
		}
		out = append(out, c)
	}
	if len(out) == 0 {
		out = append(out, reqCheck{ID: "gpu_none", Title: "Graphics card", Status: "fail", Detail: "No NVIDIA or AMD graphics card found on this machine.",
			Fix: "The engine needs an NVIDIA or an AMD card of the kinds in the supported list."})
	}
	return out
}

func fileExists(p string) bool { _, err := os.Stat(p); return err == nil }

func glibcNeeded(bin string) string {
	f, err := elf.Open(bin)
	if err != nil {
		return ""
	}
	defer f.Close()
	syms, err := f.ImportedSymbols()
	if err != nil {
		return ""
	}
	best := ""
	for _, s := range syms {
		if v, ok := strings.CutPrefix(s.Version, "GLIBC_"); ok && verCmp(v, best) > 0 {
			best = v
		}
	}
	return best
}

func verCmp(a, b string) int {
	pa, pb := strings.Split(a, "."), strings.Split(b, ".")
	for i := 0; i < len(pa) || i < len(pb); i++ {
		var x, y int
		if i < len(pa) {
			x, _ = strconv.Atoi(pa[i])
		}
		if i < len(pb) {
			y, _ = strconv.Atoi(pb[i])
		}
		if x != y {
			if x < y {
				return -1
			}
			return 1
		}
	}
	return 0
}

func listLibsHere(bin string, env []string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	var cmd *exec.Cmd
	if fileExists("/lib64/ld-linux-x86-64.so.2") {
		cmd = exec.CommandContext(ctx, "/lib64/ld-linux-x86-64.so.2", "--list", bin)
	} else {
		cmd = exec.CommandContext(ctx, "ldd", bin)
	}
	cmd.Env = env
	return cmd.CombinedOutput()
}

var (
	libFoundRe   = regexp.MustCompile(`^\s*(\S+) => (\S+) \(0x`)
	libMissingRe = regexp.MustCompile(`^\s*(\S+) => not found\s*$`)
)

func haveLibrary(root, soname string, run cmdRunner) bool {
	for _, ld := range []string{"ldconfig", "/sbin/ldconfig", "/usr/sbin/ldconfig"} {
		if o, err := run(ld, "-p"); err == nil {
			return strings.Contains(string(o), soname)
		}
	}
	for _, d := range []string{"usr/lib/x86_64-linux-gnu", "lib/x86_64-linux-gnu", "usr/lib64", "lib64", "usr/lib", "lib"} {
		if fileExists(filepath.Join(root, d, soname)) {
			return true
		}
	}
	return false
}

func freeGB(dir string) float64 {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return -1
	}
	return float64(st.Bavail) * float64(st.Bsize) / (1 << 30)
}

func engineChecks(e reqEnv) []reqCheck {
	bin := e.cfg.Engine.Bin
	if bin == "" {
		if len(e.engines) == 0 {
			return []reqCheck{{ID: "engine", Title: "Engine program", Status: "fail", Detail: "No engine program found.",
				Fix: "Put the starlight_serve... or flash_next_gen... program next to the launcher (or in ~/artifacts_bin), or pick it under Start the model (Advanced: Engine program)."}}
		}
		makers := map[string]bool{}
		for _, g := range e.gpus {
			makers[g.Vendor] = true
		}
		if len(makers) == 1 {
			fits := false
			for _, p := range e.engines {
				fits = fits || makers[p.Vendor]
			}
			if !fits {
				return []reqCheck{{ID: "engine", Title: "Engine program", Status: "fail", Detail: fmt.Sprintf("%d engine program(s) found, none built for the cards of this machine.", len(e.engines)),
					Fix: "Programs are built for NVIDIA or for AMD cards.  Put the one for your cards next to the launcher."}}
			}
		}
		return []reqCheck{{ID: "engine", Title: "Engine program", Status: "warn", Detail: fmt.Sprintf("%d engine program(s) found, none chosen yet.", len(e.engines)),
			Fix: "Tick the card the model runs on under Start the model: that chooses the latest engine program for its maker (with cards of two makers the launcher does not guess)."}}
	}
	name := filepath.Base(bin)
	if fi, err := os.Stat(bin); err != nil || fi.IsDir() || fi.Mode()&0o111 == 0 {
		return []reqCheck{{ID: "engine", Title: "Engine program", Status: "fail", Detail: name + " is missing or cannot be run.",
			Fix: "Pick another program under Start the model (Advanced: Engine program), or copy the program here again (and make it executable)."}}
	}
	out := []reqCheck{{ID: "engine", Title: "Engine program", Status: "ok", Detail: name}}

	env := append(append([]string{}, e.environ...), libPathEnv(bin, e.environ)...)
	lc := reqCheck{ID: "libs", Title: "Libraries of the engine program"}
	raw, err := e.listLibs(bin, env)
	var missing []string
	total, own := 0, 0
	dirs := libDirs(bin)
	for _, ln := range strings.Split(string(raw), "\n") {
		if m := libMissingRe.FindStringSubmatch(ln); m != nil {
			missing = append(missing, m[1])
			continue
		}
		m := libFoundRe.FindStringSubmatch(ln)
		if m == nil {
			continue
		}
		total++
		for _, d := range dirs {
			if strings.HasPrefix(m[2], d+string(filepath.Separator)) {
				own++
				break
			}
		}
	}
	switch {
	case len(missing) > 0:
		lc.Status = "fail"
		shown := missing
		if len(shown) > 6 {
			shown = append(append([]string{}, shown[:6]...), fmt.Sprintf("and %d more", len(missing)-6))
		}
		lc.Detail = "Not found: " + strings.Join(shown, ", ")
		if len(dirs) > 0 {
			lc.Fix = "The folder next to the program (" + name + ".libs) is incomplete.  Copy the whole Starlight folder again from where it came from."
		} else {
			lc.Fix = "This program came without its library folder (" + name + ".libs).  Copy the whole Starlight folder, not the program alone.  (Libraries that belong to the driver, such as libcuda.so.1, come with the GPU driver.)"
		}
	case total == 0 && err != nil:
		lc.Status, lc.Detail = "warn", "Could not check: "+err.Error()
	default:
		lc.Status = "ok"
		lc.Detail = fmt.Sprintf("All %d found", total)
		if own > 0 {
			lc.Detail += fmt.Sprintf(" (%d of them from %s.libs next to the program)", own, name)
		}
	}
	out = append(out, lc)

	need := glibcNeeded(bin)
	if mb, err := os.ReadFile(filepath.Join(filepath.Dir(bin), "lib_manifest.json")); err == nil {
		var m struct {
			Needs string `json:"needs_glibc"`
		}
		if json.Unmarshal(mb, &m) == nil && verCmp(m.Needs, need) > 0 {
			need = m.Needs
		}
	}
	gc := reqCheck{ID: "glibc", Title: "C library"}
	have := ""
	if o, err := e.run("getconf", "GNU_LIBC_VERSION"); err == nil {
		have = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(string(o)), "glibc"))
	}
	switch {
	case need == "" || have == "":
		gc.Status, gc.Detail = "ok", "not checked (the program asks for no particular version, or this system does not say)"
	case verCmp(have, need) < 0:
		gc.Status, gc.Detail = "fail", "This machine has glibc "+have+"; the program needs "+need+" or newer."
		gc.Fix = "Use a newer system (Ubuntu 24.04 or newer has it)."
	default:
		gc.Status, gc.Detail = "ok", "glibc "+have+" (the program needs "+need+")"
	}
	return append(out, gc)
}

func runRequirements(e reqEnv) []reqCheck {
	out := gpuChecks(e)
	out = append(out, engineChecks(e)...)
	m := reqCheck{ID: "models", Title: "Model files"}
	if e.nModels > 0 {
		m.Status, m.Detail = "ok", fmt.Sprintf("%d supported model file(s) in your model folders", e.nModels)
	} else {
		m.Status, m.Detail = "warn", "No supported model file found in your model folders."
		m.Fix = "Add the folder that holds them: Model and context, Model folders."
	}
	out = append(out, m)
	d := reqCheck{ID: "disk", Title: "Disk space"}
	switch gb := e.freeGB(e.cfgDir); {
	case gb < 0:
		d.Status, d.Detail = "ok", "not checked"
	case gb < 1:
		d.Status, d.Detail, d.Fix = "fail", fmt.Sprintf("Only %.1f GB free where the launcher keeps its logs and benchmark files.", gb), "Free some space on that disk."
	case gb < 5:
		d.Status, d.Detail, d.Fix = "warn", fmt.Sprintf("%.1f GB free where the launcher keeps its logs and benchmark files.", gb), "Free some space on that disk."
	default:
		d.Status, d.Detail = "ok", fmt.Sprintf("%.0f GB free for logs and benchmark files", gb)
	}
	return append(out, d)
}

func reqSummary(cs []reqCheck) (status, text string) {
	fails, warns := 0, 0
	for _, c := range cs {
		switch c.Status {
		case "fail":
			fails++
		case "warn":
			warns++
		}
	}
	switch {
	case fails > 0:
		return "fail", fmt.Sprintf("%d thing(s) to fix before the engine can start", fails)
	case warns > 0:
		return "warn", fmt.Sprintf("Ready, %d thing(s) worth a look", warns)
	}
	return "ok", "Everything the engine needs is here"
}

func fixGPUAccess(run cmdRunner, who string) (string, error) {
	if !regexp.MustCompile(`^[a-z_][a-z0-9_-]{0,31}$`).MatchString(who) {
		return "", fmt.Errorf("the account name %q is not one this can change", who)
	}
	if _, err := exec.LookPath("pkexec"); err != nil {
		return "", errors.New("this system has no pkexec (the password window); run this in a terminal instead: sudo usermod -aG render,video " + who)
	}
	if out, err := run("pkexec", "usermod", "-aG", "render,video", who); err != nil {
		msg := strings.TrimSpace(string(out))
		if msg == "" {
			msg = err.Error()
		}
		return "", errors.New(msg)
	}
	return "Done: " + who + " is in the render and video groups.  Log out and back in (or restart) for it to take effect.", nil
}

func (u *UI) requirements(w http.ResponseWriter, r *http.Request) {
	c := u.st.get()
	models, _ := scanModelsHidden(c.ModelDirs, u.idx, c.Engine.Model)
	dir := "."
	if u.st.path != "" {
		dir = filepath.Dir(u.st.path)
	}
	cs := runRequirements(newReqEnv(c, dir, u.gpus.get(), len(models), u.engs.get(engineDirs(c))))
	st, text := reqSummary(cs)
	jsonOut(w, obj{"checks": cs, "status": st, "summary": text, "shortcut": shortcutInstalled()})
}

func (u *UI) fix(w http.ResponseWriter, r *http.Request) {
	var p struct {
		ID string `json:"id"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&p); err != nil {
		writeErr(w, http.StatusBadRequest, "bad request", "request")
		return
	}
	if p.ID != "gpu_access" {
		writeErr(w, http.StatusBadRequest, "there is nothing the page can do for "+p.ID, "fix")
		return
	}
	me, err := osuser.Current()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "fix")
		return
	}
	msg, err := fixGPUAccess(runLong, me.Username)
	if err != nil {
		writeErr(w, http.StatusBadGateway, err.Error(), "fix")
		return
	}
	jsonOut(w, obj{"ok": true, "message": msg})
}

func runLong(name string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	return exec.CommandContext(ctx, name, args...).CombinedOutput()
}
