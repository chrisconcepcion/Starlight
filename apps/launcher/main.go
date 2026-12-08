package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
)

func setupLog(dir string) {
	_ = os.MkdirAll(dir, 0o755)
	p := filepath.Join(dir, "launcher.log")
	if fi, err := os.Stat(p); err == nil && fi.Size() > 2<<20 {
		_ = os.Rename(p, p+".old")
	}
	if f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err == nil {
		log.SetOutput(io.MultiWriter(os.Stderr, f))
	}
}

func routes(ui *UI, px *Proxy) *http.ServeMux {
	mux := http.NewServeMux()
	mux.Handle("/launcher/", ui)
	mux.Handle("/pi/", ui)
	mux.Handle("/", px)
	return mux
}

func main() {
	var (
		cfgPath  = flag.String("config", "", "config file (default ~/.config/starlight-launcher/config.json)")
		listen   = flag.String("listen", "", "address for the proxy and the web page (default from the config, 127.0.0.1:8190)")
		upstream = flag.String("upstream", "", "proxy only: forward to this engine URL and do not manage an engine")
		noRepair = flag.Bool("no-repair", false, "pass everything through untouched")
		expose   = flag.Bool("expose", false, "other computers on the network may use the proxy (this is the default; the page has a checkbox for it; the control page is always this computer only)")
		open     = flag.Bool("open", false, "open the page in a window of its own (done by itself when there is no terminal)")
		noOpen   = flag.Bool("no-open", false, "do not open a window")
		addMenu  = flag.Bool("install-shortcut", false, "add Starlight to the application menu, then exit")
		delMenu  = flag.Bool("remove-shortcut", false, "remove the application-menu entry, then exit")
		kfdProbe = flag.Bool("kfd-probe", false, "(internal) open /dev/kfd once and exit: 0 it opens (or is absent), 3 the driver answers EINVAL, 4 another error; the launcher starts a short-lived copy of itself for this and never opens the device itself")
		listOff  = flag.Bool("list-offer", false, "print every start the page offers (file, cards, speed, drafter, cache type, chats at once) with the window the page suggests and the measured row it comes from, as JSON, then exit; engine program folders may follow")
		listEng  = flag.Bool("list-engines", false, "print the engine programs found in the folders named after the flags (default: the usual ones) as JSON, the latest of each maker and family marked, then exit")
	)
	flag.Parse()
	if *kfdProbe {
		os.Exit(kfdProbeMain())
	}
	if *listOff {
		if err := listOffer(flag.Args()); err != nil {
			log.Print(err)
		}
		return
	}
	if *listEng {
		dirs := flag.Args()
		if len(dirs) == 0 {
			dirs = engineDirs(Config{})
		}
		b, _ := json.MarshalIndent(scanEngines(dirs, engineVendor), "", " ")
		fmt.Println(string(b))
		return
	}
	if *addMenu || *delMenu {
		var err error
		if *addMenu {
			var p string
			if p, err = installShortcutWith(*cfgPath); err == nil {
				fmt.Println("added to the application menu:", p)
				if *cfgPath != "" {
					acceptShortcut(*cfgPath)
				}
			}
		} else if err = removeShortcut(); err == nil {
			fmt.Println("removed from the application menu")
		}
		if err != nil {
			log.Fatal(err)
		}
		return
	}

	path := *cfgPath
	if path == "" {
		home, _ := os.UserHomeDir()
		path = filepath.Join(home, ".config", "starlight-launcher", "config.json")
		migrateLegacyConfig(home, path)
	}
	setupLog(filepath.Dir(path))
	if did, err := refreshShortcut(); err != nil {
		log.Printf("application-menu entry: %v", err)
	} else if did {
		log.Print("application-menu entry: brought up to date (the window class and the icon in every size), so the dock shows a sharp icon")
	}
	scanCacheAt(filepath.Join(filepath.Dir(path), "engine_scan.json"))
	st, err := loadStore(path)
	if err != nil {
		log.Fatalf("config %s: %v", path, err)
	}
	ownList := filepath.Join(filepath.Dir(path), "supported.json")
	if err := supportedCatalog.loadFile(ownList); err != nil {
		log.Fatalf("%s: %v", ownList, err)
	}
	cfg := st.get()
	if *listen != "" {
		cfg.Listen = *listen
	}
	if *expose {
		on := true
		cfg.LAN = &on
	}
	if *noRepair {
		cfg.Repair.Enabled = false
	}
	addr := listenAddr(cfg.Listen, *listen)
	wantWindow := *open || (!*noOpen && !isTerminal(os.Stdout) && !isTerminal(os.Stderr))
	if did, err := firstStartShortcut(path, wantWindow); err != nil {
		log.Printf("application-menu entry: %v", err)
	} else if did {
		log.Print("application-menu entry: added at the first start with a window (the page's button takes it out, and it then stays out)")
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		if sameLauncher(addr) || olderLauncher(addr) {
			l2, outcome := takeOver(addr, 25*time.Second)
			if outcome == "replaced" {
				log.Printf("a launcher of an older build was running and idle on %s: it was asked to quit and this build (%s) took its place", addr, buildID())
				ln, err = l2, nil
			} else {
				page := pageURL(addr)
				log.Printf("the launcher is already running: %s", page)
				switch outcome {
				case "busy":
					log.Printf("it is another build than this one (%s) and it is working (an engine is loaded or a benchmark is running), so it was left alone: quit it on its page, then start the launcher again", buildID())
					tell("A newer Starlight launcher is installed", "The one that runs is working. Quit it on its page, then start Starlight again.")
				case "stuck":
					log.Printf("it is another build than this one (%s), it was asked to quit and still holds %s", buildID(), addr)
					tell("A newer Starlight launcher is installed", "The one that runs did not quit. Quit it on its page, then start Starlight again.")
				}
				if wantWindow {
					if how, werr := openWindow(page); werr != nil {
						log.Printf("could not open it: %v", werr)
						tell("Starlight launcher is already running", "Open "+page+" in a browser.")
					} else {
						log.Printf("opened it (%s)", how)
					}
				}
				return
			}
		}
		if err != nil {
			log.Fatalf("%s: %v (another program holds this address; pick another with --listen)", addr, err)
		}
	}
	go buildID()
	if cfg.Engine.Bin == "" && *upstream == "" {
		if b := pickEngine(scanEngines(engineDirs(cfg), engineVendor), detectGPUsHere(runCmd)); b != "" {
			cfg.Engine.Bin = b
			log.Printf("engine program: %s (the newest one found for the cards in this machine; change it on the page)", b)
		}
	}
	swapped := ""
	if *upstream == "" && cfg.Engine.Bin != "" {
		if note := cfg.Engine.followLatestNote(scanEngines(engineDirs(cfg), engineVendor)); note != "" {
			swapped = note
			log.Print("engine program: " + note)
		}
	}
	if cfg.Engine.Bin != "" && cfg.Engine.Model != "" && *upstream == "" {
		if m := currentModel(newMD5Index(filepath.Dir(path)), cfg.Engine.Model); m != nil && len(missingFormats(cfg.Engine.Bin, m.Needs)) > 0 {
			was := cfg.Engine.Bin
			if cfg.Engine.fitEngine(m, scanEngines(engineDirs(cfg), engineVendor)) {
				note := fmt.Sprintf("Changed at start: %s was built without %s and cannot open %s, so the latest program that can is used: %s.", engineLabel(filepath.Base(was)), strings.Join(missingFormats(was, m.Needs), ", "), m.Title, engineLabel(filepath.Base(cfg.Engine.Bin)))
				log.Print("engine program: " + note)
				swapped = strings.TrimSpace(swapped + " " + note)
			}
		}
	}
	if *upstream == "" {
		if healed := cfg.Engine.healModel(cfg.ModelDirs, newMD5Index(filepath.Dir(path))); healed != "" {
			log.Print(healed)
			swapped = strings.TrimSpace(swapped + " " + healed)
		}
		if note := cfg.Engine.healSpec(currentModel(newMD5Index(filepath.Dir(path)), cfg.Engine.Model)); note != "" {
			log.Print(note)
			swapped = strings.TrimSpace(swapped + " " + note)
		}
		if was := cfg.Engine.Bin; was != "" {
			if cfg.Engine.fitLane(currentModel(newMD5Index(filepath.Dir(path)), cfg.Engine.Model), scanEngines(engineDirs(cfg), engineVendor)) {
				note := fmt.Sprintf("Changed at start: %s starts DFlash on two cards with two lanes for one chat and pays for the second, so the latest program that runs one lane is used: %s.", engineLabel(filepath.Base(was)), engineLabel(filepath.Base(cfg.Engine.Bin)))
				log.Print("engine program: " + note)
				swapped = strings.TrimSpace(swapped + " " + note)
			}
		}
	}
	_ = st.set(cfg)
	go scanEngines(engineDirs(cfg), engineVendor)

	logger := newEventLog(cfg.LogDir)
	stats := newStats(logger.write)
	stats.fails = newFailLog(logger.dir)
	stats.taints = newTaintBook(logger.dir)
	stats.taints.fromFailures(stats.fails.snapshot())
	stats.reqs = newReqTail(logger.dir)
	eng := newEngine(st, logger)
	up := *upstream
	if up == "" {
		up = fmt.Sprintf("http://127.0.0.1:%d", cfg.Engine.Port)
	}
	px, err := newProxy(up, st.get, stats)
	if err != nil {
		log.Fatal(err)
	}
	px.fixed = *upstream != ""
	ui := newUI(st, eng, stats, px)
	ui.note = swapped

	srv := &http.Server{Addr: addr, Handler: lanGate(st.get, routes(ui, px)), ReadHeaderTimeout: 20 * time.Second}
	var once sync.Once
	shutdown := func() {
		once.Do(func() {
			log.Println("shutting down: stopping the engine this launcher started (nothing else)")
			ui.Close()
			eng.Stop()
			_ = srv.Close()
		})
	}
	ui.onQuit = shutdown
	if wantWindow {
		ui.watch = newWatch(eng.Busy,
			func() {
				log.Println("the window was closed and nothing is running: the launcher ends")
				shutdown()
			},
			func() {
				log.Println("the window was closed; the engine is still running, so the launcher stays")
				tell("Starlight is still running", "The model stays loaded for your tools. Start Starlight again to see it or to stop it.")
			})
		go func() {
			for range time.Tick(2 * time.Second) {
				ui.watch.tick()
			}
		}()
	}
	go func() {
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
		<-sig
		shutdown()
	}()
	page := pageURL(addr)
	log.Printf("starlight-launcher on %s  (proxy for the engine at %s; repairs %v)", page, up, cfg.Repair.Enabled)
	if h, _, _ := net.SplitHostPort(addr); !isLoopbackHost(h) {
		for _, a := range lanAddrs() {
			log.Printf("other computers on the network %s use the proxy at http://%s/v1  (the page's checkbox \"Other computers on my network can use it\" is %s)", map[bool]string{true: "can", false: "cannot"}[cfg.lanOn()], net.JoinHostPort(a.IP, portOf(addr)), map[bool]string{true: "ticked", false: "not ticked"}[cfg.lanOn()])
		}
	}
	if wantWindow {
		go func() {
			if how, err := openWindow(page); err != nil {
				log.Printf("could not open the page by itself: %v", err)
				ui.watch.disable()
				tell("Starlight launcher is running", "Open "+page+" in a browser.")
			} else {
				log.Printf("opened the page (%s)", how)
			}
		}()
	} else if isTerminal(os.Stdout) {
		fmt.Printf("\nOpen %s in a browser (or start with --open to get a window of its own).  Ctrl+C stops the launcher.\n\n", page)
	}
	if err := srv.Serve(ln); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}
