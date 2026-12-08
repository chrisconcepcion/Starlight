package main

import (
	"crypto/subtle"
	"encoding/json"
	"net"
	"net/http"
	"regexp"
	"sort"
	"strings"
)

func (c Config) lanOn() bool { return c.LAN == nil || *c.LAN }

func isLoopbackHost(h string) bool {
	h = strings.Trim(h, "[]")
	if h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

func listenAddr(configListen, cliListen string) string {
	if cliListen != "" {
		return cliListen
	}
	host, port, err := net.SplitHostPort(configListen)
	if err != nil {
		return configListen
	}
	if isLoopbackHost(host) {
		return net.JoinHostPort("0.0.0.0", port)
	}
	return configListen
}

func isThisComputer(r *http.Request) bool {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	ip := net.ParseIP(strings.Trim(host, "[]"))
	return ip != nil && ip.IsLoopback()
}

func lanGate(cfg func() Config, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !isThisComputer(r) {
			if r.URL.Path == "/launcher" || strings.HasPrefix(r.URL.Path, "/launcher/") {
				http.Error(w, "The launcher's control page works on this computer only. Open it here at http://127.0.0.1:"+portOf(r.Host)+"/launcher/", http.StatusForbidden)
				return
			}
			if !cfg().lanOn() {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusForbidden)
				_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{
					"message": "This launcher is set to this computer only. On the launcher's page, tick \"Other computers on my network can use it\".",
					"type":    "lan_off", "code": "lan_off"}})
				return
			}
		}
		if key := cfg().Engine.APIKey; key != "" && !keyExempt(r) && !keyOK(r, key) {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("WWW-Authenticate", "Bearer")
			w.WriteHeader(http.StatusUnauthorized)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{
				"message": "missing or invalid API key",
				"type":    "invalid_request_error", "code": "invalid_api_key"}})
			return
		}
		next.ServeHTTP(w, r)
	})
}

var apiKeyRe = regexp.MustCompile(`^[A-Za-z0-9._~+/=:-]{1,200}$`)

func keyOK(r *http.Request, key string) bool {
	if k := r.Header.Get("x-api-key"); k != "" && subtle.ConstantTimeCompare([]byte(k), []byte(key)) == 1 {
		return true
	}
	if a := r.Header.Get("Authorization"); strings.HasPrefix(a, "Bearer ") && subtle.ConstantTimeCompare([]byte(a[len("Bearer "):]), []byte(key)) == 1 {
		return true
	}
	return false
}

func keyExempt(r *http.Request) bool {
	p := r.URL.Path
	return r.Method == http.MethodOptions || p == "/health" || p == "/launcher" || strings.HasPrefix(p, "/launcher/") || p == "/pi" || strings.HasPrefix(p, "/pi/")
}

func portOf(hostport string) string {
	if _, p, err := net.SplitHostPort(hostport); err == nil {
		return p
	}
	return "8190"
}

type lanAddr struct {
	IP    string `json:"ip"`
	Iface string `json:"iface"`
	Kind  string `json:"kind"`
	Base  string `json:"base,omitempty"`
}

type ifaceInfo struct {
	Name     string
	Up       bool
	Loopback bool
	IPs      []net.IP
}

var lanSkipPrefix = []string{"docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "lo"}

func lanAddrsFrom(ifs []ifaceInfo) []lanAddr {
	_, cgnat, _ := net.ParseCIDR("100.64.0.0/10")
	var lan, vpn []lanAddr
	for _, i := range ifs {
		if !i.Up || i.Loopback {
			continue
		}
		skip := false
		for _, p := range lanSkipPrefix {
			if strings.HasPrefix(i.Name, p) {
				skip = true
			}
		}
		if skip {
			continue
		}
		for _, ip := range i.IPs {
			v4 := ip.To4()
			if v4 == nil || v4.IsLoopback() || v4.IsLinkLocalUnicast() || v4.IsUnspecified() {
				continue
			}
			a := lanAddr{IP: v4.String(), Iface: i.Name, Kind: "lan"}
			if cgnat.Contains(v4) || strings.HasPrefix(i.Name, "tailscale") || strings.HasPrefix(i.Name, "wg") || strings.HasPrefix(i.Name, "tun") {
				a.Kind = "vpn"
				vpn = append(vpn, a)
			} else {
				lan = append(lan, a)
			}
		}
	}
	sort.SliceStable(lan, func(a, b int) bool { return lan[a].Iface < lan[b].Iface })
	return append(lan, vpn...)
}

func lanAddrs() []lanAddr {
	ifs, err := net.Interfaces()
	if err != nil {
		return nil
	}
	var out []ifaceInfo
	for _, i := range ifs {
		info := ifaceInfo{Name: i.Name, Up: i.Flags&net.FlagUp != 0, Loopback: i.Flags&net.FlagLoopback != 0}
		if as, err := i.Addrs(); err == nil {
			for _, a := range as {
				if n, ok := a.(*net.IPNet); ok {
					info.IPs = append(info.IPs, n.IP)
				}
			}
		}
		out = append(out, info)
	}
	return lanAddrsFrom(out)
}

func lanState(c Config, port string, addrs []lanAddr) map[string]any {
	list := make([]lanAddr, 0, len(addrs))
	for _, a := range addrs {
		a.Base = "http://" + net.JoinHostPort(a.IP, port) + "/v1"
		list = append(list, a)
	}
	return map[string]any{"on": c.lanOn(), "port": port, "addrs": list}
}
