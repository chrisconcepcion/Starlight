package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

type Profile struct {
	Name   string    `json:"name"`
	Saved  time.Time `json:"saved"`
	Engine EngineCfg `json:"engine"`
	Repair RepairCfg `json:"repair"`
}

var profileNameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9 _.\-+()]{0,39}$`)

type profileStore struct {
	mu   sync.Mutex
	path string
	list []Profile
}

func loadProfiles(path string) (*profileStore, error) {
	ps := &profileStore{path: path}
	if path == "" {
		return ps, nil
	}
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return ps, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(b, &ps.list); err != nil {
		return nil, fmt.Errorf("%s is not valid JSON: %w", path, err)
	}
	return ps, nil
}

func (ps *profileStore) flush() error {
	if ps.path == "" {
		return nil
	}
	b, err := json.MarshalIndent(ps.list, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(ps.path), 0o700); err != nil {
		return err
	}
	tmp := ps.path + ".tmp"
	if err := os.WriteFile(tmp, append(b, '\n'), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, ps.path)
}

func snapshot(name string, c Config) Profile {
	e := c.Engine
	e.Bin, e.BinPicked, e.APIKey, e.Port = "", "", "", 0
	e.Devices = append([]int{}, e.Devices...)
	e.ExtraArgs = append([]string{}, e.ExtraArgs...)
	r := c.Repair
	r.PenaltySteps = append([]float64{}, r.PenaltySteps...)
	return Profile{Name: name, Saved: time.Now().UTC().Truncate(time.Second), Engine: e, Repair: r}
}

func (p Profile) applyTo(c *Config) {
	keepBin, keepPicked, keepKey, keepPort, keepID := c.Engine.Bin, c.Engine.BinPicked, c.Engine.APIKey, c.Engine.Port, c.Engine.ModelID
	c.Engine = p.Engine
	c.Engine.Bin, c.Engine.BinPicked, c.Engine.APIKey, c.Engine.Port = keepBin, keepPicked, keepKey, keepPort
	if keepID != "" {
		c.Engine.ModelID = keepID
	}
	c.Engine.Devices = append([]int{}, p.Engine.Devices...)
	c.Engine.ExtraArgs = append([]string{}, p.Engine.ExtraArgs...)
	c.Repair = p.Repair
	c.Repair.PenaltySteps = append([]float64{}, p.Repair.PenaltySteps...)
}

func (ps *profileStore) save(name string, c Config) error {
	if !profileNameRe.MatchString(name) {
		return fmt.Errorf("a profile name is 1-40 letters, digits, spaces and _ . - + ( ), starting with a letter or digit")
	}
	ps.mu.Lock()
	defer ps.mu.Unlock()
	p := snapshot(name, c)
	for i := range ps.list {
		if strings.EqualFold(ps.list[i].Name, name) {
			ps.list[i] = p
			return ps.flush()
		}
	}
	if len(ps.list) >= 64 {
		return fmt.Errorf("64 profiles is the limit: delete one first")
	}
	ps.list = append(ps.list, p)
	return ps.flush()
}

func (ps *profileStore) get(name string) (Profile, bool) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	for _, p := range ps.list {
		if strings.EqualFold(p.Name, name) {
			return p, true
		}
	}
	return Profile{}, false
}

func (ps *profileStore) delete(name string) (bool, error) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	for i := range ps.list {
		if strings.EqualFold(ps.list[i].Name, name) {
			ps.list = append(ps.list[:i], ps.list[i+1:]...)
			return true, ps.flush()
		}
	}
	return false, nil
}

func (ps *profileStore) summaries() []obj {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	out := make([]obj, 0, len(ps.list))
	list := append([]Profile{}, ps.list...)
	sort.Slice(list, func(i, j int) bool { return strings.ToLower(list[i].Name) < strings.ToLower(list[j].Name) })
	for _, p := range list {
		cards := "default card"
		if len(p.Engine.Devices) > 0 {
			ids := make([]string, len(p.Engine.Devices))
			for i, d := range p.Engine.Devices {
				ids[i] = itoa(int64(d))
			}
			cards = "card " + strings.Join(ids, "+")
		}
		model := strings.TrimSuffix(strings.TrimSuffix(filepath.Base(p.Engine.Model), legacyModelExt), ".starlight")
		if model == "." || model == "" {
			model = "no model"
		}
		desc := fmt.Sprintf("%s · %s tokens · %s", model, withCommas(p.Engine.MaxContext), cards)
		if p.Engine.Spec != "" && p.Engine.Spec != "off" {
			desc += " · " + p.Engine.Spec
		}
		if p.Engine.PrefixReuse {
			desc += " · prefix cache"
		}
		if p.Engine.CAR != "" {
			desc += " · CAR " + p.Engine.CAR
		}
		if p.Engine.SpecKeep != "" {
			desc += " · confidence " + p.Engine.SpecKeep
		}
		if p.Engine.SpecKeepServe != "" && p.Engine.SpecKeepServe != "off" {
			desc += " · confidence " + p.Engine.SpecKeepServe
		}
		if p.Engine.DFlashKeep != "" && p.Engine.Spec == "dflash2" {
			desc += " · DFlash confidence " + p.Engine.DFlashKeep
		}
		if p.Engine.StochDraft != "" && p.Engine.Spec == "dflash2" {
			desc += " · stochastic drafting " + p.Engine.StochDraft
		}
		out = append(out, obj{"name": p.Name, "saved": p.Saved, "description": desc})
	}
	return out
}

func withCommas(n int) string {
	s := itoa(int64(n))
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}
