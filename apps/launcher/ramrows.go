package main

import (
	_ "embed"
	"encoding/json"
	"path/filepath"
	"strconv"
	"strings"
)

//go:embed ram_rows.json
var ramRowsJSON []byte

var ramRowsJSONHook func() []byte

func ramRowsBytes() []byte {
	if ramRowsJSONHook != nil {
		return ramRowsJSONHook()
	}
	return ramRowsJSON
}

type ramRow struct {
	Quant        string   `json:"quant"`
	Target       string   `json:"target"`
	RAMGiB       float64  `json:"ram_gib"`
	PinGiB       *float64 `json:"pin_gib"`
	LeaveGiB     float64  `json:"leave_gib"`
	ModelGiB     float64  `json:"model_gib"`
	ResidentGiB  float64  `json:"resident_gib"`
	AnonGiB      float64  `json:"anon_gib"`
	MinDiskClass string   `json:"min_disk_class"`
	Note         string   `json:"note"`
}

type ramTable struct {
	BoardRAMGiB map[string]float64 `json:"board_ram_gib"`
	Rows        []ramRow           `json:"rows"`
	Fallback    map[string]string  `json:"fallback"`
}

func ramRows() (ramTable, error) {
	var t ramTable
	if err := json.Unmarshal(ramRowsBytes(), &t); err != nil {
		return ramTable{}, err
	}
	return t, nil
}

func ramRowFor(target, model string) (ramRow, bool) {
	t, err := ramRows()
	if err != nil {
		return ramRow{}, false
	}
	name := strings.ToLower(filepath.Base(model))
	best, found := ramRow{}, false
	for _, r := range t.Rows {
		if r.Target != target || !strings.Contains(name, strings.ToLower(r.Quant)) {
			continue
		}
		if !found || len(r.Quant) > len(best.Quant) {
			best, found = r, true
		}
	}
	return best, found
}

func trimGiB(v float64) string { return strconv.FormatFloat(v, 'f', -1, 64) }

func declaredPinGiB(c EngineCfg) (string, bool) {
	r, ok := ramRowFor(targetOfBin(c.Bin), c.Model)
	if !ok {
		return "", false
	}
	if r.PinGiB == nil {
		return "0", true
	}
	return trimGiB(*r.PinGiB), true
}

func declaredCeiling(c EngineCfg) string {
	r, ok := ramRowFor(targetOfBin(c.Bin), c.Model)
	if !ok {
		return ""
	}
	return trimGiB(r.RAMGiB)
}
