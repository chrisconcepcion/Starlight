package main

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
)

var diskPartSuffix = regexp.MustCompile(`^(nvme[0-9]+n[0-9]+)p[0-9]+$|^(sd[a-z]+)[0-9]+$`)

func wholeDisk(name string) string {
	if m := diskPartSuffix.FindStringSubmatch(name); m != nil {
		if m[1] != "" {
			return m[1]
		}
		return m[2]
	}
	return name
}

func mdLevel(mdstat, name string) string {
	for _, line := range strings.Split(mdstat, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, name+" :") {
			continue
		}
		for _, w := range strings.Fields(line) {
			if strings.HasPrefix(w, "raid") {
				return w
			}
		}
	}
	return "md"
}

func diskClassOfSysfs(sysRoot, dev, mdstat string) (string, string) {
	target, err := filepath.EvalSymlinks(filepath.Join(sysRoot, "dev/block", dev))
	if err != nil {
		return "", "unknown"
	}
	name := wholeDisk(filepath.Base(target))
	switch {
	case strings.HasPrefix(name, "md"):
		return name, mdLevel(mdstat, name)
	case strings.HasPrefix(name, "nvme"):
		return name, "nvme"
	}
	host, err := filepath.EvalSymlinks(filepath.Join(sysRoot, "class/block", name, "device"))
	if err != nil {
		return name, "unknown"
	}
	switch {
	case strings.Contains(host, "/usb"):
		return name, "usb"
	case strings.Contains(host, "/ata"):
		return name, "sata"
	}
	return name, "unknown"
}

func diskClassRank(class string) int {
	switch class {
	case "nvme":
		return 4
	case "raid0", "raid1", "raid5", "raid10", "md":
		return 3
	case "sata":
		return 2
	case "usb":
		return 1
	default:
		return 0
	}
}

func diskPlacementWords(require, device, class string) string {
	if require == "" {
		return fmt.Sprintf(" The model file sits on %s, which the kernel reports as %s.", device, class)
	}
	if diskClassRank(class) >= diskClassRank(require) && class != "unknown" {
		return fmt.Sprintf(" The model file sits on %s, which the kernel reports as %s: that meets the row's requirement of at least %s.", device, class, require)
	}
	return fmt.Sprintf(" The model file sits on %s, which the kernel reports as %s, so the row's requirement of at least %s is not met; the launcher records it and starts anyway.", device, class, require)
}
