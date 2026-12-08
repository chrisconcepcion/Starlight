package main

import "path/filepath"

const oneProgramToken = "families=27b,flash"

func scopeCapsToFamily(c engineCaps, family string) engineCaps {
	switch family {
	case "27b":
		c.CAR, c.IdleLaneTTL, c.TensorSplit, c.LoopAdapter, c.Loop1Draft = false, false, false, false, false
		c.LacksRepetition = true
	case "flash":
		c.NoEmbedHost, c.LacksEmbedHost = false, true
		c.Stoch, c.QueueWait, c.ReasoningEffort = false, false, false
		c.D2OneLane, c.D2Pictures, c.D2PicsOneCard, c.PictureChats, c.CheckServes = false, false, false, false, false
	}
	return c
}

func scopedCaps(bin string, c engineCaps, t map[string]bool, ok bool) engineCaps {
	if !ok || !t[oneProgramToken] {
		return c
	}
	return scopeCapsToFamily(c, familyOfEngine(filepath.Base(bin)))
}
