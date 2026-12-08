package main

type loopParams struct {
	RunThreshold     int
	PeriodMinChars   int
	PeriodMinRepeats int
	MaxPeriod        int
}

func defaultLoopParams() loopParams {
	return loopParams{RunThreshold: 1024, PeriodMinChars: 600, PeriodMinRepeats: 6, MaxPeriod: 400}
}

func (p loopParams) norm() loopParams {
	d := defaultLoopParams()
	if p.RunThreshold <= 0 {
		p.RunThreshold = d.RunThreshold
	}
	if p.PeriodMinChars <= 0 {
		p.PeriodMinChars = d.PeriodMinChars
	}
	if p.PeriodMinRepeats <= 0 {
		p.PeriodMinRepeats = d.PeriodMinRepeats
	}
	if p.MaxPeriod <= 0 {
		p.MaxPeriod = d.MaxPeriod
	}
	return p
}

func (p loopParams) holdBack() int {
	p = p.norm()
	h := p.RunThreshold + 192
	if v := p.PeriodMinChars + 2*p.MaxPeriod + 192; v > h {
		h = v
	}
	return h
}

type loopDetector struct {
	p       loopParams
	text    []rune
	checked int
	step    int

	echo      *echoDetector
	echoFired bool
}

func newLoopDetector(p loopParams) *loopDetector {
	return &loopDetector{p: p.norm(), step: 64}
}

func (d *loopDetector) String() string { return string(d.text) }
func (d *loopDetector) Len() int       { return len(d.text) }

func (d *loopDetector) feed(s string) (found bool, cleanLen int) {
	if s == "" {
		return false, 0
	}
	d.text = append(d.text, []rune(s)...)
	d.echoFired = false
	echoFound, echoN := false, 0
	if d.echo != nil {
		echoFound, echoN = d.echo.feed(s)
	}
	if len(d.text)-d.checked >= d.step {
		d.checked = len(d.text)
		win := d.text
		start := 0
		if max := 3*d.p.RunThreshold + 4*d.p.MaxPeriod + 4096; len(win) > max {
			start = len(win) - max
			win = win[start:]
		}
		if st, keep, per, ok := tailLoopAt(win, d.p); ok {
			if st == 0 && start > 0 {
				i := start - 1
				for i >= 0 && d.text[i] == d.text[i+per] {
					i--
				}
				return true, i + 1 + keep
			}
			return true, start + st + keep
		}
	}
	if echoFound {
		d.echoFired = true
		return true, echoN
	}
	return false, 0
}

func tailLoop(s []rune, p loopParams) (n int, ok bool) {
	st, keep, _, ok := tailLoopAt(s, p)
	if !ok {
		return 0, false
	}
	return st + keep, true
}

func tailLoopAt(s []rune, p loopParams) (tailStart, keep, unit int, ok bool) {
	p = p.norm()
	L := len(s)
	if L == 0 {
		return 0, 0, 0, false
	}
	c := s[L-1]
	run := 1
	for i := L - 2; i >= 0 && s[i] == c; i-- {
		run++
	}
	if run >= p.RunThreshold {
		return L - run, p.RunThreshold / 4, 1, true
	}
	maxP := p.MaxPeriod
	if maxP > L/2 {
		maxP = L / 2
	}
	for per := 2; per <= maxP; per++ {
		if allSame(s[L-per:]) {
			continue
		}
		k := per
		for i := L - per - 1; i >= 0 && s[i] == s[i+per]; i-- {
			k++
		}
		if k >= p.PeriodMinChars && k >= p.PeriodMinRepeats*per {
			return L - k, per, per, true
		}
	}
	return 0, 0, 0, false
}

func allSame(s []rune) bool {
	for i := 1; i < len(s); i++ {
		if s[i] != s[0] {
			return false
		}
	}
	return true
}
