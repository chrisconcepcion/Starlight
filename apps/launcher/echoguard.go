package main

import (
	"fmt"
	"math"
	"strings"
)

type echoParams struct {
	Phrase   int
	Seen     int
	Window   int
	Share    float64
	Prose    float64
	MinWords int
}

func defaultEchoParams() echoParams {
	return echoParams{Phrase: 4, Seen: 2, Window: 100, Share: 0.7, Prose: 0.25, MinWords: 200}
}

func (p echoParams) norm() echoParams {
	d := defaultEchoParams()
	if p.Phrase <= 0 {
		p.Phrase = d.Phrase
	}
	if p.Seen <= 0 {
		p.Seen = d.Seen
	}
	if p.Window <= 0 {
		p.Window = d.Window
	}
	if p.Share <= 0 {
		p.Share = d.Share
	}
	if p.Prose == 0 {
		p.Prose = d.Prose
	}
	if p.MinWords <= 0 {
		p.MinWords = d.MinWords
	}
	return p
}

var echoCommon = func() map[string]struct{} {
	m := map[string]struct{}{}
	for _, w := range strings.Fields(`the a an of to in is it that this i you we they and or but so if then be are was were not for on with as at by from let me my can will would should
do does did have has had what which there here just also about now wait actually because when how why who whether than them their its our your these those
one all any some no yes ok okay maybe should could might must need want think know see look check make get go use run try still really only even more most
into out up down over under again once other another each both few many much very too`) {
		m[w] = struct{}{}
	}
	return m
}()

type echoDetector struct {
	p      echoParams
	needIn int
	needCw int

	cur      []byte
	curStart int
	join     byte
	runes    int

	words  int
	starts []int32
	hist   []uint8
	ring   []uint64
	counts map[uint64]uint8

	inWin, cwWin []uint8
	inSum, cwSum int

	fired      bool
	cut        int
	FiredAt    int
	RepeatFrom int
}

func newEchoDetector(p echoParams) *echoDetector {
	p = p.norm()
	need := func(share float64) int { return int(math.Ceil(share*float64(p.Window) - 1e-9)) }
	return &echoDetector{p: p, needIn: need(p.Share), needCw: need(p.Prose),
		ring: make([]uint64, p.Phrase), counts: map[uint64]uint8{}, inWin: make([]uint8, p.Window), cwWin: make([]uint8, p.Window)}
}

func (d *echoDetector) feed(s string) (found bool, cleanLen int) {
	if d.fired {
		return true, d.cut
	}
	for _, r := range s {
		d.step(r)
		d.runes++
		if d.fired {
			return true, d.cut
		}
	}
	return false, 0
}

func echoWordByte(r rune) (byte, bool) {
	switch {
	case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '_':
		return byte(r), true
	case r >= 'A' && r <= 'Z':
		return byte(r) + 32, true
	}
	return 0, false
}

func (d *echoDetector) step(r rune) {
	if b, ok := echoWordByte(r); ok {
		if len(d.cur) == 0 {
			d.curStart = d.runes
		} else if d.join != 0 {
			d.cur = append(d.cur, d.join)
		}
		d.join = 0
		d.cur = append(d.cur, b)
		return
	}
	if len(d.cur) > 0 && d.join == 0 && (r == '\'' || r == '-' || r == '.' || r == '/' || r == ':') {
		d.join = byte(r)
		return
	}
	if len(d.cur) > 0 {
		d.word(d.cur, d.curStart)
		d.cur = d.cur[:0]
	}
	d.join = 0
}

func fnv64(b []byte) uint64 {
	h := uint64(0xcbf29ce484222325)
	for _, c := range b {
		h ^= uint64(c)
		h *= 0x100000001b3
	}
	return h
}

func (d *echoDetector) word(w []byte, start int) {
	k := d.p.Phrase
	i := d.words
	d.words++
	d.starts = append(d.starts, int32(start))
	d.ring[i%k] = fnv64(w)
	var f uint8
	if i >= k-1 {
		key := uint64(0xcbf29ce484222325)
		for j := i - k + 1; j <= i; j++ {
			key ^= d.ring[j%k]
			key *= 0x100000001b3
		}
		c := d.counts[key]
		if c >= 1 {
			f |= 1
		}
		if int(c) >= d.p.Seen {
			f |= 2
		}
		if c < 255 {
			d.counts[key] = c + 1
		}
	}
	d.hist = append(d.hist, f)
	slot := i % d.p.Window
	in := f >> 1 & 1
	d.inSum += int(in) - int(d.inWin[slot])
	d.inWin[slot] = in
	var cw uint8
	if _, ok := echoCommon[string(w)]; ok {
		cw = 1
	}
	d.cwSum += int(cw) - int(d.cwWin[slot])
	d.cwWin[slot] = cw
	if i >= d.p.MinWords && i >= d.p.Window-1 && d.inSum >= d.needIn && d.cwSum >= d.needCw {
		d.fire(i)
	}
}

func (d *echoDetector) said(lo, hi int) int {
	n := 0
	for _, f := range d.hist[lo:hi] {
		n += int(f & 1)
	}
	return n
}

func (d *echoDetector) fire(f int) {
	d.fired = true
	d.FiredAt = f
	const block = 20
	s := f + 1
	for s > 0 {
		lo := s - block
		if lo < 0 {
			lo = 0
		}
		if d.said(lo, s)*5 < 2*(s-lo) {
			for j := lo; j < s; j++ {
				hi := j + block
				if hi > f+1 {
					hi = f + 1
				}
				if d.hist[j]&1 == 1 && d.said(j, hi)*5 >= 2*(hi-j) {
					s = j
					break
				}
			}
			break
		}
		s = lo
	}
	for s <= f && d.hist[s]&1 == 0 {
		s++
	}
	if s > f {
		s = f
	}
	s -= d.p.Phrase - 1
	if s < 0 {
		s = 0
	}
	d.RepeatFrom = s
	d.cut = int(d.starts[s])
}

func (d *echoDetector) detail() string {
	return fmt.Sprintf("the thinking went round: from word %d the same phrases were said again (seen at word %d); cut where the repeats began", d.RepeatFrom, d.FiredAt)
}
