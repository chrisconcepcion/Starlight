package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
)

var iconSizes = []int{16, 22, 24, 32, 48, 64, 96, 128, 192, 256, 512}

const (
	sheet   = 256.0
	cornerR = 56.0
)

var starVerts = [...][2]float64{{128, 40}, {153, 103}, {220, 108}, {169, 152}, {185, 218}, {128, 182}, {71, 218}, {87, 152}, {36, 108}, {103, 103}}

var (
	gradFrom = [3]float64{0x9a, 0x82, 0xea}
	gradTo   = [3]float64{0x43, 0x2a, 0x86}
)

func clamp01(v float64) float64 { return math.Max(0, math.Min(1, v)) }

func sdSquare(x, y float64) float64 {
	qx := math.Abs(x-sheet/2) - (sheet/2 - cornerR)
	qy := math.Abs(y-sheet/2) - (sheet/2 - cornerR)
	return math.Hypot(math.Max(qx, 0), math.Max(qy, 0)) + math.Min(math.Max(qx, qy), 0) - cornerR
}

func sdStar(x, y float64) float64 {
	d2 := math.Inf(1)
	inside := false
	n := len(starVerts)
	for i, j := 0, n-1; i < n; j, i = i, i+1 {
		a, b := starVerts[j], starVerts[i]
		ex, ey := b[0]-a[0], b[1]-a[1]
		wx, wy := x-a[0], y-a[1]
		t := clamp01((wx*ex + wy*ey) / (ex*ex + ey*ey))
		dx, dy := wx-ex*t, wy-ey*t
		d2 = math.Min(d2, dx*dx+dy*dy)
		if (a[1] > y) != (b[1] > y) && x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0] {
			inside = !inside
		}
	}
	if inside {
		return -math.Sqrt(d2)
	}
	return math.Sqrt(d2)
}

func coverage(sd, px float64) float64 { return clamp01(0.5 - sd/px) }

func byteOf(v float64) uint8 { return uint8(math.Round(math.Max(0, math.Min(255, v)))) }

func renderIcon(size int) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, size, size))
	px := sheet / float64(size)
	for j := 0; j < size; j++ {
		for i := 0; i < size; i++ {
			x, y := (float64(i)+0.5)*px, (float64(j)+0.5)*px
			a := coverage(sdSquare(x, y), px)
			if a <= 0 {
				continue
			}
			s := coverage(sdStar(x, y), px)
			t := (x + y) / (2 * sheet)
			var c [3]float64
			for k := range c {
				g := gradFrom[k] + (gradTo[k]-gradFrom[k])*t
				c[k] = g*(1-s) + 255*s
			}
			img.SetNRGBA(i, j, color.NRGBA{R: byteOf(c[0]), G: byteOf(c[1]), B: byteOf(c[2]), A: byteOf(a * 255)})
		}
	}
	return img
}

func iconPNG(size int) ([]byte, error) {
	var b bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestCompression}
	if err := enc.Encode(&b, renderIcon(size)); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}
