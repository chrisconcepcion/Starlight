package main

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
)

const pictureFactor = 32

const (
	picture27BBudget   = 2048
	pictureFlashBudget = 1024
)

const flashReader = "flash_vision_cpu"

func pictureBudget(family string) int {
	if family == "flash" {
		return pictureFlashBudget
	}
	return picture27BBudget
}

func pictureBudgetFor(c Config) int {
	if !c.Engine.Vision {
		return 0
	}
	fam := engineFamily(c)
	if fam == "flash" {
		return 0
	}
	return orDefault(c.Engine.VisionMaxTokens, orDefault(visionBudgetForModel(c.Engine.Model), pictureBudget(fam)))
}

func flashReaderFor(bin string) string {
	p := filepath.Join(filepath.Dir(bin), flashReader)
	if st, err := os.Stat(p); err == nil && st.Mode().IsRegular() && st.Mode().Perm()&0o111 != 0 {
		return p
	}
	return ""
}

func pictureTokens(w, h int) int {
	side := func(n int) int {
		return max(1, int(math.RoundToEven(float64(n)/pictureFactor)))
	}
	return side(w) * side(h)
}

func fitSize(w, h, budget int) (int, int) {
	if pictureTokens(w, h) <= budget {
		return w, h
	}
	s := math.Sqrt(float64(budget) * pictureFactor * pictureFactor / (float64(w) * float64(h)))
	nw := max(pictureFactor, int(math.Floor(float64(w)*s/pictureFactor))*pictureFactor)
	nh := max(pictureFactor, int(math.Floor(float64(h)*s/pictureFactor))*pictureFactor)
	for nw/pictureFactor*(nh/pictureFactor) > budget && (nw > pictureFactor || nh > pictureFactor) {
		if nw >= nh && nw > pictureFactor {
			nw -= pictureFactor
		} else {
			nh -= pictureFactor
		}
	}
	return nw, nh
}

func fitPictures(req obj, budget int) int {
	if budget <= 0 {
		return 0
	}
	msgs, _ := req["messages"].([]any)
	n := 0
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		parts, _ := mm["content"].([]any)
		for _, p := range parts {
			part, _ := p.(map[string]any)
			if part == nil || part["type"] != "image_url" {
				continue
			}
			switch iu := part["image_url"].(type) {
			case map[string]any:
				if u, _ := iu["url"].(string); u != "" {
					if nu, ok := fitDataURL(u, budget); ok {
						iu["url"] = nu
						n++
					}
				}
			case string:
				if nu, ok := fitDataURL(iu, budget); ok {
					part["image_url"] = nu
					n++
				}
			}
		}
	}
	return n
}

func fitDataURL(url string, budget int) (string, bool) {
	rest, ok := strings.CutPrefix(url, "data:")
	if !ok {
		return "", false
	}
	k := fitCache.key(url, budget)
	if v, hit := fitCache.get(k); hit {
		return v, true
	}
	head, b64, ok := strings.Cut(rest, ",")
	if !ok || !strings.HasSuffix(head, ";base64") {
		return "", false
	}
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return "", false
	}
	cfg, format, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil || pictureTokens(cfg.Width, cfg.Height) <= budget {
		return "", false
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return "", false
	}
	w, h := fitSize(cfg.Width, cfg.Height, budget)
	small := areaResize(img, w, h)
	var out bytes.Buffer
	mime := "image/png"
	switch format {
	case "jpeg":
		mime = "image/jpeg"
		err = jpeg.Encode(&out, small, &jpeg.Options{Quality: 92})
	default:
		err = png.Encode(&out, small)
	}
	if err != nil {
		return "", false
	}
	res := "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(out.Bytes())
	fitCache.put(k, res)
	return res, true
}

type tap struct {
	i int
	w float32
}

func taps(m, n int) [][]tap {
	out := make([][]tap, n)
	scale := float64(m) / float64(n)
	for d := 0; d < n; d++ {
		lo, hi := float64(d)*scale, float64(d+1)*scale
		for s := int(math.Floor(lo)); s < m && float64(s) < hi; s++ {
			a, b := math.Max(lo, float64(s)), math.Min(hi, float64(s+1))
			if b > a {
				out[d] = append(out[d], tap{s, float32((b - a) / scale)})
			}
		}
	}
	return out
}

func areaResize(src image.Image, w, h int) *image.RGBA {
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	in := image.NewRGBA(image.Rect(0, 0, sw, sh))
	draw.Draw(in, in.Bounds(), src, b.Min, draw.Src)
	tx, ty := taps(sw, w), taps(sh, h)
	mid := make([]float32, sh*w*4)
	for y := 0; y < sh; y++ {
		row := in.Pix[y*in.Stride : y*in.Stride+sw*4]
		for x := 0; x < w; x++ {
			var r, g, bl, a float32
			for _, t := range tx[x] {
				o := t.i * 4
				r += float32(row[o]) * t.w
				g += float32(row[o+1]) * t.w
				bl += float32(row[o+2]) * t.w
				a += float32(row[o+3]) * t.w
			}
			o := (y*w + x) * 4
			mid[o], mid[o+1], mid[o+2], mid[o+3] = r, g, bl, a
		}
	}
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	clamp := func(v float32) uint8 {
		v += 0.5
		if v < 0 {
			return 0
		}
		if v > 255 {
			return 255
		}
		return uint8(v)
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var r, g, bl, a float32
			for _, t := range ty[y] {
				o := (t.i*w + x) * 4
				r += mid[o] * t.w
				g += mid[o+1] * t.w
				bl += mid[o+2] * t.w
				a += mid[o+3] * t.w
			}
			o := y*out.Stride + x*4
			out.Pix[o], out.Pix[o+1], out.Pix[o+2], out.Pix[o+3] = clamp(r), clamp(g), clamp(bl), clamp(a)
		}
	}
	return out
}

var _ = gif.Decode
