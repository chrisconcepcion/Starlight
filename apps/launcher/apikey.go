package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const keyPlaceholder = "starlight-local"

func (c Config) apiKeyView() obj {
	src, tail := "none", ""
	switch {
	case c.Engine.APIKey != "":
		src, tail = "advanced", keyTail(c.Engine.APIKey)
	case len(c.People) > 0:
		src, tail = "people", keyTail(c.PeopleKeys.Master)
	}
	return obj{"needed": c.keyNeeded(), "source": src, "tail": tail, "placeholder": keyPlaceholder}
}

func (u *UI) apiKey(w http.ResponseWriter, r *http.Request) {
	var b struct {
		Op string `json:"op"`
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 1<<12))
	if err := json.Unmarshal(bytes.TrimSpace(raw), &b); err != nil {
		writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error(), "json")
		return
	}
	switch b.Op {
	case "copy":
		c, err := u.st.ensureKeys()
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error(), "apikey")
			return
		}
		k := c.masterKey()
		if k == "" {
			writeErr(w, http.StatusNotFound, "no key is set, so there is nothing to copy: a tool that insists on one can be given the word "+keyPlaceholder, "apikey")
			return
		}
		jsonOut(w, obj{"ok": true, "key": k})
	case "make", "clear":
		if u.eng.Busy() {
			writeErr(w, http.StatusConflict, "Stop the engine first: it is given the key when it starts, and a key changed under a running engine would stop the launcher's own requests.", "apikey")
			return
		}
		var tail string
		_, err := u.st.update(func(c *Config) error {
			if len(c.People) > 0 {
				return fmt.Errorf("the key is the owner's, it comes with the people: see People")
			}
			if b.Op == "clear" {
				if c.Engine.APIKey == "" {
					return fmt.Errorf("no key is set")
				}
				c.Engine.APIKey = ""
				return nil
			}
			k, err := newSecret()
			if err != nil {
				return err
			}
			c.Engine.APIKey, tail = k, keyTail(k)
			return nil
		})
		if err != nil {
			writeErr(w, http.StatusConflict, err.Error(), "apikey")
			return
		}
		jsonOut(w, obj{"ok": true, "tail": tail})
	default:
		writeErr(w, http.StatusBadRequest, "op must be copy, make or clear", "apikey")
	}
}

func (u *UI) tryIt(w http.ResponseWriter, r *http.Request) {
	var b struct {
		Prompt string `json:"prompt"`
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 1<<16))
	if err := json.Unmarshal(bytes.TrimSpace(raw), &b); err != nil {
		writeErr(w, http.StatusBadRequest, "bad JSON: "+err.Error(), "json")
		return
	}
	prompt := strings.TrimSpace(b.Prompt)
	if prompt == "" || len(prompt) > 8000 {
		writeErr(w, http.StatusBadRequest, "type a message of 1 to 8,000 characters", "try")
		return
	}
	if !u.eng.Busy() {
		writeErr(w, http.StatusConflict, "the engine is not running: start it first", "try")
		return
	}
	c := u.st.get()
	body, _ := json.Marshal(obj{
		"model":           c.Engine.ModelID,
		"messages":        []obj{{"role": "user", "content": prompt}},
		"max_tokens":      512,
		"stream":          false,
		"enable_thinking": false,
	})
	req, err := http.NewRequest(http.MethodPost, "http://"+r.Host+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error(), "try")
		return
	}
	req.Header.Set("Content-Type", "application/json")
	if k := c.localKey(); k != "" {
		req.Header.Set("Authorization", "Bearer "+k)
	}
	t0 := time.Now()
	resp, err := (&http.Client{Timeout: 5 * time.Minute}).Do(req)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "the launcher's own address did not answer: "+err.Error(), "try")
		return
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<22))
	var got struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
		} `json:"usage"`
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.Unmarshal(out, &got)
	if resp.StatusCode != http.StatusOK || len(got.Choices) == 0 {
		msg := got.Error.Message
		if msg == "" {
			msg = strings.TrimSpace(string(out))
			if len(msg) > 300 {
				msg = msg[:300]
			}
		}
		writeErr(w, http.StatusBadGateway, fmt.Sprintf("the engine answered %d: %s", resp.StatusCode, msg), "try")
		return
	}
	jsonOut(w, obj{"ok": true, "text": got.Choices[0].Message.Content, "finish": got.Choices[0].FinishReason, "seconds": time.Since(t0).Seconds(),
		"prompt_tokens": got.Usage.Prompt, "completion_tokens": got.Usage.Completion})
}
