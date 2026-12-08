package main

import (
	"fmt"
	"net/http"
	"strings"
)

func reaskFailureWhy(res *result, err error) string {
	switch {
	case err != nil:
		return "the re-ask got no answer from the engine: " + err.Error()
	case res == nil:
		return "the re-ask came back with nothing"
	case res.status != http.StatusOK:
		return fmt.Sprintf("the engine answered the re-ask with status %d: %s", res.status, clipWords(string(res.raw), 300))
	default:
		return "the re-ask's answer could not be read"
	}
}

func clipWords(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= n {
		return s
	}
	cut := n
	for cut > 0 && (s[cut]&0xC0) == 0x80 {
		cut--
	}
	return s[:cut] + "..."
}
