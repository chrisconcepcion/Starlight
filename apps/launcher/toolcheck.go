package main

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
)

type toolDef struct {
	Name   string
	Schema map[string]any
}

func toolDefs(tools []any) map[string]*toolDef {
	defs := map[string]*toolDef{}
	for _, t := range tools {
		tm, _ := t.(map[string]any)
		fn, _ := tm["function"].(map[string]any)
		if fn == nil {
			fn = tm
		}
		name, _ := fn["name"].(string)
		if name == "" {
			continue
		}
		schema, _ := fn["parameters"].(map[string]any)
		defs[name] = &toolDef{Name: name, Schema: schema}
	}
	return defs
}

func validateToolCalls(calls []any, defs map[string]*toolDef) []string {
	var problems []string
	for i, c := range calls {
		cm, _ := c.(map[string]any)
		fn, _ := cm["function"].(map[string]any)
		if fn == nil {
			problems = append(problems, fmt.Sprintf("tool call %d has no function object", i+1))
			continue
		}
		name, _ := fn["name"].(string)
		def, known := defs[name]
		if !known {
			names := make([]string, 0, len(defs))
			for n := range defs {
				names = append(names, n)
			}
			sort.Strings(names)
			problems = append(problems, fmt.Sprintf("tool call %d names the tool %q, which does not exist; the available tools are: %s", i+1, name, strings.Join(names, ", ")))
			continue
		}
		var args any
		switch a := fn["arguments"].(type) {
		case string:
			if strings.TrimSpace(a) == "" {
				a = "{}"
			}
			if err := json.Unmarshal([]byte(a), &args); err != nil {
				problems = append(problems, fmt.Sprintf("tool call %d (%s): the arguments are not valid JSON (%v)", i+1, name, shortErr(err)))
				continue
			}
		case map[string]any:
			args = a
		default:
			problems = append(problems, fmt.Sprintf("tool call %d (%s): the arguments are missing", i+1, name))
			continue
		}
		obj, isObj := args.(map[string]any)
		if !isObj {
			problems = append(problems, fmt.Sprintf("tool call %d (%s): the arguments must be a JSON object", i+1, name))
			continue
		}
		for _, p := range validateObject(obj, def.Schema, "") {
			problems = append(problems, fmt.Sprintf("tool call %d (%s): %s", i+1, name, p))
		}
	}
	return problems
}

func shortErr(err error) string {
	s := err.Error()
	if len(s) > 120 {
		s = s[:120]
	}
	return s
}

func validateObject(obj map[string]any, schema map[string]any, path string) []string {
	var problems []string
	if schema == nil {
		return nil
	}
	props, _ := schema["properties"].(map[string]any)
	if req, ok := schema["required"].([]any); ok {
		for _, r := range req {
			k, _ := r.(string)
			if _, present := obj[k]; !present {
				problems = append(problems, fmt.Sprintf("the required argument %q is missing", path+k))
			}
		}
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		v := obj[k]
		ps, known := props[k].(map[string]any)
		if !known {
			if ap, ok := schema["additionalProperties"].(bool); ok && !ap && props != nil {
				problems = append(problems, fmt.Sprintf("the argument %q is not one of the tool's parameters", path+k))
			}
			continue
		}
		problems = append(problems, validateValue(v, ps, path+k)...)
	}
	return problems
}

func validateValue(v any, schema map[string]any, path string) []string {
	var problems []string
	if t, ok := schema["type"]; ok && !typeMatches(v, t) {
		problems = append(problems, fmt.Sprintf("the argument %q must be of type %v but is %s", path, t, jsonTypeName(v)))
		return problems
	}
	if en, ok := schema["enum"].([]any); ok && len(en) > 0 {
		match := false
		for _, e := range en {
			if fmt.Sprint(e) == fmt.Sprint(v) {
				match = true
				break
			}
		}
		if !match {
			problems = append(problems, fmt.Sprintf("the argument %q must be one of %v", path, en))
		}
	}
	if obj, ok := v.(map[string]any); ok {
		problems = append(problems, validateObject(obj, schema, path+".")...)
	}
	if arr, ok := v.([]any); ok {
		if items, ok := schema["items"].(map[string]any); ok {
			for i, it := range arr {
				problems = append(problems, validateValue(it, items, fmt.Sprintf("%s[%d]", path, i))...)
			}
		}
	}
	return problems
}

func typeMatches(v any, t any) bool {
	switch tt := t.(type) {
	case string:
		return oneType(v, tt)
	case []any:
		for _, x := range tt {
			if s, ok := x.(string); ok && oneType(v, s) {
				return true
			}
		}
		return false
	}
	return true
}

func oneType(v any, t string) bool {
	switch t {
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "number":
		_, ok := v.(float64)
		return ok
	case "integer":
		f, ok := v.(float64)
		return ok && f == math.Trunc(f)
	case "array":
		_, ok := v.([]any)
		return ok
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "null":
		return v == nil
	}
	return true
}

func jsonTypeName(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case string:
		return "string"
	case bool:
		return "boolean"
	case float64:
		return "number"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	}
	return fmt.Sprintf("%T", v)
}

func toolMarkupIn(s string) (found, incomplete bool) {
	s = stripCode(s)
	for _, m := range toolMarkers {
		if strings.Contains(s, m) {
			found = true
			break
		}
	}
	for _, p := range [][2]string{{"<tool_call", "</tool_call"}, {"<function=", "</function>"}, {"<parameter=", "</parameter>"}} {
		if strings.Count(s, p[0]) != strings.Count(s, p[1]) {
			found, incomplete = true, true
		}
	}
	if t := strings.TrimRight(s, " \t\r\n"); t != "" {
		for _, open := range []string{"<tool_call>", "<function=", "<parameter="} {
			for k := len(open) - 1; k >= 4; k-- {
				if strings.HasSuffix(t, open[:k]) {
					return true, true
				}
			}
		}
	}
	return found, incomplete
}

var toolMarkers = []string{"<tool_call", "</tool_call", "<function=", "</function>", "<parameter=", "</parameter>", "<|tool_call", "[TOOL_CALLS]"}

var inlineCode = regexp.MustCompile("`[^`\n]*`")

func stripCode(s string) string {
	for {
		i := strings.Index(s, "```")
		if i < 0 {
			break
		}
		j := strings.Index(s[i+3:], "```")
		if j < 0 {
			s = s[:i]
			break
		}
		s = s[:i] + s[i+3+j+3:]
	}
	return inlineCode.ReplaceAllString(s, "")
}
