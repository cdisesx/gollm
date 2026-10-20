package prompt

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

const sectionMark = "======"

var (
	varNameRe  = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)
	versionRe  = regexp.MustCompile(`^v[0-9]+(\.[0-9]+)*$`)
	idRe       = regexp.MustCompile(`^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$`)
	exampleSet = map[string]bool{"user": true, "assistant": true, "system": true}
)

// ParseFile 读文件并解析。
func ParseFile(path string) (*Spec, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, errf(CodeSyntax, path, "读取失败：%v", err)
	}
	return Parse(path, raw)
}

// Parse 解析一份 .prompt 内容。file 仅用于错误定位与 ID 推断。
func Parse(file string, raw []byte) (*Spec, error) {
	s := &Spec{File: file}
	text := strings.ReplaceAll(string(raw), "\r\n", "\n")
	lines := strings.Split(text, "\n")

	sections := map[string]string{}
	var cur string
	var buf bytes.Buffer

	flush := func() {
		if cur == "" {
			return
		}
		body := strings.Trim(buf.String(), "\n")
		if strings.TrimSpace(body) == "" {
			body = ""
		}
		sections[cur] = body
		buf.Reset()
		cur = ""
	}

	for i, line := range lines {
		ln := i + 1
		if strings.HasPrefix(line, sectionMark) {
			flush()
			name := strings.TrimSpace(strings.TrimPrefix(line, sectionMark))
			if name == "" || name == "end" {
				continue
			}
			if name != "system" && name != "user" {
				return nil, errAt(CodeSyntax, file, ln, "未知段名 %q（只允许 system / user，用 ====== end 收尾）", name)
			}
			if _, dup := sections[name]; dup {
				return nil, errAt(CodeSyntax, file, ln, "段 %q 重复出现", name)
			}
			cur = name
			continue
		}
		if cur == "" {
			if err := parseHead(s, file, ln, line); err != nil {
				return nil, err
			}
			continue
		}
		for _, m := range placeholderRe.FindAllStringSubmatch(line, -1) {
			s.uses = append(s.uses, useSite{Name: m[1], Line: ln, Section: cur})
		}
		buf.WriteString(line)
		buf.WriteByte('\n')
	}
	flush()

	if body, ok := sections["system"]; ok && body != "" {
		s.System = []string{body}
	}
	if body, ok := sections["user"]; ok {
		s.User = body
	}

	if err := s.validate(file); err != nil {
		return nil, err
	}
	return s, nil
}

func parseHead(s *Spec, file string, ln int, line string) error {
	t := strings.TrimSpace(line)
	if t == "" || strings.HasPrefix(t, "#") {
		return nil
	}
	if !strings.HasPrefix(t, "@") {
		return errAt(CodeSyntax, file, ln, "提示词正文必须写在 ====== 之后；头部只允许 # 注释与 @指令")
	}
	cmd, rest := splitWord(t[1:])
	// 单值指令不接受行尾注释：`@id a.b  # 说明` 若被静默接受，
	// ID 就会变成 "a.b  # 说明"，报错又指向"ID 不合法"，非常难查。
	switch cmd {
	case "id", "version", "model", "scene":
		if strings.Contains(rest, "#") {
			return errAt(CodeSyntax, file, ln, "@%s 不支持行尾注释（请把 # 说明单独写一行）", cmd)
		}
	}
	switch cmd {
	case "id":
		if s.ID != "" {
			return errAt(CodeSyntax, file, ln, "@id 重复声明")
		}
		s.ID = rest
	case "version":
		if s.Version != "" {
			return errAt(CodeSyntax, file, ln, "@version 重复声明")
		}
		s.Version = rest
	case "desc":
		s.Desc = rest
	case "model":
		s.Model = rest
	case "scene":
		s.Scene = rest
	case "tag":
		if rest == "" {
			return errAt(CodeSyntax, file, ln, "@tag 缺少取值")
		}
		s.Tags = append(s.Tags, rest)
	case "var":
		v, err := parseVar(file, ln, rest)
		if err != nil {
			return err
		}
		if s.varLines == nil {
			s.varLines = map[string]int{}
		}
		s.varLines[v.Name] = ln
		s.Vars = append(s.Vars, v)
	case "example":
		role, text := splitWord(rest)
		if !exampleSet[role] {
			return errAt(CodeSyntax, file, ln, "@example 角色必须是 user / assistant / system，收到 %q", role)
		}
		if strings.TrimSpace(text) == "" {
			return errAt(CodeSyntax, file, ln, "@example %s 缺少内容", role)
		}
		s.Examples = append(s.Examples, Example{Role: role, Text: text})
	case "output":
		if rest == "" {
			return errAt(CodeSyntax, file, ln, "@output 缺少 JSON Schema")
		}
		var compact bytes.Buffer
		if err := json.Compact(&compact, []byte(rest)); err != nil {
			return errAt(CodeSyntax, file, ln, "@output 不是合法 JSON：%v", err)
		}
		if s.Output != nil {
			return errAt(CodeSyntax, file, ln, "@output 重复声明")
		}
		s.Output = &Output{Schema: json.RawMessage(compact.Bytes())}
	default:
		return errAt(CodeSyntax, file, ln, "未知指令 @%s（支持 id/version/desc/model/scene/tag/var/example/output）", cmd)
	}
	return nil
}

// parseVar 解析 `@var <name> <required|default=xxx> <描述>`。
func parseVar(file string, ln int, rest string) (Var, error) {
	name, tail := splitWord(rest)
	if name == "" {
		return Var{}, errAt(CodeSyntax, file, ln, "@var 缺少变量名")
	}
	spec, desc := splitWord(tail)
	v := Var{Name: name, Desc: desc}
	switch {
	case spec == "required":
		v.Required = true
	case strings.HasPrefix(spec, "default="):
		v.Default = strings.TrimPrefix(spec, "default=")
	case spec == "":
		return Var{}, errAt(CodeSyntax, file, ln, "@var %s 缺少取值约束（required 或 default=xxx）", name)
	default:
		return Var{}, errAt(CodeSyntax, file, ln, "@var %s 约束必须是 required 或 default=xxx，收到 %q", name, spec)
	}
	return v, nil
}

// splitWord 取第一段（按空白）与剩余部分。
func splitWord(s string) (string, string) {
	s = strings.TrimSpace(s)
	if s == "" {
		return "", ""
	}
	if i := strings.IndexAny(s, " \t"); i >= 0 {
		return s[:i], strings.TrimSpace(s[i:])
	}
	return s, ""
}

func (s *Spec) validate(file string) error {
	if s.ID == "" {
		return errf(CodeMeta, file, "缺少 @id")
	}
	if !idRe.MatchString(s.ID) {
		return errf(CodeMeta, file, "@id %q 不合法（要求 group.name，小写字母下划线，至少一个点）", s.ID)
	}
	if want := expectID(file); want != "" && want != s.ID {
		return errf(CodeMeta, file, "@id %q 与文件路径推断的 %q 不一致（复制模板后忘记改 ID？）", s.ID, want)
	}
	if s.Version == "" {
		return errf(CodeMeta, file, "%s 缺少 @version（要求 v1 / v2 / v1.1 形式）", s.ID)
	}
	if !versionRe.MatchString(s.Version) {
		return errf(CodeMeta, file, "%s 的 @version %q 不合法（要求 v1 / v2 / v1.1）", s.ID, s.Version)
	}
	if s.Scene != "" && !varNameRe.MatchString(s.Scene) {
		return errf(CodeMeta, file, "%s 的 @scene %q 不合法（要求 snake_case）", s.ID, s.Scene)
	}
	if s.User == "" && len(s.System) == 0 {
		return errf(CodeMeta, file, "%s 没有任何正文（至少要有 ====== system 或 ====== user）", s.ID)
	}

	// 变量契约双向闭合：用了必须声明，声明了必须用。
	// 报错带行号——提示词是给人改的，指不到行等于没报。
	declared := map[string]int{}
	for _, v := range s.Vars {
		if !varNameRe.MatchString(v.Name) {
			return errf(CodeMeta, file, "%s 的变量名 %q 不合法（要求 snake_case）", s.ID, v.Name)
		}
		if _, dup := declared[v.Name]; dup {
			return errAt(CodeVars, file, s.varLines[v.Name], "%s 的变量 %q 重复声明", s.ID, v.Name)
		}
		declared[v.Name] = s.varLines[v.Name]
	}
	used := map[string]bool{}
	for _, u := range s.uses {
		used[u.Name] = true
		if _, ok := declared[u.Name]; !ok {
			return errAt(CodeVars, file, u.Line,
				"%s 在 %s 段使用了未声明的变量 %q（请在头部加 @var %s ...）", s.ID, u.Section, u.Name, u.Name)
		}
	}
	for _, v := range s.Vars {
		if !used[v.Name] {
			return errAt(CodeVars, file, s.varLines[v.Name],
				"%s 声明了变量 %q 但正文未使用（死契约，删掉声明或用上它）", s.ID, v.Name)
		}
	}
	return nil
}

// expectID 从文件路径推断 ID：intent/route.prompt → intent.route。
// 注册表加载时才会用到；单文件 Parse 也做校验，避免复制粘贴漏改 ID。
func expectID(file string) string {
	base := filepath.Base(file)
	if !strings.HasSuffix(base, ".prompt") {
		return ""
	}
	if filepath.Dir(file) == "." || filepath.Dir(file) == "" {
		return ""
	}
	rel := filepath.ToSlash(file)
	rel = strings.TrimSuffix(rel, ".prompt")
	parts := strings.Split(rel, "/")
	// 取倒数两段：目录名 + 文件名。更深的层级无意义（ID 只有两级）。
	if len(parts) < 2 {
		return ""
	}
	dir := parts[len(parts)-2]
	name := parts[len(parts)-1]
	if dir == "" || name == "" {
		return ""
	}
	if !varNameRe.MatchString(dir) || !varNameRe.MatchString(name) {
		return ""
	}
	return dir + "." + name
}
