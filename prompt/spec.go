// Package prompt 提供提示词的解析、校验、渲染、指纹与版本漂移检测。
//
// 边界（与 gollm 其它包一致）：
//   - 机制在库：注册表、变量契约、渲染、指纹、锁文件比对。
//   - 内容在仓库：提示词正文由业务团队维护在 prompts/ 目录，本包不含任何业务文案。
//   - 严格失败：变量未声明、必填缺失、段名未知、头部混入正文，一律加载期或渲染期报错。
//     「少一个变量就静默留空」是最贵的错误——它要等模型输出离谱了才被发现。
//
// 文件格式（.prompt，UTF-8，LF）：
//
//	# 井号开头是人类说明，解析器忽略
//	@id intent.route
//	@version v1
//	@desc 把一句话映射到封闭意图枚举
//	@model text.fast
//	@scene intent_route
//	@tag intent
//	@var topic required 用户原话，尽量保留原文
//	@var scene default=works 当前场景
//	@example user 帮我做三集短剧
//	@example assistant {"intent":"work.create","confidence":0.9}
//	@output {"type":"object","required":["intent","confidence"]}
//	====== system
//	你是意图路由器……
//	====== user
//	用户说：{{topic}}
//	====== end
//
// `======` 之前只允许 `#` 注释、`@` 指令与空行；正文必须写在 `======` 之后。
package prompt

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Var 变量声明。
type Var struct {
	Name     string
	Required bool
	Default  string
	Desc     string
}

// Example 少样本示例（渲染时按对话上下文追加，不拼进 user 正文）。
type Example struct {
	Role string // user | assistant
	Text string
}

// Output 输出契约。Schema 非空即意味着要求 JSON 输出。
type Output struct {
	Schema json.RawMessage
}

// Spec 一个提示词定义。加载完成后视为只读。
type Spec struct {
	ID       string
	Version  string
	Desc     string
	Model    string // 建议模型（别名或注册表 key），空则由调用方指定
	Scene    string // 账本场景；空则用 ID
	Tags     []string
	Vars     []Var
	Examples []Example
	Output   *Output
	System   []string
	User     string
	File     string // 来源文件（相对注册表根目录）

	// 解析期采集的定位信息（不进指纹，不影响语义）。
	varLines map[string]int // 变量名 → 声明行
	uses     []useSite      // 正文占位符出现位置
}

// useSite 一处占位符使用。
type useSite struct {
	Name    string
	Line    int
	Section string
}

// Rendered 渲染结果。字段与 ai.TextRequest 一一对应，宿主不需要再做转换。
type Rendered struct {
	ID          string
	Version     string
	Fingerprint string
	Scene       string // 账本场景（已回落到 ID）
	Model       string
	System      []string
	User        string
	Examples    []Example
	JSONMode    bool
	Schema      json.RawMessage
	Vars        map[string]string // 实际生效值（含默认值）
}

// SceneName 账本场景名（未声明则用 id）。
func (s *Spec) SceneName() string {
	if s.Scene != "" {
		return s.Scene
	}
	return s.ID
}

// Fingerprint 内容指纹（16 位 hex）。
//
// 覆盖「会影响模型输出的一切」：版本、变量契约、示例、输出 schema、system 与 user 正文。
// 不含 id 之外的文件路径——同一份内容放在哪都应得到同一个指纹。
// 账本按指纹归集，就能回答「哪个版本烧了多少钱、效果如何」。
func (s *Spec) Fingerprint() string {
	h := sha256.New()
	// schema 已 compact 化，避免空白差异导致指纹漂移。
	write := func(k, v string) {
		h.Write([]byte(k))
		h.Write([]byte{0})
		h.Write([]byte(v))
		h.Write([]byte{'\n'})
	}
	write("id", s.ID)
	write("version", s.Version)
	for _, v := range s.Vars {
		write("var", v.Name+":"+fmt.Sprintf("%t", v.Required)+":"+v.Default)
	}
	for _, e := range s.Examples {
		write("ex", e.Role+":"+e.Text)
	}
	if s.Output != nil {
		write("out", string(s.Output.Schema))
	}
	for _, x := range s.System {
		write("sys", x)
	}
	write("user", s.User)
	return hex.EncodeToString(h.Sum(nil))[:16]
}

var placeholderRe = regexp.MustCompile(`\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}`)

// placeholders 收集正文里出现的占位符（去重、排序）。
func placeholders(texts ...string) []string {
	seen := map[string]bool{}
	for _, t := range texts {
		for _, m := range placeholderRe.FindAllStringSubmatch(t, -1) {
			seen[m[1]] = true
		}
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Render 按契约渲染。变量表可以多传（例如上游一次性收集了多个提示词的值），
// 但**不能少传必填项**，也不能传未声明项——后者几乎总是拼写错误。
func (s *Spec) Render(vars map[string]string) (*Rendered, error) {
	vals := make(map[string]string, len(s.Vars))
	declared := make(map[string]bool, len(s.Vars))

	for _, v := range s.Vars {
		declared[v.Name] = true
		got, ok := vars[v.Name]
		got = strings.TrimSpace(got)
		switch {
		case ok && got != "":
			vals[v.Name] = got
		case v.Default != "":
			vals[v.Name] = v.Default
		case v.Required:
			return nil, errf(CodeRender, s.File, "%s 缺少必填变量 %q（%s）", s.ID, v.Name, v.Desc)
		default:
			vals[v.Name] = ""
		}
	}

	var unknown []string
	for k, v := range vars {
		if !declared[k] && strings.TrimSpace(v) != "" {
			unknown = append(unknown, k)
		}
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return nil, errf(CodeRender, s.File, "%s 收到未声明的变量 %s（声明的是 %s）",
			s.ID, strings.Join(unknown, ", "), strings.Join(s.declaredNames(), ", "))
	}

	user := substitute(s.User, vals)
	system := make([]string, len(s.System))
	for i, x := range s.System {
		system[i] = substitute(x, vals)
	}

	r := &Rendered{
		ID:          s.ID,
		Version:     s.Version,
		Fingerprint: s.Fingerprint(),
		Scene:       s.SceneName(),
		Model:       s.Model,
		System:      system,
		User:        user,
		Examples:    s.Examples,
		Vars:        vals,
	}
	if s.Output != nil && len(s.Output.Schema) > 0 {
		r.JSONMode = true
		r.Schema = s.Output.Schema
	}
	return r, nil
}

func (s *Spec) declaredNames() []string {
	out := make([]string, 0, len(s.Vars))
	for _, v := range s.Vars {
		out = append(out, v.Name)
	}
	return out
}

func substitute(text string, vals map[string]string) string {
	if !strings.Contains(text, "{{") {
		return text
	}
	return placeholderRe.ReplaceAllStringFunc(text, func(m string) string {
		sub := placeholderRe.FindStringSubmatch(m)
		if len(sub) < 2 {
			return m
		}
		return vals[sub[1]]
	})
}
