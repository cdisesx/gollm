package ai

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"
)

// Duration 支持 "120s" 这种写法的时长（与 llm.Duration 同构）。
type Duration time.Duration

// UnmarshalJSON 解析字符串时长；空串/0 → 0。
func (d *Duration) UnmarshalJSON(b []byte) error {
	s := strings.Trim(string(b), `"`)
	if s == "" || s == "0" {
		*d = 0
		return nil
	}
	if v, err := time.ParseDuration(s); err == nil {
		*d = Duration(v)
		return nil
	}
	return fmt.Errorf("ai: 无法解析时长 %q（应形如 \"120s\"）", s)
}

// Std 转回 time.Duration。
func (d Duration) Std() time.Duration { return time.Duration(d) }

// Provider 一个供应商接入点（协议 + 地址 + 密钥来源）。
type Provider struct {
	Protocol  string   `json:"protocol"`    // openai | dashscope | ark | anthropic | gemini
	BaseURL   string   `json:"base_url"`    // 不含尾斜杠
	APIKeyEnv string   `json:"api_key_env"` // 环境变量名（推荐）
	APIKey    string   `json:"api_key"`     // 显式密钥（仅测试/临时；生产用 env）
	Timeout   Duration `json:"timeout"`
}

// Model 一个可用模型。**能力按模型声明**，不按厂商声明：
// 同一厂商的纯文本模型与视觉模型在计费、上下文、参数支持上完全不同。
type Model struct {
	Provider     string            `json:"provider"`
	Model        string            `json:"model"` // 供应商侧模型名
	Capabilities []string          `json:"capabilities"`
	Features     []string          `json:"features"` // vision/json_mode/tools/design/clone
	Params       map[string]string `json:"params"`   // 默认参数（size/resolution…）
	// PricePerUnit 图/视频的单价快照（元/张 或 元/秒）。0 = 未定价（仍记账，标 unpriced）。
	PricePerUnit float64 `json:"price_per_unit"`
	Unit         string  `json:"unit"` // 张 / 秒
}

// Config 注册表根对象（providers.json）。
type Config struct {
	SchemaVersion int                 `json:"schema_version"`
	Providers     map[string]Provider `json:"providers"`
	Models        map[string]Model    `json:"models"`
	Aliases       map[string]string   `json:"aliases"` // 业务别名 → 模型 key
}

// ParseConfig 解析并校验注册表。
func ParseConfig(b []byte) (*Config, error) {
	var c Config
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("ai: 注册表不是合法 JSON: %w", err)
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

// LoadConfig 从文件加载注册表。
func LoadConfig(path string) (*Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("ai: 读取注册表 %s: %w", path, err)
	}
	c, err := ParseConfig(b)
	if err != nil {
		return nil, fmt.Errorf("ai: %s: %w", path, err)
	}
	return c, nil
}

// Validate 校验引用完整性与能力合法性（启动期失败优于运行期惊喜）。
func (c *Config) Validate() error {
	if len(c.Models) == 0 {
		return fmt.Errorf("ai: 注册表 models 为空")
	}
	for name, p := range c.Providers {
		if strings.TrimSpace(p.Protocol) == "" {
			return fmt.Errorf("ai: provider %q 缺 protocol", name)
		}
		if strings.TrimSpace(p.BaseURL) == "" {
			return fmt.Errorf("ai: provider %q 缺 base_url", name)
		}
	}
	for name, m := range c.Models {
		if _, ok := c.Providers[m.Provider]; !ok {
			return fmt.Errorf("ai: model %q 指向未定义的 provider %q", name, m.Provider)
		}
		if strings.TrimSpace(m.Model) == "" {
			return fmt.Errorf("ai: model %q 缺 model 字段", name)
		}
		if len(m.Capabilities) == 0 {
			return fmt.Errorf("ai: model %q 未声明 capabilities", name)
		}
		for _, cap := range m.Capabilities {
			if !ValidCapability(Capability(cap)) {
				return fmt.Errorf("ai: model %q 声明了未知能力 %q", name, cap)
			}
		}
	}
	for alias, target := range c.Aliases {
		if _, ok := c.Models[target]; !ok {
			return fmt.Errorf("ai: alias %q 指向未定义的模型 %q", alias, target)
		}
	}
	return nil
}

// Resolve 把「别名或模型 key + 能力」解析为具体模型与供应商。
//
// model 为空时按能力取别名（aliases.text 等）；别名再映射到模型 key。
func (c *Config) Resolve(model string, cap Capability) (Model, Provider, string, error) {
	key := strings.TrimSpace(model)
	if key == "" {
		key = c.Aliases[string(cap)]
	}
	if target, ok := c.Aliases[key]; ok {
		key = target
	}
	if key == "" {
		return Model{}, Provider{}, "", &Error{
			Kind:   KindCapabilityMismatch,
			Detail: fmt.Sprintf("没有为能力 %q 配置默认别名（aliases.%s）", cap, cap),
		}
	}
	m, ok := c.Models[key]
	if !ok {
		return Model{}, Provider{}, "", &Error{
			Kind:   KindCapabilityMismatch,
			Model:  key,
			Detail: fmt.Sprintf("未登记的模型 %q", key),
		}
	}
	if !c.Supports(m, cap) {
		return Model{}, Provider{}, "", &Error{
			Kind:   KindCapabilityMismatch,
			Model:  key,
			Detail: fmt.Sprintf("模型 %q 只声明了 %v，不支持 %q", key, m.Capabilities, cap),
		}
	}
	p, ok := c.Providers[m.Provider]
	if !ok {
		return Model{}, Provider{}, "", fmt.Errorf("ai: 模型 %q 的 provider %q 未定义", key, m.Provider)
	}
	return m, p, key, nil
}

// Supports 判断模型是否声明了某能力。
func (c *Config) Supports(m Model, cap Capability) bool {
	for _, x := range m.Capabilities {
		if x == string(cap) {
			return true
		}
	}
	return false
}

// APIKey 解析供应商密钥：显式 overrides > provider.api_key > 环境变量。
//
// ★ 只在装配/调用时读环境变量，不落盘、不打日志。
func (c *Config) APIKey(p Provider, overrides map[string]string) string {
	if v := strings.TrimSpace(overrides[p.APIKeyEnv]); v != "" && p.APIKeyEnv != "" {
		return v
	}
	if v := strings.TrimSpace(overrides[p.Protocol]); v != "" {
		return v
	}
	if strings.TrimSpace(p.APIKey) != "" {
		return p.APIKey
	}
	if p.APIKeyEnv != "" {
		return strings.TrimSpace(os.Getenv(p.APIKeyEnv))
	}
	return ""
}

// ModelKeys 全部模型 key（排序，供 CLI/文档展示）。
func (c *Config) ModelKeys() []string {
	out := make([]string, 0, len(c.Models))
	for k := range c.Models {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// CapabilityList 某个模型的能力列表（排序）。
func (c *Config) CapabilityList(m Model) []string {
	out := append([]string(nil), m.Capabilities...)
	sort.Strings(out)
	return out
}
