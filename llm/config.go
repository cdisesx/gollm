package llm

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"
)

// ============================================================================
// 统一配置
// ============================================================================

// Duration 支持 JSON 反序列化的时长（写 "30s" / "1m"）。
// 空串/零值反序列化为 0，由 NewClient 用默认超时兜底。
type Duration time.Duration

// UnmarshalJSON 解析 "30s" 这类字符串；也接受数字（纳秒）。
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
	var n int64
	if err := json.Unmarshal(b, &n); err == nil {
		*d = Duration(n)
		return nil
	}
	return fmt.Errorf("llm: 无法解析时长 %q（应为如 \"30s\"）", s)
}

// Std 转回 time.Duration。
func (d Duration) Std() time.Duration { return time.Duration(d) }

// Config 单模型客户端配置。全部来自配置文件/环境变量，禁止硬编码密钥。
type Config struct {
	BaseURL string   `json:"base_url"` // 例如 https://api.example.com/v1（不含 /chat/completions）
	APIKey  string   `json:"api_key"`
	Model   string   `json:"model"`
	Timeout Duration `json:"timeout,omitempty"` // 0 = 默认 60s

	// ---- 以下为「每次请求的默认值」，可在 Request 中覆盖 ----
	// DisableThinking 默认关闭思考（deepseek 系）。
	DisableThinking bool `json:"disable_thinking,omitempty"`
	// EnableThinking 显式开关思考（qwen 系）；nil = 用服务端默认。
	EnableThinking *bool `json:"enable_thinking,omitempty"`
	// MaxTokens 默认输出上限；0 = 服务端默认。
	MaxTokens int `json:"max_tokens,omitempty"`
	// Temperature 默认采样温度；nil = 不传。
	Temperature *float64 `json:"temperature,omitempty"`
}

// Validate 校验必填项，返回错误（供启动期调用，避免带坏配置跑）。
func (c Config) Validate() error {
	if strings.TrimSpace(c.BaseURL) == "" {
		return fmt.Errorf("llm: base_url 不能为空")
	}
	if strings.TrimSpace(c.Model) == "" {
		return fmt.Errorf("llm: model 不能为空")
	}
	return nil
}

// NewClientFromConfig 从 Config 创建客户端（等价于 NewClient(cfg)，
// 但额外做 Validate 校验）。
func NewClientFromConfig(cfg Config) (*Client, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return NewClient(cfg), nil
}

// ============================================================================
// 多模型注册表（统一管理一个进程里的多个模型客户端）
// ============================================================================

// Registry 命名模型集合。一个进程常同时有文本模型、视觉模型等，
// 各自单价不同、参数不同，用名字统一取用。
type Registry struct {
	clients map[string]*Client
	def     string
	names   []string
}

// NewRegistry 构造注册表。def 为默认模型名（可空）。
func NewRegistry(def string) *Registry {
	return &Registry{clients: map[string]*Client{}, def: def}
}

// Add 注册一个命名客户端（覆盖同名旧客户端）。
func (r *Registry) Add(name string, c *Client) {
	if r.clients == nil {
		r.clients = map[string]*Client{}
	}
	r.clients[name] = c
	r.names = append(r.names, name)
}

// Client 按名取客户端；空名取默认客户端。
func (r *Registry) Client(name string) (*Client, error) {
	if name == "" {
		name = r.def
	}
	c, ok := r.clients[name]
	if !ok {
		return nil, fmt.Errorf("llm: 未注册的模型客户端 %q", name)
	}
	return c, nil
}

// Names 全部已注册名（按注册顺序）。
func (r *Registry) Names() []string { return append([]string(nil), r.names...) }

// ============================================================================
// 从 JSON 文件加载多模型配置
// ============================================================================

// RegistryConfig 配置文件结构（llm.json）。
//
// 示例：
//
//	{
//	  "default": "text",
//	  "models": {
//	    "text":   { "base_url": "https://api.example.com/v1", "api_key": "...", "model": "gpt-4o-mini", "json_mode": true },
//	    "vision": { "base_url": "https://api.example.com/v1", "api_key": "...", "model": "gpt-4o" }
//	  }
//	}
type RegistryConfig struct {
	Default string            `json:"default"` // 默认模型名
	Models  map[string]Config `json:"models"`  // 名字 → 配置
}

// LoadRegistry 从 JSON 文件加载多模型注册表。文件不存在返回错误。
func LoadRegistry(path string) (*Registry, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("llm: 读取配置文件失败: %w", err)
	}
	return ParseRegistry(b)
}

// ParseRegistry 从 JSON 字节解析多模型注册表。
func ParseRegistry(b []byte) (*Registry, error) {
	var rc RegistryConfig
	if err := json.Unmarshal(b, &rc); err != nil {
		return nil, fmt.Errorf("llm: 配置不是合法 JSON: %w", err)
	}
	if len(rc.Models) == 0 {
		return nil, fmt.Errorf("llm: 配置 models 为空")
	}
	reg := NewRegistry(rc.Default)
	for name, cfg := range rc.Models {
		if err := cfg.Validate(); err != nil {
			return nil, fmt.Errorf("llm: 模型 %q 配置非法: %w", name, err)
		}
		reg.Add(name, NewClient(cfg))
	}
	if _, err := reg.Client(""); err != nil && rc.Default != "" {
		return nil, fmt.Errorf("llm: default 指向未定义的模型 %q", rc.Default)
	}
	return reg, nil
}
