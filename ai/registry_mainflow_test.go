package ai_test

import (
	"testing"

	"github.com/cdisesx/gollm/ai"
)

const cfgJSON = `{
  "schema_version": 2,
  "providers": {
    "ds":   { "protocol": "openai",    "base_url": "https://api.deepseek.com/v1", "api_key_env": "DS_KEY", "timeout": "90s" },
    "dash": { "protocol": "dashscope", "base_url": "https://dashscope.aliyuncs.com", "api_key_env": "DASH_KEY" }
  },
  "models": {
    "text.fast":   { "provider": "ds",   "model": "deepseek-chat", "capabilities": ["text"],  "features": ["json_mode"] },
    "text.vision": { "provider": "dash", "model": "qwen3-vl-plus", "capabilities": ["text"],  "features": ["vision"] },
    "image.std":   { "provider": "dash", "model": "qwen-image",    "capabilities": ["image"], "params": {"size": "1024*1024"}, "price_per_unit": 0.1, "unit": "张" },
    "speech.voice":{ "provider": "dash", "model": "cosyvoice-v3.5-plus", "capabilities": ["speech"], "features": ["synth","design","clone"] }
  },
  "aliases": { "text": "text.fast", "image": "image.std", "speech": "speech.voice" }
}`

func mustConfig(t *testing.T) *ai.Config {
	t.Helper()
	c, err := ai.ParseConfig([]byte(cfgJSON))
	if err != nil {
		t.Fatalf("ParseConfig: %v", err)
	}
	return c
}

// TestRegistryResolve 别名 / 能力 / 供应商解析。
func TestRegistryResolve(t *testing.T) {
	c := mustConfig(t)

	// 空名 → 按能力取别名
	m, p, key, err := c.Resolve("", ai.CapText)
	if err != nil || key != "text.fast" || m.Model != "deepseek-chat" || p.Protocol != "openai" {
		t.Fatalf("默认文本解析不符: %+v %+v %s %v", m, p, key, err)
	}

	// 别名 → 目标
	m, _, key, err = c.Resolve("image", ai.CapImage)
	if err != nil || key != "image.std" || m.PricePerUnit != 0.1 || m.Unit != "张" {
		t.Fatalf("别名解析不符: %+v %s %v", m, key, err)
	}

	// 能力不匹配：text.fast 不支持 image
	if _, _, _, err := c.Resolve("text.fast", ai.CapImage); err == nil {
		t.Fatal("能力不匹配应报错")
	} else if e, ok := ai.As(err); !ok || e.Kind != ai.KindCapabilityMismatch {
		t.Fatalf("错误分类不符: %v", err)
	}

	// 未登记模型：按能力回落到 aliases 的默认模型（业务计费项与厂商模型解耦）
	m2, _, key2, err := c.Resolve("model.nope", ai.CapText)
	if err != nil {
		t.Fatalf("未登记模型应回落到默认文本模型，实际报错: %v", err)
	}
	if key2 != "text.fast" || m2.Model != "deepseek-chat" {
		t.Fatalf("回落目标不符: key=%s model=%s", key2, m2.Model)
	}

	// 没有该能力默认别名时，未登记模型必须报错（不能瞎猜）
	// 该配置里 video 没有 aliases 默认项，正好用来验证「无法回落就报错」
	if _, _, _, err := c.Resolve("model.nope", ai.CapVideo); err == nil {
		t.Fatal("无默认别名时未登记模型应报错")
	}
}

// TestRegistryValidate 引用完整性校验。
func TestRegistryValidate(t *testing.T) {
	cases := []struct{ name, body string }{
		{"provider 缺失", `{"providers":{},"models":{"m":{"provider":"x","model":"m","capabilities":["text"]}}}`},
		{"能力非法", `{"providers":{"p":{"protocol":"openai","base_url":"u"}},"models":{"m":{"provider":"p","model":"m","capabilities":["telepathy"]}}}`},
		{"别名指向缺失", `{"providers":{"p":{"protocol":"openai","base_url":"u"}},"models":{"m":{"provider":"p","model":"m","capabilities":["text"]}},"aliases":{"text":"nope"}}`},
		{"缺 base_url", `{"providers":{"p":{"protocol":"openai"}},"models":{"m":{"provider":"p","model":"m","capabilities":["text"]}}}`},
		{"模型为空", `{"providers":{"p":{"protocol":"openai","base_url":"u"}},"models":{}}`},
	}
	for _, c := range cases {
		if _, err := ai.ParseConfig([]byte(c.body)); err == nil {
			t.Fatalf("%s: 应校验失败", c.name)
		}
	}
}

// TestAPIKeyResolution 密钥优先级：overrides > provider.api_key > 环境变量。
func TestAPIKeyResolution(t *testing.T) {
	c := mustConfig(t)
	p := c.Providers["ds"] // api_key_env=DS_KEY，无显式 key

	t.Setenv("DS_KEY", "from-env")
	if got := c.APIKey(p, nil); got != "from-env" {
		t.Fatalf("环境变量取值失败: %q", got)
	}
	if got := c.APIKey(p, map[string]string{"DS_KEY": "override"}); got != "override" {
		t.Fatalf("override 未生效: %q", got)
	}
	if got := c.APIKey(p, map[string]string{"openai": "by-protocol"}); got != "by-protocol" {
		t.Fatalf("按协议覆盖未生效: %q", got)
	}

	p.APIKey = "literal"
	if got := c.APIKey(p, nil); got != "literal" {
		t.Fatalf("显式 key 未生效: %q", got)
	}
}

// TestModelList 注册表摘要（CLI 用）。
func TestModelList(t *testing.T) {
	c := mustConfig(t)
	keys := c.ModelKeys()
	if len(keys) != 4 || keys[0] != "image.std" {
		t.Fatalf("模型列表不符: %v", keys)
	}
	if got := c.CapabilityList(c.Models["speech.voice"]); len(got) != 1 || got[0] != "speech" {
		t.Fatalf("能力列表不符: %v", got)
	}
}
