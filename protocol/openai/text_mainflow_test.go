package openai_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/cdisesx/gollm/ai"
	"github.com/cdisesx/gollm/llm"
	"github.com/cdisesx/gollm/protocol/openai"
)

func TestTextAdapterMapping(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("路径不符: %s", r.URL.Path)
		}
		if auth := r.Header.Get("Authorization"); auth != "Bearer test-key" {
			t.Errorf("鉴权头不符: %q", auth)
		}
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{
			"model":"deepseek-chat-v2",
			"choices":[{"message":{"content":"  {\"ok\":true}  "}}],
			"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_cache_hit_tokens":40}
		}`)
	}))
	defer srv.Close()

	lc := llm.NewClient(llm.Config{BaseURL: srv.URL, APIKey: "test-key", Model: "deepseek-chat"})
	adapter := openai.NewText(lc, "deepseek-chat")

	resp, err := adapter.Generate(context.Background(), ai.TextRequest{
		System: []string{"你是解析器"},
		Messages: []ai.Message{
			{Role: "user", Text: "看图", Images: []ai.ImageRef{{Data: []byte("PNG"), MIME: "image/png"}}},
		},
		JSONMode:        true,
		MaxTokens:       200,
		DisableThinking: true,
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}

	// 1) 响应解析：围栏/空白被剥离，模型名以供应商返回为准
	if resp.Content != `{"ok":true}` {
		t.Fatalf("content 未净化: %q", resp.Content)
	}
	if resp.Model != "deepseek-chat-v2" {
		t.Fatalf("model = %q", resp.Model)
	}
	if resp.Usage.PromptTokens != 100 || resp.Usage.CompletionTokens != 20 || resp.Usage.CacheHitTokens != 40 {
		t.Fatalf("usage 不符: %+v", resp.Usage)
	}

	// 2) 请求映射：system 在前、JSON 模式、关闭思考
	if got["model"] != "deepseek-chat" {
		t.Fatalf("model 字段: %v", got["model"])
	}
	if rf, ok := got["response_format"].(map[string]any); !ok || rf["type"] != "json_object" {
		t.Fatalf("response_format 未设置: %v", got["response_format"])
	}
	if th, ok := got["thinking"].(map[string]any); !ok || th["type"] != "disabled" {
		t.Fatalf("thinking 未关闭: %v", got["thinking"])
	}
	msgs, _ := got["messages"].([]any)
	if len(msgs) != 2 {
		t.Fatalf("消息条数 %d", len(msgs))
	}
	first, _ := msgs[0].(map[string]any)
	if first["role"] != "system" || first["content"] != "你是解析器" {
		t.Fatalf("system 消息不符: %v", first)
	}

	// 3) 多模态：content 必须是数组，且含 data URI 图片块
	second, _ := msgs[1].(map[string]any)
	parts, ok := second["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("多模态 content 结构不符: %v", second["content"])
	}
	imgPart, _ := parts[1].(map[string]any)
	if imgPart["type"] != "image_url" {
		t.Fatalf("图片块类型: %v", imgPart["type"])
	}
	iu, _ := imgPart["image_url"].(map[string]any)
	if !strings.HasPrefix(iu["url"].(string), "data:image/png;base64,") {
		t.Fatalf("图片未转 data URI: %v", iu["url"])
	}
}

func TestTextAdapterErrorMapping(t *testing.T) {
	cases := []struct {
		status int
		want   ai.ErrorKind
	}{
		{429, ai.KindRateLimited},
		{401, ai.KindAuth},
		{400, ai.KindBadContract},
		{500, ai.KindServiceFault},
	}
	for _, c := range cases {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(c.status)
			_, _ = io.WriteString(w, `{"error":{"message":"boom"}}`)
		}))
		lc := llm.NewClient(llm.Config{BaseURL: srv.URL, APIKey: "k", Model: "m"})
		_, err := openai.NewText(lc, "m").Generate(context.Background(), ai.TextRequest{
			Messages: []ai.Message{{Role: "user", Text: "hi"}},
		})
		srv.Close()

		if err == nil {
			t.Fatalf("status %d: 应返回错误", c.status)
		}
		if got := ai.KindOf(err); got != c.want {
			t.Fatalf("status %d: kind=%s, want %s（err=%v）", c.status, got, c.want, err)
		}
	}
}

// TestTextAdapterRejectsLocalPath 协议层不读文件：本地路径必须由宿主先转成 Data/URL。
func TestTextAdapterRejectsLocalPath(t *testing.T) {
	lc := llm.NewClient(llm.Config{BaseURL: "http://127.0.0.1:1", APIKey: "k", Model: "m"})
	_, err := openai.NewText(lc, "m").Generate(context.Background(), ai.TextRequest{
		Messages: []ai.Message{{Role: "user", Images: []ai.ImageRef{{Path: "C:/x.png"}}}},
	})
	if err == nil || ai.KindOf(err) != ai.KindUnsupported {
		t.Fatalf("本地路径应报 unsupported: %v", err)
	}
}
