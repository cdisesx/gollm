package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// TestMainFlow 主流程测试：用 httptest 模拟 OpenAI 兼容服务，验证
// 「发消息 → 收文本 → 分类错误」全链路 + 围栏剥离 + 缓存命中收敛。
// 零业务耦合：一条命令 go test ./llm/ -run TestMainFlow -v 直接执行。
func TestMainFlow(t *testing.T) {
	t.Run("成功返回并剥离围栏", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			// 断言请求体键名（小写 role/content）
			msgs := body["messages"].([]any)
			first := msgs[0].(map[string]any)
			if _, ok := first["Role"]; ok {
				t.Errorf("消息键名应为小写 role，实为大写 Role")
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model": "gpt-4o-mini",
				"choices": []any{map[string]any{
					"message": map[string]any{"content": "```json\n{\"ok\":true}\n```"},
				}},
				"usage": map[string]any{
					"prompt_tokens":     10,
					"completion_tokens": 5,
				},
			})
		}))
		defer srv.Close()

		c := NewClient(Config{BaseURL: srv.URL, APIKey: "k", Model: "gpt-4o-mini", Timeout: Duration(time.Second)})
		resp, err := c.Complete(context.Background(), Request{
			Messages: []Message{Text(RoleUser, "hi")},
			JSONMode: true,
		})
		if err != nil {
			t.Fatalf("Complete 返回错误: %v", err)
		}
		if resp.Content != `{"ok":true}` {
			t.Errorf("围栏未剥离：got %q", resp.Content)
		}
		if resp.PromptTokens != 10 || resp.CompletionTokens != 5 {
			t.Errorf("token 解析错误: %+v", resp)
		}
	})

	t.Run("HTTP 400 归 bad_contract", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(400)
			_, _ = w.Write([]byte(`{"error":"bad model"}`))
		}))
		defer srv.Close()

		c := NewClient(Config{BaseURL: srv.URL, Model: "x", Timeout: Duration(time.Second)})
		_, err := c.Complete(context.Background(), Request{Messages: []Message{Text(RoleUser, "hi")}})
		ce := AsCallError(err)
		if ce == nil || ce.Kind != KindBadContract {
			t.Errorf("期望 bad_contract，got %v", err)
		}
	})

	t.Run("空内容归 empty_output", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{"message": map[string]any{"content": "   "}}},
			})
		}))
		defer srv.Close()

		c := NewClient(Config{BaseURL: srv.URL, Model: "x", Timeout: Duration(time.Second)})
		_, err := c.Complete(context.Background(), Request{Messages: []Message{Text(RoleUser, "hi")}})
		ce := AsCallError(err)
		if ce == nil || ce.Kind != KindEmptyOutput {
			t.Errorf("期望 empty_output，got %v", err)
		}
	})

	t.Run("缓存命中数不超过输入总数", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{"message": map[string]any{"content": "ok"}}},
				"usage": map[string]any{
					"prompt_tokens":           10,
					"completion_tokens":       1,
					"prompt_cache_hit_tokens": 99, // 异常口径
				},
			})
		}))
		defer srv.Close()

		c := NewClient(Config{BaseURL: srv.URL, Model: "x", Timeout: Duration(time.Second)})
		resp, err := c.Complete(context.Background(), Request{Messages: []Message{Text(RoleUser, "hi")}})
		if err != nil {
			t.Fatalf("Complete 返回错误: %v", err)
		}
		if resp.CacheHitTokens != 10 {
			t.Errorf("缓存命中应被 clamp 到 10，got %d", resp.CacheHitTokens)
		}
	})
}
