package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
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

// TestMessageRoundTrip 消息的 JSON 往返：纯文本保持字符串、多模态还原成块数组。
//
// ★ 后者是账本回读的关键：日记把请求原样落盘，带图消息的 content 是数组；
//
//	UnmarshalJSON 缺失时整行解析失败，调用方只能当坏行跳过 —— 于是
//	「日志里有、观测页没有」这种最难查的不一致就出现了。
func TestMessageRoundTrip(t *testing.T) {
	// 纯文本：线上报文必须仍是 "content":"..."，一个字节都不变
	raw, err := json.Marshal(Text(RoleUser, "你好"))
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	if string(raw) != `{"role":"user","content":"你好"}` {
		t.Fatalf("纯文本消息形状变了: %s", raw)
	}
	var plain Message
	if err := json.Unmarshal(raw, &plain); err != nil {
		t.Fatalf("Unmarshal 纯文本: %v", err)
	}
	if plain.Content != "你好" || len(plain.Parts) != 0 {
		t.Fatalf("纯文本回读异常: %+v", plain)
	}

	// 多模态：数组 content → Parts（图片块必须带 URL）
	multi := []byte(`{"role":"user","content":[{"type":"text","text":"这是什么"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}`)
	var got Message
	if err := json.Unmarshal(multi, &got); err != nil {
		t.Fatalf("Unmarshal 多模态: %v", err)
	}
	if got.Content != "" || len(got.Parts) != 2 {
		t.Fatalf("多模态回读异常: %+v", got)
	}
	if got.Parts[0].Text != "这是什么" || got.Parts[1].ImageURL == nil ||
		got.Parts[1].ImageURL.URL != "data:image/png;base64,AAA" {
		t.Fatalf("内容块丢失: %+v", got.Parts)
	}
	// 再序列化必须还是块数组（不能退化成空字符串 content）
	back, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("Marshal 回写: %v", err)
	}
	if !strings.Contains(string(back), `"image_url"`) {
		t.Fatalf("回写丢了图片块: %s", back)
	}
}

// TestModelOverride 请求级模型覆盖：Model 非空时请求体用它的值。
//
// 这条能力是多厂商/多模型切换的地基：运营在后台改「这个计费项用哪个模型」，
// 若请求体仍固定发装配时的模型名，后台配置就是假的——改了不生效且不报错。
func TestModelOverride(t *testing.T) {
	var gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		gotModel, _ = body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}`))
	}))
	defer srv.Close()

	c := NewClient(Config{BaseURL: srv.URL, APIKey: "k", Model: "default-model", Timeout: Duration(5 * time.Second)})

	// ① 不传 Model → 用装配默认
	if _, err := c.Complete(context.Background(), Request{Messages: []Message{Text(RoleUser, "hi")}}); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if gotModel != "default-model" {
		t.Fatalf("未覆盖时应使用默认模型，实际 %q", gotModel)
	}

	// ② 传 Model → 覆盖
	if _, err := c.Complete(context.Background(), Request{
		Model:    "ep-20250101-xxxxx",
		Messages: []Message{Text(RoleUser, "hi")},
	}); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if gotModel != "ep-20250101-xxxxx" {
		t.Fatalf("请求级 Model 未生效，实际 %q", gotModel)
	}
}
