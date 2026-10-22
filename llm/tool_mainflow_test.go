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

// TestToolCallFlow 工具调用主流程：声明工具 → 模型返回 tool_calls → 回喂结果。
//
// 一条命令：go test ./llm/ -run TestToolCallFlow -v
func TestToolCallFlow(t *testing.T) {
	t.Run("模型返回 tool_calls 不算空输出", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)

			// 工具声明必须原样发出（缺了模型永远不会调用）
			tools, _ := body["tools"].([]any)
			if len(tools) != 1 {
				t.Errorf("tools 未发送，got %v", body["tools"])
			} else if fn := tools[0].(map[string]any)["function"].(map[string]any); fn["name"] != "probe_segment" {
				t.Errorf("工具名不对: %v", fn["name"])
			}
			if body["tool_choice"] != "auto" {
				t.Errorf("tool_choice 未透传: %v", body["tool_choice"])
			}

			// 典型工具调用轮次：content 为 null
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model": "deepseek-chat",
				"choices": []any{map[string]any{
					"message": map[string]any{
						"content": nil,
						"tool_calls": []any{map[string]any{
							"id":   "call_1",
							"type": "function",
							"function": map[string]any{
								"name":      "probe_segment",
								"arguments": `{"id":"旁白/l_1"}`,
							},
						}},
					},
					"finish_reason": "tool_calls",
				}},
				"usage": map[string]any{"prompt_tokens": 20, "completion_tokens": 8},
			})
		}))
		defer srv.Close()

		c := NewClient(Config{BaseURL: srv.URL, APIKey: "k", Model: "deepseek-chat", Timeout: Duration(time.Second)})
		resp, err := c.Complete(context.Background(), Request{
			Messages:   []Message{Text(RoleUser, "开始混音")},
			Tools:      []Tool{Func("probe_segment", "查时长", map[string]any{"type": "object"})},
			ToolChoice: "auto",
		})
		if err != nil {
			t.Fatalf("工具调用被误判为错误: %v", err)
		}
		if len(resp.ToolCalls) != 1 {
			t.Fatalf("tool_calls 未解析: %+v", resp.ToolCalls)
		}
		call := resp.ToolCalls[0]
		if call.ID != "call_1" || call.Function.Name != "probe_segment" ||
			call.Function.Arguments != `{"id":"旁白/l_1"}` {
			t.Fatalf("工具调用字段丢失: %+v", call)
		}
		if resp.FinishReason != "tool_calls" {
			t.Errorf("finish_reason 未透传: %q", resp.FinishReason)
		}
		// 工具轮次正文为空是正常的：调用方不该把它当"模型没答"
		if resp.Content != "" {
			t.Errorf("正文应为空，got %q", resp.Content)
		}
	})

	t.Run("工具结果消息带 tool_call_id", func(t *testing.T) {
		var got map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&got)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{
					"message":       map[string]any{"content": "混好了"},
					"finish_reason": "stop",
				}},
			})
		}))
		defer srv.Close()

		c := NewClient(Config{BaseURL: srv.URL, Model: "x", Timeout: Duration(time.Second)})
		_, err := c.Complete(context.Background(), Request{
			Messages: []Message{
				Text(RoleUser, "开始"),
				AssistantToolCalls("", []ToolCall{{
					ID: "call_1", Type: "function",
					Function: FunctionCall{Name: "probe_segment", Arguments: `{"id":"a"}`},
				}}),
				ToolResult("call_1", `{"audio_sec":1.5}`),
			},
		})
		if err != nil {
			t.Fatalf("Complete: %v", err)
		}

		msgs := got["messages"].([]any)
		asst := msgs[1].(map[string]any)
		if _, ok := asst["tool_calls"]; !ok {
			t.Fatalf("assistant 的 tool_calls 丢了: %v", asst)
		}
		toolMsg := msgs[2].(map[string]any)
		if toolMsg["role"] != "tool" || toolMsg["tool_call_id"] != "call_1" {
			t.Fatalf("tool 结果消息形状不对: %v", toolMsg)
		}
		if toolMsg["content"] != `{"audio_sec":1.5}` {
			t.Fatalf("tool 结果内容被改写: %v", toolMsg["content"])
		}
	})
}

// TestToolMessageRoundTrip 账本回读：带 tool_calls 的消息落盘再读回，
// 工具字段不能丢（丢了观测页只看到一次"空输出"的调用）。
func TestToolMessageRoundTrip(t *testing.T) {
	raw := []byte(`{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"mix","arguments":"{}"}}]}`)
	var m Message
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if len(m.ToolCalls) != 1 || m.ToolCalls[0].Function.Name != "mix" {
		t.Fatalf("tool_calls 回读丢失: %+v", m)
	}
	back, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	if !strings.Contains(string(back), `"tool_calls"`) {
		t.Fatalf("回写丢了 tool_calls: %s", back)
	}

	// 纯文本消息形状不变（回归保护）
	plain, _ := json.Marshal(Text(RoleUser, "hi"))
	if string(plain) != `{"role":"user","content":"hi"}` {
		t.Fatalf("纯文本消息形状变了: %s", plain)
	}
}
