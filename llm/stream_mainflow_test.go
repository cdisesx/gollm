package llm_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/cdisesx/gollm/llm"
)

// TestStream 覆盖流式补全主流程：
//   - 必须真的带上 stream=true（否则服务端返回整包 JSON，前端看不到"逐字"效果）；
//   - 每个 data: 块要按顺序回调；
//   - 最后一块的 usage 必须被采纳（流式拿不到 token 就没法按量结算）。
func TestStream(t *testing.T) {
	var gotStream bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &body)
		gotStream, _ = body["stream"].(bool)

		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		for _, piece := range []string{"你", "好", "，", "世界"} {
			_, _ = io.WriteString(w, `data: {"model":"m1","choices":[{"delta":{"content":"`+piece+`"}}]}`+"\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		// 末尾 usage 块（choices 为空是协议允许的）
		_, _ = io.WriteString(w, `data: {"model":"m1","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":4}}`+"\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	c := llm.NewClient(llm.Config{BaseURL: srv.URL, Model: "m1", APIKey: "k"})

	var got []string
	resp, err := c.Stream(context.Background(), llm.Request{
		Messages: []llm.Message{llm.Text(llm.RoleUser, "说你好")},
	}, func(delta string) error {
		got = append(got, delta)
		return nil
	})
	if err != nil {
		t.Fatalf("流式调用失败: %v", err)
	}
	if !gotStream {
		t.Fatal("请求未带 stream=true")
	}
	if strings.Join(got, "") != "你好，世界" {
		t.Fatalf("回调内容不对: %v", got)
	}
	if resp.Content != "你好，世界" {
		t.Fatalf("聚合内容不对: %q", resp.Content)
	}
	if resp.CompletionTokens != 4 || resp.PromptTokens != 12 {
		t.Fatalf("usage 未采纳: prompt=%d completion=%d", resp.PromptTokens, resp.CompletionTokens)
	}
}

// TestStreamEmpty 全是空块时必须报 empty_output，而不是返回空字符串让上游当成功。
func TestStreamEmpty(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()

	c := llm.NewClient(llm.Config{BaseURL: srv.URL, Model: "m1"})
	_, err := c.Stream(context.Background(), llm.Request{
		Messages: []llm.Message{llm.Text(llm.RoleUser, "hi")},
	}, func(string) error { return nil })
	if err == nil {
		t.Fatal("空流应当报错")
	}
	ce := llm.AsCallError(err)
	if ce == nil || ce.Kind != llm.KindEmptyOutput {
		t.Fatalf("错误类型不对: %v", err)
	}
}
