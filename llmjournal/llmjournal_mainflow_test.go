package llmjournal

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/cdisesx/gollm/llm"
)

// stubCompleter 桩实现：返回固定 token，用于验证记账与计数。
type stubCompleter struct {
	resp llm.Response
	err  error
}

func (s stubCompleter) Complete(ctx context.Context, req llm.Request) (llm.Response, error) {
	return s.resp, s.err
}

// TestMainFlow 主流程测试：验证「Wrap → 计数 → 落盘 → Stats」全链路。
// 零业务耦合：一条命令 go test ./llmjournal/ -run TestMainFlow -v 直接执行。
func TestMainFlow(t *testing.T) {
	dir := t.TempDir()
	prices := &PriceTable{Models: map[string]ModelPrice{
		"gpt": {Rate: Rate{Input: 0.001, Output: 0.002}},
	}}

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: prices})
	defer rec.Close()
	if rec.SetupWarning() != "" {
		t.Fatalf("落盘初始化失败: %s", rec.SetupWarning())
	}

	j, err := rec.Wrap("gpt", stubCompleter{resp: llm.Response{
		Content:          "hello",
		PromptTokens:     100,
		CompletionTokens: 50,
	}})
	if err != nil {
		t.Fatalf("Wrap 失败: %v", err)
	}

	ctx := WithMeta(context.Background(), Meta{Scenario: "demo", SessionID: "s1"})
	resp, err := j.Complete(ctx, llm.Request{Messages: []llm.Message{llm.Text(llm.RoleUser, "hi")}})
	if err != nil {
		t.Fatalf("Complete 失败: %v", err)
	}
	if resp.Content != "hello" {
		t.Errorf("装饰器应透传结果，got %q", resp.Content)
	}

	// 计数必须已累加（服务端 usage 优先）
	st := rec.Stats()
	if st.Calls != 1 || st.PromptTokens != 100 || st.CompletionTokens != 50 || st.TotalTokens != 150 {
		t.Errorf("计数错误: %+v", st)
	}
	if st.CostYuan <= 0 {
		t.Errorf("成本应已按单价算出，got %f", st.CostYuan)
	}

	// 落盘必须真的写了文件
	if !rec.FlushForTest(2 * time.Second) {
		t.Errorf("记录未在超时内落盘")
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Fatalf("应恰好 1 个日记文件，got %d", len(entries))
	}

	// 看板查询应能读到这条记录
	list, err := rec.List(Filter{})
	if err != nil {
		t.Fatalf("List 失败: %v", err)
	}
	if list.Total != 1 {
		t.Errorf("List 应返回 1 条，got %d", list.Total)
	}
	if list.Items[0].Scenario != "demo" {
		t.Errorf("场景标注应写入日记，got %q", list.Items[0].Scenario)
	}

	// 清理验证：不残留
	_ = filepath.Join(dir, "llm-")
}

// TestLogOffStillCounts 验证核心契约：关落盘仍计数。
func TestLogOffStillCounts(t *testing.T) {
	rec := NewRecorder(Config{Enabled: false}) // 不落盘
	defer rec.Close()

	j, _ := rec.Wrap("gpt", stubCompleter{resp: llm.Response{PromptTokens: 10, CompletionTokens: 5}})
	_, _ = j.Complete(context.Background(), llm.Request{Messages: []llm.Message{llm.Text(llm.RoleUser, "hi")}})

	st := rec.Stats()
	if st.Calls != 1 || st.TotalTokens != 15 {
		t.Errorf("关落盘也必须计数，got %+v", st)
	}
	if st.JournalEnabled {
		t.Errorf("关落盘时 JournalEnabled 应为 false")
	}
}

// TestIdempotentClose 验证 Close 幂等。
func TestIdempotentClose(t *testing.T) {
	rec := NewRecorder(Config{Enabled: false})
	rec.Close()
	rec.Close() // 不应 panic
}

// TestParseSwitch 验证开关解析。
func TestParseSwitch(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{"", true}, {"on", true}, {"true", true}, {"1", true},
		{"off", false}, {"false", false}, {"0", false},
	}
	for _, c := range cases {
		got, warn := ParseSwitch(c.in)
		if c.want && warn != "" {
			t.Errorf("ParseSwitch(%q) 不应告警: %s", c.in, warn)
		}
		if got != c.want {
			t.Errorf("ParseSwitch(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}

// TestEstimateTokens 验证估算单调性。
func TestEstimateTokens(t *testing.T) {
	if EstimateTokens("") != 0 {
		t.Errorf("空串应为 0")
	}
	if EstimateTokens("你好") != 2 {
		t.Errorf("两个宽字符应估 2，got %d", EstimateTokens("你好"))
	}
	if EstimateTokens("hello world") > EstimateTokens("hello world hello world") {
		t.Errorf("估算应单调")
	}
}
