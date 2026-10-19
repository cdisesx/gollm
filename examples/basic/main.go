// 最小可运行示例：统一配置 → 创建客户端 → 记账包装 → 调用 → 查统计。
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/cdisesx/gollm/llm"
	"github.com/cdisesx/gollm/llmjournal"
)

func main() {
	ctx := context.Background()

	// ========================================================================
	// 一、统一化配置：一份 JSON 管理多个模型客户端
	// ========================================================================
	cfgJSON := `{
	  "default": "text",
	  "models": {
	    "text":   { "base_url": "https://api.example.com/v1", "api_key": "sk-xxx", "model": "gpt-4o-mini", "disable_thinking": true },
	    "vision": { "base_url": "https://api.example.com/v1", "api_key": "sk-xxx", "model": "gpt-4o" }
	  }
	}`
	reg, err := llm.ParseRegistry([]byte(cfgJSON))
	if err != nil {
		fmt.Fprintln(os.Stderr, "解析配置失败:", err)
		os.Exit(1)
	}
	textClient, _ := reg.Client("text") // 或 reg.Client("") 取默认

	// ========================================================================
	// 二、用量监控：Recorder 包装客户端（token 计数 + 成本账 + 落盘日记）
	// ========================================================================
	enabled, _ := llmjournal.ParseSwitch(os.Getenv("LLM_LOG"))
	rec := llmjournal.NewRecorder(llmjournal.Config{
		Enabled:   enabled,
		Dir:       os.Getenv("LLM_LOG_DIR"),
		PriceFile: os.Getenv("LLM_PRICES_FILE"), // 缺省用内置空表，成本记 0 并标 unpriced
	})
	defer rec.Close()

	// 启动日志要打印降级/告警（不静默）
	if w := rec.SetupWarning(); w != "" {
		fmt.Fprintln(os.Stderr, "⚠️", w)
	}
	if w := rec.PriceWarning(); w != "" {
		fmt.Fprintln(os.Stderr, "⚠️", w)
	}

	journal, err := rec.Wrap("gpt-4o-mini", textClient)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	// ========================================================================
	// 三、调用：打场景标注（走 ctx，不进业务契约）
	// ========================================================================
	ctx = llmjournal.WithMeta(ctx, llmjournal.Meta{Scenario: "summarize", SessionID: "demo"})

	resp, err := journal.Complete(ctx, llm.Request{
		Messages: []llm.Message{
			llm.Text(llm.RoleSystem, "你是摘要助手。"),
			llm.Text(llm.RoleUser, "请用一句话总结：Go 是一门编译型语言。"),
		},
		JSONMode: true,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "调用失败:", err)
		os.Exit(1)
	}
	fmt.Println("回复:", resp.Content)
	fmt.Printf("token: %d in / %d out，成本 ¥%.6f\n",
		resp.PromptTokens, resp.CompletionTokens, 0.0)

	// ========================================================================
	// 四、查统计（进程内累计 + 落盘日记聚合）
	// ========================================================================
	st := rec.Stats()
	b, _ := json.MarshalIndent(st, "", "  ")
	fmt.Println("累计统计:", string(b))

	if ov, err := rec.Overview(time.Now(), "today"); err == nil {
		b, _ = json.MarshalIndent(ov, "", "  ")
		fmt.Println("今日总览:", string(b))
	}
}
