// Package aikit 把 ai 门面与具体协议适配器装配起来，给宿主一个入口。
//
// ★ 为什么单独一层：
// ai 定义契约，protocol/* 实现契约，二者互不 import（否则成环）。
// 装配（读密钥、建客户端、挂账本）放在这里，宿主只 import aikit。
package aikit

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/cdisesx/gollm/ai"
	"github.com/cdisesx/gollm/llm"
	"github.com/cdisesx/gollm/llmjournal"
	ark "github.com/cdisesx/gollm/protocol/ark"
	dashscope "github.com/cdisesx/gollm/protocol/dashscope"
	openaip "github.com/cdisesx/gollm/protocol/openai"
)

// Options 装配选项。
type Options struct {
	// Keys 显式密钥覆盖（key = provider.api_key_env 或 protocol；测试用）。
	Keys map[string]string
	// Recorder 账本。文本走 Journal 包装，图像/语音走 AddMedia/AddTTS。
	Recorder *llmjournal.Recorder
}

// New 从注册表构造能力门面。
func New(cfg *ai.Config, opts Options) (*ai.Client, error) {
	if cfg == nil {
		return nil, fmt.Errorf("aikit: 注册表为空")
	}
	options := []ai.Option{
		ai.WithKeys(opts.Keys),
		ai.WithFactory("openai", openAIFactory(opts.Recorder)),
		ai.WithFactory("dashscope", dashscopeFactory()),
		ai.WithFactory("ark", arkFactory()),
	}
	if opts.Recorder != nil {
		options = append(options, ai.WithRecorder(journalRecorder{rec: opts.Recorder}))
	}
	return ai.New(cfg, options...), nil
}

// openAIFactory OpenAI 兼容协议：文本能力。生产用 llmjournal.Journal 包装以自动记账。
func openAIFactory(rec *llmjournal.Recorder) ai.Factory {
	return func(p ai.Provider, m ai.Model, apiKey string) (ai.Bundle, error) {
		lc := llm.NewClient(llm.Config{
			BaseURL: p.BaseURL,
			APIKey:  apiKey,
			Model:   m.Model,
			Timeout: llm.Duration(p.Timeout.Std()),
		})
		var completer llm.Completer = lc
		if rec != nil {
			j, err := rec.Wrap(m.Model, lc)
			if err != nil {
				return ai.Bundle{}, fmt.Errorf("aikit: 包装账本失败（%s）: %w", m.Model, err)
			}
			completer = metaBridge{inner: j}
		}
		return ai.Bundle{Text: openaip.NewText(completer, m.Model)}, nil
	}
}

// dashscopeFactory 百炼原生协议：图像 + 视频 + 语音。
//
// ★ 文本**不在这里实现**：原生协议的端点（/api/v1/services/...）不做 chat，
// 而是另有一套 OpenAI 兼容端点（/compatible-mode/v1）。同一家厂商两个 provider
// 是正常做法，比在原生适配器里硬塞一个 chat 实现干净得多。
func dashscopeFactory() ai.Factory {
	return func(p ai.Provider, m ai.Model, apiKey string) (ai.Bundle, error) {
		c := dashscope.New(p.BaseURL, apiKey, timeoutOf(p))
		b := ai.Bundle{}
		for _, cap := range m.Capabilities {
			switch ai.Capability(cap) {
			case ai.CapImage:
				b.Image = dashscope.NewImage(c, m)
			case ai.CapVideo:
				b.Video = dashscope.NewVideo(c, m)
			case ai.CapSpeech:
				b.Speech = dashscope.NewSpeech(c, m)
				// 复刻要先把手上的音频换成供应商能取的 URL，所以语音能力
				// 天然需要上传；图像/纯文本模型不需要。
				b.Upload = dashscope.NewUploader(c)
			case ai.CapText:
				// 配错的典型症状是「模型明明存在却报不支持能力」，很难查。
				// 这里直接指出改法，而不是留给调用方猜。
				return ai.Bundle{}, fmt.Errorf(
					"aikit: %s 声明了 text 能力，但 dashscope 原生协议不实现 chat；"+
						"请为它单独配一个 protocol=openai 的 provider，base_url 用 %s/compatible-mode/v1",
					m.Model, strings.TrimRight(p.BaseURL, "/"))
			}
		}
		return b, nil
	}
}

// arkFactory 火山方舟原生协议：图像 + 视频（文本仍走 openai 协议）。
//
// ★ 与 dashscope 的分工完全对称：一家厂商两种协议，各管各的能力面。
// 这样「加一家厂商」只需加一个 provider 配置 + 这里的 factory，计费链路一行不改。
func arkFactory() ai.Factory {
	return func(p ai.Provider, m ai.Model, apiKey string) (ai.Bundle, error) {
		c := ark.New(p.BaseURL, apiKey, timeoutOf(p))
		b := ai.Bundle{}
		for _, cap := range m.Capabilities {
			switch ai.Capability(cap) {
			case ai.CapImage:
				b.Image = ark.NewImage(c, m)
			case ai.CapVideo:
				b.Video = ark.NewVideo(c, m)
			case ai.CapText:
				return ai.Bundle{}, fmt.Errorf(
					"aikit: %s 声明了 text 能力，但 ark 原生协议不实现 chat；"+
						"请为它单独配一个 protocol=openai 的 provider，base_url 用 %s/api/v3",
					m.Model, strings.TrimSuffix(strings.TrimRight(p.BaseURL, "/"), "/api/v3"))
			case ai.CapSpeech:
				return ai.Bundle{}, fmt.Errorf("aikit: ark 协议暂未实现 speech（模型 %s）", m.Model)
			}
		}
		return b, nil
	}
}

// metaBridge 把 ai.CallMeta 翻译成 llmjournal.Meta，让文本调用也能按场景/会话归集。
type metaBridge struct {
	inner llm.Completer
}

func (b metaBridge) Complete(ctx context.Context, req llm.Request) (llm.Response, error) {
	m := ai.CallMetaFrom(ctx)
	if m.Scenario != "" || m.Session != "" || m.Prompt != "" {
		ctx = llmjournal.WithMeta(ctx, llmjournal.Meta{
			Scenario:  m.Scenario,
			SessionID: m.Session,
			Prompt:    m.Prompt,
		})
	}
	return b.inner.Complete(ctx, req)
}

// journalRecorder 把 ai.Recorder 适配到 llmjournal 的四类计量账本。
type journalRecorder struct {
	rec *llmjournal.Recorder
}

func (j journalRecorder) RecordMedia(e ai.MediaEntry) {
	kind := llmjournal.KindImage
	if e.Kind == "video" {
		kind = llmjournal.KindVideo
	}
	status := llmjournal.StatusOK
	if e.Status != "ok" {
		status = llmjournal.StatusServiceFault
	}
	j.rec.AddMedia(llmjournal.MediaInput{
		Kind:         kind,
		Model:        e.Model,
		Scenario:     e.Scenario,
		Units:        e.Units,
		Unit:         e.Unit,
		PricePerUnit: e.PricePerUnit,
		CostYuan:     e.CostYuan,
		BizID:        e.BizID,
		Session:      e.Session,
		Status:       status,
		Error:        e.Error,
		ElapsedMs:    e.ElapsedMs,
		Prompt:       e.Prompt,
		// ★ 以下四项是"观测页看什么"的全部来源，漏映射等于记了一条空壳账：
		// 金额对了、内容没了，排查时还是只能干瞪眼。
		Refs:           e.Refs,
		Params:         e.Params,
		TaskType:       e.TaskType,
		ProviderTaskID: e.ProviderTaskID,
		Resolution:     e.Resolution,
	})
}

func (j journalRecorder) RecordSpeech(e ai.SpeechEntry) {
	status := llmjournal.StatusOK
	if e.Status != "ok" {
		status = llmjournal.StatusServiceFault
	}
	j.rec.AddTTS(llmjournal.TTSInput{
		Model:       e.Model,
		Chars:       e.Chars,
		Voice:       e.Voice,
		Scenario:    e.Scenario,
		Session:     e.Session,
		Status:      status,
		Error:       e.Error,
		ElapsedMs:   e.ElapsedMs,
		Text:        e.Text,
		Instruction: e.Instruction,
		Params:      speechParams(e),
	})
}

// speechParams 合成参数快照：只放**显式给过**的项。
//
// ★ 空值不入库：format 为空表示"用供应商默认 mp3"，写成 format:"" 会让
// 观测页显示一个不存在的显式选择，反而误导排查。
func speechParams(e ai.SpeechEntry) map[string]any {
	p := map[string]any{}
	if e.Format != "" {
		p["format"] = e.Format
	}
	if e.Rate > 0 {
		p["rate"] = e.Rate
	}
	if len(p) == 0 {
		return nil
	}
	return p
}

func timeoutOf(p ai.Provider) time.Duration {
	if d := p.Timeout.Std(); d > 0 {
		return d
	}
	return 120 * time.Second
}
