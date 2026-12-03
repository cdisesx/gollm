// Package openai 是 OpenAI 兼容协议的适配器（DeepSeek / 通义 compatible-mode /
// 方舟 compatible-mode / Ollama / vLLM 都走它）。
//
// ★ 只做协议转换：把 ai 的统一请求翻成 llm.Request，再把 llm.Response 翻回来。
// 不重试、不降级、不记账——那是 route / ledger 的职责。
package openai

import (
	"context"
	"encoding/base64"
	"fmt"

	"github.com/cdisesx/gollm/ai"
	"github.com/cdisesx/gollm/llm"
)

// NewText 用底层的 llm.Completer 构造文本能力（生产传入 llmjournal.Journal 以自动记账）。
func NewText(c llm.Completer, model string) ai.Text {
	return &textAdapter{completer: c, model: model}
}

type textAdapter struct {
	completer llm.Completer
	model     string
}

func (a *textAdapter) Generate(ctx context.Context, req ai.TextRequest) (ai.TextResponse, error) {
	lreq, err := a.buildRequest(req)
	if err != nil {
		return ai.TextResponse{}, err
	}
	resp, err := a.completer.Complete(ctx, lreq)
	if err != nil {
		return ai.TextResponse{}, mapError(a.model, err)
	}
	return toTextResponse(resp, a.model), nil
}

// Stream 流式输出：底层实现支持 SSE 时逐块回调；否则返回 Unsupported 让调用方回退。
//
// ★ 为什么回退而不是报错：流式是「体验优化」，不是功能前提。
// 底层不支持时同步返回整段，用户仍能拿到结果，只是首字慢一点。
func (a *textAdapter) Stream(ctx context.Context, req ai.TextRequest, emit func(delta string) error) (ai.TextResponse, error) {
	s, ok := a.completer.(llm.Streamer)
	if !ok {
		return ai.TextResponse{}, ai.Unsupported("", a.model, "底层客户端不支持流式输出")
	}
	lreq, err := a.buildRequest(req)
	if err != nil {
		return ai.TextResponse{}, err
	}
	resp, err := s.Stream(ctx, lreq, emit)
	if err != nil {
		return ai.TextResponse{}, mapError(a.model, err)
	}
	return toTextResponse(resp, a.model), nil
}

// buildRequest ai 请求 → llm 请求（同步与流式共用）。
func (a *textAdapter) buildRequest(req ai.TextRequest) (llm.Request, error) {
	lreq := llm.Request{
		Model:           req.Model,
		JSONMode:        req.JSONMode,
		MaxTokens:       req.MaxTokens,
		Temperature:     req.Temperature,
		DisableThinking: req.DisableThinking,
		ToolChoice:      req.ToolChoice,
	}
	for _, s := range req.System {
		if s == "" {
			continue
		}
		lreq.Messages = append(lreq.Messages, llm.Text(llm.RoleSystem, s))
	}
	for _, m := range req.Messages {
		msg, err := toLLMMessage(m)
		if err != nil {
			return llm.Request{}, err
		}
		lreq.Messages = append(lreq.Messages, msg)
	}
	for _, t := range req.Tools {
		lreq.Tools = append(lreq.Tools, llm.Func(t.Name, t.Description, t.Parameters))
	}
	return lreq, nil
}

// toTextResponse llm.Response → ai.TextResponse。
func toTextResponse(resp llm.Response, model string) ai.TextResponse {
	return ai.TextResponse{
		Content: resp.Content,
		Model:   firstNonEmpty(resp.Model, model),
		Usage: ai.Usage{
			Unit:             "token",
			PromptTokens:     resp.PromptTokens,
			CompletionTokens: resp.CompletionTokens,
			CacheHitTokens:   resp.CacheHitTokens,
		},
		Elapsed:    resp.Elapsed,
		ToolCalls:  toAIToolCalls(resp.ToolCalls),
		StopReason: resp.FinishReason,
	}
}

// toAIToolCalls llm.ToolCall → ai.ToolCall（参数原样是 JSON 字符串）。
func toAIToolCalls(in []llm.ToolCall) []ai.ToolCall {
	if len(in) == 0 {
		return nil
	}
	out := make([]ai.ToolCall, 0, len(in))
	for _, c := range in {
		out = append(out, ai.ToolCall{ID: c.ID, Name: c.Function.Name, Arguments: c.Function.Arguments})
	}
	return out
}

// toLLMMessage 把统一消息转成 llm.Message；有图片时走多模态 Parts。
func toLLMMessage(m ai.Message) (llm.Message, error) {
	// 工具相关消息优先级最高：它们没有图片，且字段必须完整。
	// ★ assistant 的 tool_calls 与 tool 的 tool_call_id 都不能丢：
	//   前者丢了模型会重复调用，后者丢了服务端直接 400。
	if len(m.ToolCalls) > 0 || m.Role == "tool" {
		msg := llm.Message{
			Role:       llm.Role(m.Role),
			Content:    m.Text,
			ToolCallID: m.ToolCallID,
		}
		for _, c := range m.ToolCalls {
			msg.ToolCalls = append(msg.ToolCalls, llm.ToolCall{
				ID:       c.ID,
				Type:     "function",
				Function: llm.FunctionCall{Name: c.Name, Arguments: c.Arguments},
			})
		}
		return msg, nil
	}
	if len(m.Images) == 0 {
		return llm.Text(llm.Role(m.Role), m.Text), nil
	}
	parts := make([]llm.ContentPart, 0, len(m.Images)+1)
	if m.Text != "" {
		parts = append(parts, llm.TextPart(m.Text))
	}
	for _, img := range m.Images {
		url, err := imageURL(img)
		if err != nil {
			return llm.Message{}, err
		}
		parts = append(parts, llm.ImageURLPart(url))
	}
	return llm.Message{Role: llm.Role(m.Role), Parts: parts}, nil
}

// imageURL 统一成 OpenAI 认的两种形式：http(s) 直链 或 data URI。
func imageURL(img ai.ImageRef) (string, error) {
	if img.URL != "" {
		return img.URL, nil
	}
	if len(img.Data) > 0 {
		mime := img.MIME
		if mime == "" {
			mime = "image/png"
		}
		return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(img.Data), nil
	}
	if img.Path != "" {
		// 协议层不读文件：路径必须由宿主先读成 Data 或换成 URL。
		return "", ai.Unsupported("openai", "", fmt.Sprintf("参考图只接受 URL/Data，收到本地路径 %q（请宿主先读取）", img.Path))
	}
	return "", ai.Unsupported("openai", "", "空参考图")
}

// mapError 把 llm 的错误分类映射为 ai 的错误分类。
func mapError(model string, err error) error {
	ce := llm.AsCallError(err)
	if ce == nil {
		return &ai.Error{Kind: ai.KindServiceFault, Model: model, Detail: err.Error()}
	}
	kind := ai.KindServiceFault
	switch ce.Kind {
	case llm.KindBadContract:
		kind = ai.KindBadContract
	case llm.KindEmptyOutput:
		kind = ai.KindEmptyOutput
	case llm.KindServiceFault:
		switch ce.HTTPStatus {
		case 401, 403:
			kind = ai.KindAuth
		case 404:
			// 404 是**配置问题**，不是服务故障：模型名/版本在该账号下不存在。
			// 归到 service_fault 会让调用方当成"服务端抽风"无限重试，而真相是
			// 计费项映射到了不存在的模型——必须在错误分类上就分开。
			kind = ai.KindModelNotFound
		case 429:
			kind = ai.KindRateLimited
		}
	}
	return &ai.Error{
		Kind:       kind,
		Model:      model,
		HTTPStatus: ce.HTTPStatus,
		Detail:     ce.Detail,
	}
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}
