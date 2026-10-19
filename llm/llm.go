// Package llm 提供与外部大模型对话的最小客户端抽象。
//
// 职责边界：
//   - 本包只负责「发消息、收文本、分类错误」，不做任何业务语义；
//   - 错误分类供上层决定重试策略：
//     · KindServiceFault  —— 网络/服务端故障，可由调用方决定重试；
//     · KindBadContract   —— 模型输出不合法（非 JSON / 不合 Schema），仅此类可重试；
//     · KindEmptyOutput   —— 模型返回空内容，**不重试**（与契约失败分开处理）。
//
// 零第三方依赖：net/http + encoding/json，OpenAI 兼容 chat/completions 协议。
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// ============================================================================
// 错误分类
// ============================================================================

// ErrorKind 错误类别。上层按类别决定重试与否，禁止盲目重试。
type ErrorKind string

const (
	// KindServiceFault 网络/HTTP 层故障（超时、5xx、连接失败）。
	KindServiceFault ErrorKind = "service_fault"
	// KindBadContract 模型输出不合法：非 JSON、或 JSON 不合调用方 Schema。
	KindBadContract ErrorKind = "bad_contract"
	// KindEmptyOutput 模型返回空内容（content 为空串）。
	KindEmptyOutput ErrorKind = "empty_output"
)

// CallError 带分类的调用错误。
type CallError struct {
	Kind       ErrorKind
	HTTPStatus int    // 非 HTTP 阶段的错误为 0
	Detail     string // 摘要（已截断，不含完整响应体）
}

func (e *CallError) Error() string {
	return fmt.Sprintf("llm: %s: %s", e.Kind, e.Detail)
}

// AsCallError 取出 *CallError；不是则返回 nil。
func AsCallError(err error) *CallError {
	var ce *CallError
	if errors.As(err, &ce) {
		return ce
	}
	return nil
}

// ============================================================================
// 请求 / 响应
// ============================================================================

// Role 消息角色。
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// Message 一条对话消息。JSON 键名遵循 OpenAI 协议（小写），缺标签会把
// 大写字段名发给服务端导致 role=null 被拒（实测 400）。
type Message struct {
	Role    Role   `json:"role"`
	Content string `json:"content"`

	// Parts 多模态内容块。**非空时 content 以数组形式序列化**（Parts 生效、
	// Content 被忽略），见 MarshalJSON。
	//
	// ★ 为什么不用 `Content any`：content 是协议契约（要么字符串、要么块数组），
	// 用 any 会让 `Content: 123` 这类写错的值静默序列化出去，到服务端才 400。
	// 类型化 + 自定义序列化把这个错误挡在编译期。
	//
	// ★ 为什么图片必须走数组而不是塞进文本：视觉模型只认 image_url 块，
	// 把 base64 塞进 content 字符串既超限也不会被当作图像看。
	Parts []ContentPart `json:"-"`
}

// ContentPart 多模态内容块。
type ContentPart struct {
	// Type 块类型："text" / "image_url"（OpenAI 兼容协议仅需这两种）。
	Type string `json:"type"`
	// Text 文本内容（Type=text 时有效）。
	Text string `json:"text,omitempty"`
	// ImageURL 图片（Type=image_url 时有效）。
	ImageURL *ImageURL `json:"image_url,omitempty"`
}

// ImageURL 图片地址块。url 可以是 https 直链，也可以是
// `data:image/jpeg;base64,...`（本地上传前无直链时用后者）。
type ImageURL struct {
	URL string `json:"url"`
}

// TextPart 构造一个文本块。
func TextPart(text string) ContentPart {
	return ContentPart{Type: "text", Text: text}
}

// ImageURLPart 构造一个图片块（url 为直链或 data URL）。
func ImageURLPart(url string) ContentPart {
	return ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: url}}
}

// MarshalJSON 实现「字符串 or 块数组」二选一的 content 序列化。
//
// ★ 自定义序列化让纯文本消息的线上报文一个字节都不变（仍是 "content":"..."），
// 已有的请求体键名回归测试因此继续有效。
func (m Message) MarshalJSON() ([]byte, error) {
	if len(m.Parts) == 0 {
		type plain struct {
			Role    Role   `json:"role"`
			Content string `json:"content"`
		}
		return json.Marshal(plain{Role: m.Role, Content: m.Content})
	}
	type multi struct {
		Role    Role          `json:"role"`
		Content []ContentPart `json:"content"`
	}
	return json.Marshal(multi{Role: m.Role, Content: m.Parts})
}

// Text 便捷构造一条文本消息。
func Text(role Role, content string) Message {
	return Message{Role: role, Content: content}
}

// Request 一次补全请求。
type Request struct {
	Messages []Message
	// JSONMode 要求模型输出 JSON（response_format=json_object）。
	// 不支持该参数的服务端会忽略，调用方仍须靠解析校验兜底。
	JSONMode bool
	// MaxTokens 输出上限；0 表示用服务端默认。
	MaxTokens int
	// Temperature 采样温度；nil 表示不传。
	Temperature *float64

	// DisableThinking 关闭推理模型的思考模式（deepseek：thinking={"type":"disabled"}）。
	// ★ 结构化 JSON 输出无需思维链，思考内容与正文共用一个 max_tokens 预算，
	// 不关闭会先被 reasoning 吃满预算导致 JSON 截断（finish_reason=length）。
	DisableThinking bool
	// EnableThinking 显式开关深度思考（qwen 系：enable_thinking=true/false）。
	// nil = 不传（用服务端默认）；false = 关闭思考直接作答（结构化抽取等简单任务，
	// 避免长输入触发冗长推理导致超时 + 白烧 reasoning token）；true = 显式开启。
	EnableThinking *bool
}

// Response 一次补全结果（纯数据快照）。
type Response struct {
	Content          string
	Model            string
	PromptTokens     int
	CompletionTokens int
	// CacheHitTokens 输入中命中**上下文缓存**的 token 数。
	//
	// ★ 只有部分厂商在 usage 里返回（DeepSeek 的 prompt_cache_hit_tokens）；
	// 不返回的一律为 0 —— 计价时按「全部未命中」处理，即**偏高的上界**。
	// 方向很重要：宁可把账算贵一点，也不要给一个偏低的数字让人误以为很省。
	CacheHitTokens int
	Elapsed        time.Duration
}

// ============================================================================
// Completer 抽象
// ============================================================================

// Completer 是对「大模型补全」的唯一依赖点。
// 生产实现为 *Client（HTTP）；测试与离线探针注入桩实现。
type Completer interface {
	Complete(ctx context.Context, req Request) (Response, error)
}

// ============================================================================
// HTTP 实现
// ============================================================================

// Client 生产实现。单次调用不含重试；重试策略归调用方（按 ErrorKind 决策）。
type Client struct {
	cfg  Config
	http http.Client
}

// NewClient 创建 OpenAI 兼容客户端。
func NewClient(cfg Config) *Client {
	if cfg.Timeout <= 0 {
		cfg.Timeout = Duration(60 * time.Second)
	}
	// ★ 默认 Transport 的 MaxIdleConnsPerHost 只有 2，高并发 LLM 调用时会
	// 频繁建连/关闭。这里放宽空闲连接池以复用连接。MaxConnsPerHost 不设硬上限
	// —— 上层可用并发信号量自行限流。
	tr := &http.Transport{
		MaxIdleConns:        100,
		MaxIdleConnsPerHost: 20,
		IdleConnTimeout:     90 * time.Second,
	}
	return &Client{cfg: cfg, http: http.Client{Timeout: cfg.Timeout.Std(), Transport: tr}}
}

// Complete 执行一次 chat/completions 调用。
func (c *Client) Complete(ctx context.Context, req Request) (Response, error) {
	start := time.Now()

	payload := map[string]any{
		"model":    c.cfg.Model,
		"messages": req.Messages,
	}
	if req.JSONMode {
		payload["response_format"] = map[string]string{"type": "json_object"}
	}
	if req.MaxTokens > 0 {
		payload["max_tokens"] = req.MaxTokens
	}
	if req.Temperature != nil {
		payload["temperature"] = *req.Temperature
	}
	if req.DisableThinking {
		payload["thinking"] = map[string]string{"type": "disabled"}
	}
	if req.EnableThinking != nil {
		payload["enable_thinking"] = *req.EnableThinking
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return Response{}, &CallError{Kind: KindServiceFault, Detail: "marshal request: " + err.Error()}
	}

	url := strings.TrimRight(c.cfg.BaseURL, "/") + "/chat/completions"
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return Response{}, &CallError{Kind: KindServiceFault, Detail: "new request: " + err.Error()}
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.cfg.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	}

	resp, err := c.http.Do(httpReq)
	if err != nil {
		return Response{}, &CallError{Kind: KindServiceFault, Detail: truncate(err.Error(), 300)}
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode >= 400 {
		kind := KindServiceFault
		if resp.StatusCode == 400 || resp.StatusCode == 422 {
			// 400/422 多为参数被拒（模型/字段不支持），重试大概率无效 → 归契约类。
			kind = KindBadContract
		}
		return Response{}, &CallError{
			Kind:       kind,
			HTTPStatus: resp.StatusCode,
			Detail:     fmt.Sprintf("http %d: %s", resp.StatusCode, truncate(string(raw), 300)),
		}
	}

	var cr chatResponse
	if err := json.Unmarshal(raw, &cr); err != nil {
		return Response{}, &CallError{
			Kind:   KindBadContract,
			Detail: "response not json: " + truncate(err.Error(), 200),
		}
	}
	if len(cr.Choices) == 0 {
		return Response{}, &CallError{Kind: KindEmptyOutput, Detail: "no choices"}
	}
	content := strings.TrimSpace(cr.Choices[0].Message.Content)
	if content == "" {
		return Response{}, &CallError{Kind: KindEmptyOutput, Detail: "empty content"}
	}
	// ★ 剥离 markdown 围栏：模型即使开了 JSONMode，仍可能把 JSON 包在
	// ```json ... ``` 里（qwen 偶发）。这里统一剥掉，业务层拿到干净 JSON。
	content = stripFences(content)
	if content == "" {
		return Response{}, &CallError{Kind: KindEmptyOutput, Detail: "empty content after stripping fences"}
	}

	// 缓存命中数不能超过输入总数（厂商口径异常时也不能让成本算出负数）
	hit := cr.Usage.PromptCacheHitTokens
	if hit < 0 {
		hit = 0
	}
	if hit > cr.Usage.PromptTokens {
		hit = cr.Usage.PromptTokens
	}

	return Response{
		Content:          content,
		Model:            cr.Model,
		PromptTokens:     cr.Usage.PromptTokens,
		CompletionTokens: cr.Usage.CompletionTokens,
		CacheHitTokens:   hit,
		Elapsed:          time.Since(start),
	}, nil
}

// chatResponse OpenAI 兼容响应结构（只取需要的字段）。
type chatResponse struct {
	Model   string `json:"model"`
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		// DeepSeek 专有：缓存命中/未命中的输入 token 数（其余厂商不返回，为零值）。
		PromptCacheHitTokens  int `json:"prompt_cache_hit_tokens"`
		PromptCacheMissTokens int `json:"prompt_cache_miss_tokens"`
	} `json:"usage"`
}

// stripFences 剥离模型输出外层的 markdown 围栏（```json ... ``` 或 ``` ... ```）。
func stripFences(s string) string {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(s, "```")
	return strings.TrimSpace(s)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "...(truncated)"
}
