// Package dashscope 是阿里百炼（DashScope）原生协议的适配器。
//
// ★ 为什么需要原生协议：语音的音色设计/复刻、Wan 视频任务、Qwen-Image
// 都不在 OpenAI 兼容面上；而同一家的 chat 反而可以走 openai 适配器。
// 这正是「能力决定适配器，而不是厂商决定适配器」。
package dashscope

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/cdisesx/gollm/ai"
)

// Client 百炼原生 HTTP 客户端（图像 / 语音共用）。
type Client struct {
	apiKey  string
	baseURL string
	http    *http.Client
}

// New 创建客户端。baseURL 形如 https://dashscope.aliyuncs.com（不含尾斜杠）。
func New(baseURL, apiKey string, timeout time.Duration) *Client {
	if baseURL == "" {
		baseURL = "https://dashscope.aliyuncs.com"
	}
	if timeout <= 0 {
		timeout = 120 * time.Second
	}
	return &Client{
		apiKey:  apiKey,
		baseURL: strings.TrimRight(baseURL, "/"),
		http:    &http.Client{Timeout: timeout},
	}
}

// postJSON 发一次 JSON 请求并解析；错误统一映射为 ai.Error。
func (c *Client) postJSON(ctx context.Context, path string, payload, out any) error {
	return c.postJSONH(ctx, path, payload, out, nil)
}

// postJSONH 带额外请求头的版本。
//
// ★ 为什么要它：百炼对 oss:// 资源有单独开关——
// 传 oss:// 地址时必须带 `X-DashScope-OssResourceResolve: enable`，
// 否则报 "audio url should start with http or https"（看起来像地址写错了，
// 实际是少了这个头）。这类「隐式开关」只能靠实测踩出来。
func (c *Client) postJSONH(ctx context.Context, path string, payload, out any, hdrs map[string]string) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return &ai.Error{Kind: ai.KindBadContract, Detail: "marshal: " + err.Error()}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+path, bytes.NewReader(body))
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: err.Error()}
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	for k, v := range hdrs {
		req.Header.Set(k, v)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: truncate(err.Error(), 300)}
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))

	if resp.StatusCode >= 400 {
		return httpError(resp.StatusCode, raw)
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &ai.Error{Kind: ai.KindBadContract, Detail: "响应非 JSON: " + truncate(err.Error(), 200)}
	}
	return nil
}

// getJSON 发一次 GET 并解析（任务轮询用）。
func (c *Client) getJSON(ctx context.Context, path string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+path, nil)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: err.Error()}
	}
	req.Header.Set("Authorization", "Bearer "+c.apiKey)

	resp, err := c.http.Do(req)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: truncate(err.Error(), 300)}
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if resp.StatusCode >= 400 {
		return httpError(resp.StatusCode, raw)
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &ai.Error{Kind: ai.KindBadContract, Detail: "响应非 JSON: " + truncate(err.Error(), 200)}
	}
	return nil
}

// httpError 把 HTTP 状态与供应商错误体映射为统一错误。
func httpError(status int, raw []byte) error {
	var eb struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	_ = json.Unmarshal(raw, &eb)
	kind := ai.KindServiceFault
	switch status {
	case 400, 422:
		kind = ai.KindBadContract
	case 401, 403:
		kind = ai.KindAuth
	case 404:
		// 同 openai 协议：模型/任务不存在属于配置问题，不能归为可重试的服务故障。
		kind = ai.KindModelNotFound
	case 429:
		kind = ai.KindRateLimited
	}
	detail := eb.Message
	if detail == "" {
		detail = truncate(string(raw), 300)
	}
	return &ai.Error{Kind: kind, HTTPStatus: status, Code: eb.Code, Detail: detail}
}

// imageURL 把参考图统一成 URL 或 data URI（DashScope 两者都接受）。
func imageURL(ref ai.ImageRef) (string, error) {
	if ref.URL != "" {
		return ref.URL, nil
	}
	if len(ref.Data) > 0 {
		mime := ref.MIME
		if mime == "" {
			mime = "image/png"
		}
		return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(ref.Data), nil
	}
	if ref.Path != "" {
		return "", ai.Unsupported("dashscope", "", "参考图需宿主先读成 Data 或换成 URL")
	}
	return "", ai.Unsupported("dashscope", "", "空参考图")
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "...(truncated)"
}
