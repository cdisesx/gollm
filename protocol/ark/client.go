// Package ark 是火山方舟（Volcengine Ark / 豆包）的协议适配器。
//
// ★ 为什么文本不在这里实现：
// 方舟的文本接口完全兼容 OpenAI 协议（/api/v3/chat/completions），
// 直接用 protocol/openai + ark 的 base_url 即可，不需要第二套 chat 实现。
// 这里只补**方舟独有的能力面**：图像（images/generations）与视频（异步任务）。
//
// 端点（2026-10 核实）：
//
//	POST /api/v3/images/generations                     图像（同步返回 URL）
//	POST /api/v3/contents/generations/tasks             视频提交（返回 cgt-xxx）
//	GET  /api/v3/contents/generations/tasks/{id}        视频轮询
//
// 鉴权统一为 `Authorization: Bearer $ARK_API_KEY`。
package ark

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

// DefaultBaseURL 方舟默认接入点（不含 /api/v3，由各能力自行拼 path）。
//
// ★ 为什么 base 只到域名：方舟不同能力的路径前缀不同（有的在 /api/v3 下，
// Agent Plan 的在 /api/plan/v3 下）。把 /api/v3 写死在 base 里会让
// 「换套餐就换不了地址」。这里 base 到域名，path 里带完整前缀。
const DefaultBaseURL = "https://ark.cn-beijing.volces.com"

// Client 方舟 HTTP 客户端（图像 / 视频共用）。
type Client struct {
	apiKey  string
	baseURL string
	http    *http.Client
}

// New 创建客户端。baseURL 形如 https://ark.cn-beijing.volces.com（不含尾斜杠）。
//
// 若宿主配了带 /api/v3 的地址（很多人习惯这样填），这里会自动剥掉，
// 避免拼出 /api/v3/api/v3/xxx 这种 404。
func New(baseURL, apiKey string, timeout time.Duration) *Client {
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	baseURL = strings.TrimRight(baseURL, "/")
	baseURL = strings.TrimSuffix(baseURL, "/api/v3")
	baseURL = strings.TrimSuffix(baseURL, "/api/plan/v3")
	if timeout <= 0 {
		timeout = 180 * time.Second
	}
	return &Client{
		apiKey:  apiKey,
		baseURL: baseURL,
		http:    &http.Client{Timeout: timeout},
	}
}

// postJSON 发一次 JSON 请求并解析；错误统一映射为 ai.Error。
func (c *Client) postJSON(ctx context.Context, path string, payload, out any) error {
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

	return c.do(req, out)
}

// getJSON 发一次 GET 并解析（视频轮询用）。
func (c *Client) getJSON(ctx context.Context, path string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+path, nil)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: err.Error()}
	}
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	return c.do(req, out)
}

func (c *Client) do(req *http.Request, out any) error {
	resp, err := c.http.Do(req)
	if err != nil {
		return &ai.Error{Kind: ai.KindServiceFault, Detail: truncate(err.Error(), 300)}
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))

	if resp.StatusCode >= 400 {
		return httpError(resp.StatusCode, raw)
	}
	if out == nil {
		return nil
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return &ai.Error{Kind: ai.KindBadContract, Detail: "响应非 JSON: " + truncate(err.Error(), 200)}
	}
	return nil
}

// httpError 把 HTTP 状态与方舟错误体映射为统一错误。
//
// 方舟错误体形如：
//
//	{"error":{"code":"ModelNotOpen","message":"...","type":"..."}}
//	{"code":"AuthenticationError","message":"..."}   ← 两种形状都出现过，都兼容
func httpError(status int, raw []byte) error {
	var eb struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	_ = json.Unmarshal(raw, &eb)
	code := eb.Error.Code
	msg := eb.Error.Message
	if code == "" {
		code = eb.Code
	}
	if msg == "" {
		msg = eb.Message
	}

	kind := ai.KindServiceFault
	switch status {
	case 400, 422:
		kind = ai.KindBadContract
	case 401, 403:
		kind = ai.KindAuth
	case 404:
		kind = ai.KindModelNotFound
	case 429:
		kind = ai.KindRateLimited
	}
	if msg == "" {
		msg = truncate(string(raw), 300)
	}
	return &ai.Error{Kind: kind, HTTPStatus: status, Code: code, Detail: msg}
}

// imageURL 把参考图统一成 URL 或 data URI（方舟两者都接受）。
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
		return "", ai.Unsupported("ark", "", "参考图需宿主先读成 Data 或换成 URL")
	}
	return "", ai.Unsupported("ark", "", "空参考图")
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "...(truncated)"
}
