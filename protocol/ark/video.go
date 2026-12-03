package ark

import (
	"context"
	"strings"

	"github.com/cdisesx/gollm/ai"
)

// NewVideo 构造视频生成能力（Seedance 系列）。
//
// ★ 方舟视频是**异步任务**：提交拿 cgt-xxx，再轮询任务状态。
// 这与百炼 Wan 的语义一致，所以上游（网关的任务状态机）不需要区分厂商。
func NewVideo(c *Client, m ai.Model) ai.Video {
	return &videoAdapter{client: c, model: m}
}

type videoAdapter struct {
	client *Client
	model  ai.Model
}

const tasksPath = "/api/v3/contents/generations/tasks"

// Submit 创建视频生成任务。
//
// 请求形状：
//
//	{
//	  "model": "doubao-seedance-1-0-pro-250528",
//	  "content": [
//	    {"type":"text","text":"…"},
//	    {"type":"image_url","image_url":{"url":"https://…"}}   ← 图生视频
//	  ],
//	  "resolution": "720p",     ★ 小写
//	  "duration": 5,
//	  "ratio": "16:9",          ← 方舟要比例，不是宽高
//	  "watermark": false
//	}
//
// 响应：{"id":"cgt-20251125163544-qrj4f"}
func (v *videoAdapter) Submit(ctx context.Context, req ai.VideoRequest) (ai.VideoTask, error) {
	if strings.TrimSpace(req.Prompt) == "" && len(req.Refs) == 0 {
		return ai.VideoTask{}, &ai.Error{
			Kind: ai.KindBadContract, Model: v.model.Model, Detail: "prompt 与参考图不能同时为空",
		}
	}

	content := make([]map[string]any, 0, len(req.Refs)+1)
	if p := strings.TrimSpace(req.Prompt); p != "" {
		content = append(content, map[string]any{"type": "text", "text": p})
	}
	for _, ref := range req.Refs {
		uri, err := imageURL(ref)
		if err != nil {
			return ai.VideoTask{}, err
		}
		content = append(content, map[string]any{
			"type": "image_url", "image_url": map[string]any{"url": uri},
		})
	}

	modelName := strings.TrimSpace(req.Model)
	if modelName == "" {
		modelName = v.model.Model
	}
	if modelName == "" {
		return ai.VideoTask{}, &ai.Error{Kind: ai.KindBadContract, Detail: "未指定模型名"}
	}
	payload := map[string]any{
		"model":   modelName,
		"content": content,
	}
	if res := normalizeResolution(req.Resolution); res != "" {
		payload["resolution"] = res
	}
	if req.Duration > 0 {
		payload["duration"] = req.Duration
	}
	// 其余参数（ratio / seed / watermark / prompt_extend…）原样透传。
	for k, val := range req.Options {
		if _, exists := payload[k]; !exists {
			payload[k] = val
		}
	}

	var resp struct {
		ID string `json:"id"`
	}
	if err := v.client.postJSON(ctx, tasksPath, payload, &resp); err != nil {
		return ai.VideoTask{}, err
	}
	if resp.ID == "" {
		return ai.VideoTask{}, &ai.Error{
			Kind: ai.KindBadContract, Model: v.model.Model, Detail: "方舟未返回任务 ID",
		}
	}
	return ai.VideoTask{
		ProviderTaskID: resp.ID, Model: modelName, Status: "queued",
	}, nil
}

// Poll 查询视频任务。
//
// 状态枚举（方舟）：queued / running / cancelled / succeeded / failed / expired。
// 统一映射到 ai.VideoStatus：只有 succeeded 算成功，其余终态（cancelled/failed/expired）
// 一律映射为 FAILED——它们对计费的含义相同：**没产出，不该收钱**。
func (v *videoAdapter) Poll(ctx context.Context, providerTaskID string) (ai.VideoPoll, error) {
	if strings.TrimSpace(providerTaskID) == "" {
		return ai.VideoPoll{}, &ai.Error{Kind: ai.KindBadContract, Detail: "任务 ID 为空"}
	}

	var resp struct {
		ID      string `json:"id"`
		Model   string `json:"model"`
		Status  string `json:"status"`
		Content struct {
			VideoURL string `json:"video_url"`
		} `json:"content"`
		Usage struct {
			Duration int `json:"duration"`
		} `json:"usage"`
		Error *struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := v.client.getJSON(ctx, tasksPath+"/"+providerTaskID, &resp); err != nil {
		return ai.VideoPoll{}, err
	}

	switch strings.ToLower(resp.Status) {
	case "succeeded":
		if resp.Content.VideoURL == "" {
			return ai.VideoPoll{
				Status: ai.VideoFailed, Progress: 100,
				Error: "厂商返回成功但无 video_url",
			}, nil
		}
		return ai.VideoPoll{
			Status: ai.VideoSucceeded, Progress: 100,
			URL:     resp.Content.VideoURL,
			Seconds: float64(resp.Usage.Duration),
		}, nil

	case "failed", "cancelled", "expired":
		msg := resp.Status
		if resp.Error != nil && resp.Error.Message != "" {
			msg = resp.Error.Code + ": " + resp.Error.Message
		}
		return ai.VideoPoll{Status: ai.VideoFailed, Progress: 100, Error: msg}, nil

	case "queued":
		return ai.VideoPoll{Status: ai.VideoRunning, Progress: 5}, nil

	default: // running / 未知中间态
		return ai.VideoPoll{Status: ai.VideoRunning, Progress: 50}, nil
	}
}

// normalizeResolution 分辨率统一成小写（方舟要 480p/720p/1080p）。
func normalizeResolution(s string) string {
	return strings.ToLower(strings.TrimSpace(s))
}
