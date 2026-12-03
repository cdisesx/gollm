package dashscope

import (
	"context"
	"strings"

	"github.com/cdisesx/gollm/ai"
)

// NewVideo 构造视频生成能力（Wan 系列；万象/通义万相共用异步任务端点）。
func NewVideo(c *Client, m ai.Model) ai.Video {
	return &videoAdapter{client: c, model: m}
}

type videoAdapter struct {
	client *Client
	model  ai.Model
}

// Submit 提交异步视频任务，返回供应商任务号。
//
// 请求形状（百炼 video-synthesis）：
//
//	{ "model": "...", "input": { "prompt": "...", "img_url": "..." },
//	  "parameters": { "resolution": "720P", "duration": 5 } }
//
// ★ 必须带 X-DashScope-Async: enable，否则服务端会当成同步请求直接 400 ——
// 这个头不是可选优化，漏了就等于「接口不存在」。
func (v *videoAdapter) Submit(ctx context.Context, req ai.VideoRequest) (ai.VideoTask, error) {
	if strings.TrimSpace(req.Prompt) == "" && len(req.Refs) == 0 && len(req.Frames) == 0 {
		return ai.VideoTask{}, &ai.Error{Kind: ai.KindBadContract, Model: v.model.Model, Detail: "prompt 与参考图不能同时为空"}
	}

	// 模型名：请求级覆盖 > registry 声明（后台可切模型/规格）
	modelName := strings.TrimSpace(req.Model)
	if modelName == "" {
		modelName = v.model.Model
	}

	input := map[string]any{"prompt": req.Prompt}
	switch {
	case len(req.Frames) > 0:
		// wan3.0 口径：input.media[] 带 type，可表达首帧/尾帧/参考图。
		//
		// ★ 顺序必须保持调用方给的顺序：参考图模式下「图1/图2」是按顺序对应的，
		//   排序一旦变动，提示词里的「图1=陈九」就会串脸。
		media := make([]map[string]string, 0, len(req.Frames))
		for _, f := range req.Frames {
			u, err := imageURL(f.Image)
			if err != nil {
				return ai.VideoTask{}, err
			}
			if u == "" {
				continue
			}
			typ := string(f.Type)
			if typ == "" {
				typ = string(ai.FrameFirst)
			}
			media = append(media, map[string]string{"type": typ, "url": u})
		}
		if len(media) > 0 {
			input["media"] = media
		}
	case len(req.Refs) > 0:
		// 兼容口径：wan2.x 的图生视频只有 img_url，取第一张当首帧。
		if u, err := imageURL(req.Refs[0]); err == nil && u != "" {
			input["img_url"] = u
		}
	}

	params := map[string]any{}
	for k, val := range v.model.Params {
		params[k] = coerceParam(val)
	}
	if req.Resolution != "" {
		params["resolution"] = req.Resolution
	}
	if req.Duration > 0 {
		params["duration"] = req.Duration
	}
	for k, val := range req.Options {
		params[k] = val
	}

	payload := map[string]any{
		"model":      modelName,
		"input":      input,
		"parameters": params,
	}

	var out struct {
		Output struct {
			TaskID     string `json:"task_id"`
			TaskStatus string `json:"task_status"`
		} `json:"output"`
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	if err := v.client.postJSONH(ctx, "/api/v1/services/aigc/video-generation/video-synthesis",
		payload, &out, map[string]string{"X-DashScope-Async": "enable"}); err != nil {
		return ai.VideoTask{}, err
	}
	if out.Output.TaskID == "" {
		return ai.VideoTask{}, &ai.Error{
			Kind: ai.KindBadContract, Model: v.model.Model,
			Detail: "供应商未返回 task_id（" + out.Code + " " + out.Message + "）",
		}
	}
	return ai.VideoTask{
		ProviderTaskID: out.Output.TaskID,
		Model:          v.model.Model,
		Status:         out.Output.TaskStatus,
	}, nil
}

// Poll 查询任务状态。百炼的状态：PENDING / RUNNING / SUCCEEDED / FAILED / CANCELED / UNKNOWN。
func (v *videoAdapter) Poll(ctx context.Context, providerTaskID string) (ai.VideoPoll, error) {
	if strings.TrimSpace(providerTaskID) == "" {
		return ai.VideoPoll{}, &ai.Error{Kind: ai.KindBadContract, Model: v.model.Model, Detail: "缺少供应商任务号"}
	}

	var out struct {
		Output struct {
			TaskStatus string `json:"task_status"`
			VideoURL   string `json:"video_url"`
			Message    string `json:"message"`
			Code       string `json:"code"`
			Usage      struct {
				VideoDuration float64 `json:"video_duration"`
			} `json:"usage"`
		} `json:"output"`
		Usage struct {
			VideoDuration float64 `json:"video_duration"`
		} `json:"usage"`
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	if err := v.client.getJSON(ctx, "/api/v1/tasks/"+providerTaskID, &out); err != nil {
		return ai.VideoPoll{}, err
	}

	status := strings.ToUpper(out.Output.TaskStatus)
	switch status {
	case "PENDING":
		return ai.VideoPoll{Status: ai.VideoRunning, Progress: 5}, nil
	case "RUNNING":
		return ai.VideoPoll{Status: ai.VideoRunning, Progress: 50}, nil
	case "SUCCEEDED":
		seconds := out.Output.Usage.VideoDuration
		if seconds <= 0 {
			seconds = out.Usage.VideoDuration
		}
		return ai.VideoPoll{
			Status: ai.VideoSucceeded, Progress: 100,
			URL: out.Output.VideoURL, Seconds: seconds,
		}, nil
	default:
		msg := out.Output.Message
		if msg == "" {
			msg = out.Message
		}
		if msg == "" {
			msg = "任务状态 " + status
		}
		return ai.VideoPoll{Status: ai.VideoFailed, Progress: 100, Error: msg}, nil
	}
}
