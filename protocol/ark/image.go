package ark

import (
	"context"
	"strconv"
	"strings"

	"github.com/cdisesx/gollm/ai"
)

// NewImage 构造图像生成能力（Seedream 系列）。
func NewImage(c *Client, m ai.Model) ai.Image {
	return &imageAdapter{client: c, model: m}
}

type imageAdapter struct {
	client *Client
	model  ai.Model
}

// Generate 文生图 / 图生图 / 多图参考。
//
// 方舟的请求形状（与 OpenAI images 近似，但不完全相同）：
//
//	{
//	  "model": "doubao-seedream-4-0-250828",
//	  "prompt": "…",
//	  "image": "https://…"            // 或数组；仅参考图场景
//	  "size": "1024x1024"             // ★ 用 x，不是百炼的 *
//	  "response_format": "url",
//	  "watermark": true
//	}
//
// 响应：{"model":"…","data":[{"url":"https://…"}],"usage":{"generated_images":1}}
func (im *imageAdapter) Generate(ctx context.Context, req ai.ImageRequest) (ai.ImageResponse, error) {
	if strings.TrimSpace(req.Prompt) == "" {
		return ai.ImageResponse{}, &ai.Error{
			Kind: ai.KindBadContract, Model: im.model.Model, Detail: "prompt 为空",
		}
	}

	n := req.N
	if n <= 0 {
		n = 1
	}
	// 尺寸：请求值 > 模型默认（Params.size）> 厂商默认（不传）
	size := normalizeSize(firstNonEmpty(req.Size, im.model.Params["size"]))

	// 模型名：请求级覆盖 > registry 声明（后台可切模型/推理接入点）
	modelName := firstNonEmpty(req.Model, im.model.Model)
	if modelName == "" {
		return ai.ImageResponse{}, &ai.Error{
			Kind: ai.KindBadContract, Detail: "未指定模型名",
		}
	}
	payload := map[string]any{
		"model":           modelName,
		"prompt":          req.Prompt,
		"response_format": "url",
	}
	if size != "" {
		payload["size"] = size
	}
	if n > 1 {
		// 方舟用 sequential_image_generation 表达组图，n 语义与 OpenAI 不同：
		// 只有显式要「组图」才开，否则一图一请求。
		payload["sequential_image_generation"] = "auto"
		payload["sequential_image_generation_options"] = map[string]any{"max_images": n}
	}

	// 参考图：单张传字符串，多张传数组（方舟两种都接受）
	if len(req.Refs) == 1 {
		uri, err := imageURL(req.Refs[0])
		if err != nil {
			return ai.ImageResponse{}, err
		}
		payload["image"] = uri
	} else if len(req.Refs) > 1 {
		uris := make([]string, 0, len(req.Refs))
		for _, ref := range req.Refs {
			uri, err := imageURL(ref)
			if err != nil {
				return ai.ImageResponse{}, err
			}
			uris = append(uris, uri)
		}
		payload["image"] = uris
	}

	// 其余参数（seed / watermark / output_format…）原样透传。
	for k, v := range req.Options {
		if _, exists := payload[k]; !exists {
			payload[k] = v
		}
	}

	var resp struct {
		Model string `json:"model"`
		Data  []struct {
			URL     string `json:"url"`
			B64JSON string `json:"b64_json"`
			Size    string `json:"size"`
			Error   *struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		} `json:"data"`
		Usage struct {
			GeneratedImages int `json:"generated_images"`
		} `json:"usage"`
	}
	if err := im.client.postJSON(ctx, "/api/v3/images/generations", payload, &resp); err != nil {
		return ai.ImageResponse{}, err
	}

	out := ai.ImageResponse{Model: firstNonEmpty(resp.Model, modelName)}
	for _, d := range resp.Data {
		// 方舟在「部分成功」时会把失败项塞进 data 且带 error 字段：
		// 这类项不能计入张数（否则按张计费会多收钱）。
		if d.Error != nil {
			continue
		}
		if d.URL == "" && d.B64JSON == "" {
			continue
		}
		item := ai.ImageItem{URL: d.URL}
		if w, h, ok := parseSize(d.Size); ok {
			item.Width, item.Height = w, h
		}
		out.Items = append(out.Items, item)
	}
	out.Usage.Images = len(out.Items)
	out.Usage.Unit = "张"

	if len(out.Items) == 0 {
		return ai.ImageResponse{}, &ai.Error{
			Kind: ai.KindEmptyOutput, Model: im.model.Model,
			Detail: "方舟返回 0 张可用图片（data 为空或全部带 error）",
		}
	}
	return out, nil
}

// normalizeSize 统一尺寸写法：方舟要 "1024x1024"，历史配置里常见 "1024*1024"。
func normalizeSize(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	return strings.ReplaceAll(s, "*", "x")
}

// parseSize 解析 "1024x1024" 成宽高；解析不出返回 ok=false。
func parseSize(s string) (int, int, bool) {
	s = normalizeSize(s)
	if s == "" {
		return 0, 0, false
	}
	parts := strings.SplitN(s, "x", 2)
	if len(parts) != 2 {
		return 0, 0, false
	}
	w, err1 := strconv.Atoi(parts[0])
	h, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil {
		return 0, 0, false
	}
	return w, h, true
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}
