package dashscope

import (
	"context"
	"strconv"
	"strings"

	"github.com/cdisesx/gollm/ai"
)

// NewImage 构造图像生成能力（Qwen-Image / 万相系列共用多模态生成端点）。
func NewImage(c *Client, m ai.Model) ai.Image {
	return &imageAdapter{client: c, model: m}
}

type imageAdapter struct {
	client *Client
	model  ai.Model
}

// Generate 文生图 / 多图参考生成。
//
// 请求形状来自既有生产实现（多模态生成端点）：
//
//	content: [ {image: ref1}, {image: ref2}, {text: prompt} ]
func (im *imageAdapter) Generate(ctx context.Context, req ai.ImageRequest) (ai.ImageResponse, error) {
	if strings.TrimSpace(req.Prompt) == "" {
		return ai.ImageResponse{}, &ai.Error{Kind: ai.KindBadContract, Model: im.model.Model, Detail: "prompt 为空"}
	}
	size := req.Size
	if size == "" {
		size = im.model.Params["size"]
	}
	if size == "" {
		size = "1024*1024"
	}
	n := req.N
	if n <= 0 {
		n = 1
	}

	content := make([]map[string]string, 0, len(req.Refs)+1)
	for _, ref := range req.Refs {
		uri, err := imageURL(ref)
		if err != nil {
			return ai.ImageResponse{}, err
		}
		content = append(content, map[string]string{"image": uri})
	}
	content = append(content, map[string]string{"text": req.Prompt})

	// 模型名：请求级覆盖 > registry 声明（后台可切模型/规格）
	modelName := strings.TrimSpace(req.Model)
	if modelName == "" {
		modelName = im.model.Model
	}
	payload := map[string]any{
		"model": modelName,
		"input": map[string]any{
			"messages": []map[string]any{{"role": "user", "content": content}},
		},
		"parameters": im.parameters(size, n, req.Options),
	}

	var resp struct {
		Output struct {
			Choices []struct {
				Message struct {
					Content []struct {
						Image string `json:"image"`
						Text  string `json:"text"`
					} `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		} `json:"output"`
		Usage struct {
			// ★ 百炼的图像 usage 里没有 width/height，只有一个 "1488*704" 的 size
			//   和 image_count。早期版本按 width/height 解析，结果永远是 0 ——
			//   前端只能显示"未知尺寸"，而实际像素往往与请求值有微调（比例被吸附）。
			Size       string `json:"size"`
			ImageCount int    `json:"image_count"`
		} `json:"usage"`
		RequestID string `json:"request_id"`
	}
	if err := im.client.postJSON(ctx, "/api/v1/services/aigc/multimodal-generation/generation", payload, &resp); err != nil {
		return ai.ImageResponse{}, decorate(err, im.model)
	}
	if len(resp.Output.Choices) == 0 || len(resp.Output.Choices[0].Message.Content) == 0 {
		return ai.ImageResponse{}, &ai.Error{
			Kind: ai.KindEmptyOutput, Model: im.model.Model,
			Detail: "生图无结果（request_id=" + resp.RequestID + "）",
		}
	}
	w, h := parseSize(resp.Usage.Size)
	items := make([]ai.ImageItem, 0, len(resp.Output.Choices[0].Message.Content))
	for _, c := range resp.Output.Choices[0].Message.Content {
		if c.Image == "" {
			continue
		}
		items = append(items, ai.ImageItem{
			URL:    c.Image,
			MIME:   "image/png",
			Width:  w,
			Height: h,
		})
	}
	if len(items) == 0 {
		return ai.ImageResponse{}, &ai.Error{
			Kind: ai.KindEmptyOutput, Model: im.model.Model,
			Detail: "生图响应中没有 image 字段（request_id=" + resp.RequestID + "）",
		}
	}
	return ai.ImageResponse{
		Items: items,
		Model: im.model.Model,
		Usage: ai.Usage{Unit: "image", Images: len(items)},
	}, nil
}

// parameters 组装请求参数。
//
// ★ 合并顺序：模型注册表 params → 通用字段（size/n）→ 调用方 Options。
//
//	早先版本把 prompt_extend / watermark 写死在代码里，换模型就是踩雷：
//	万相 2.7 的参数表里根本没有 prompt_extend，多塞一个未声明字段
//	可能被判非法参数；而千问图像要靠它做提示词扩写，去掉又会让出图效果退化。
//	所以「带哪些参数」属于模型注册表的职责（providers.json 的 params），
//	代码只负责合并与类型转换，不再替任何厂商做主。
func (im *imageAdapter) parameters(size string, n int, opts map[string]any) map[string]any {
	out := make(map[string]any, len(im.model.Params)+len(opts)+2)
	for k, v := range im.model.Params {
		if k == "size" {
			continue // size 下面单独处理（req.Size 可能覆盖它）
		}
		out[k] = coerceParam(v)
	}
	out["size"] = size
	out["n"] = n
	for k, v := range opts {
		// nil 的语义是「这次不传」，不能发成 JSON null —— 有的供应商把 null
		// 当"显式清空"，有的直接判参数非法，两边都不是我们想要的。
		if v == nil {
			continue
		}
		out[k] = v
	}
	return out
}

// coerceParam 把注册表里的字符串参数转成 JSON 该有的类型。
//
// 注册表的 Params 是 map[string]string（便于人手编辑），但 parameters 里
// 布尔写成 "true" 是**字符串**，百炼会按字符串校验直接拒绝。
func coerceParam(v string) any {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "true":
		return true
	case "false":
		return false
	}
	if i, err := strconv.Atoi(v); err == nil {
		return i
	}
	return v
}

// parseSize 解析 "1488*704" 这类实际尺寸；解析不出来返回 0（未知，而不是猜）。
func parseSize(s string) (int, int) {
	parts := strings.FieldsFunc(s, func(r rune) bool { return r == '*' || r == 'x' || r == 'X' })
	if len(parts) != 2 {
		return 0, 0
	}
	w, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
	h, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err1 != nil || err2 != nil {
		return 0, 0
	}
	return w, h
}
