package dashscope

import (
	"context"
	"strings"

	"github.com/cdisesx/gollm/ai"
)

// NewImage 构造图像生成能力（Qwen-Image 系列）。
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

	payload := map[string]any{
		"model": im.model.Model,
		"input": map[string]any{
			"messages": []map[string]any{{"role": "user", "content": content}},
		},
		"parameters": map[string]any{
			"size":          size,
			"n":             n,
			"prompt_extend": true,
			"watermark":     false,
		},
	}

	var resp struct {
		Output struct {
			Choices []struct {
				Message struct {
					Content []struct {
						Image string `json:"image"`
					} `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		} `json:"output"`
		Usage struct {
			Width  int `json:"width"`
			Height int `json:"height"`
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
	items := make([]ai.ImageItem, 0, len(resp.Output.Choices[0].Message.Content))
	for _, c := range resp.Output.Choices[0].Message.Content {
		if c.Image == "" {
			continue
		}
		items = append(items, ai.ImageItem{
			URL:    c.Image,
			MIME:   "image/png",
			Width:  resp.Usage.Width,
			Height: resp.Usage.Height,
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
