package dashscope

import (
	"context"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/cdisesx/gollm/ai"
)

// NewSpeech 构造语音能力（合成 / 造音色 / 复刻）。
func NewSpeech(c *Client, m ai.Model) ai.Speech {
	return &speechAdapter{client: c, model: m}
}

type speechAdapter struct {
	client *Client
	model  ai.Model
}

// Synth 语音合成，返回音频下载 URL（供应商侧通常 24h 有效）。
func (s *speechAdapter) Synth(ctx context.Context, req ai.SpeechRequest) (ai.SpeechResponse, error) {
	if strings.TrimSpace(req.Text) == "" {
		return ai.SpeechResponse{}, &ai.Error{Kind: ai.KindBadContract, Model: s.model.Model, Detail: "text 为空"}
	}
	// 提示词字段名由注册表声明：音频生成类模型（如 qwen-audio-3.1-tts-next）
	// 只认 text_prompt，发 text 会被判「text_prompt must not be empty」；
	// 而 TTS 类（cosyvoice）只认 text。不写死是因为这属于模型契约差异，
	// 不是供应商差异——同一个端点下挂了两种字段约定的模型。
	promptField := "text"
	if s.model.Params != nil {
		if v, ok := s.model.Params["prompt_field"]; ok && strings.TrimSpace(v) != "" {
			promptField = v
		}
	}
	input := map[string]any{promptField: req.Text}
	// 音色：请求优先，其次用注册表里的默认值（params.voice）。
	//
	// ★ 为什么必须允许默认值：cosyvoice 对「模型 + 音色」这一对是强校验的，
	// 不传 voice 直接报 418（错误体只有 "Engine return error code: 418"，
	// 完全看不出是音色缺失），而 v3 系列的音色名与 v2 不通用。
	// 让模型自带一个已验证可用的默认音色，才能做到「不传参数也能出声」。
	voice := req.Voice
	if voice == "" && s.model.Params != nil {
		voice = s.model.Params["voice"]
	}
	if voice != "" {
		input["voice"] = voice
	}
	if req.Instruction != "" {
		input["instruction"] = req.Instruction
	}
	format := req.Format
	if format == "" {
		format = "mp3"
	}
	input["format"] = format
	// ★ 语速参数名是 rate（不是 speech_rate），P0 探针已实测。
	if req.Rate > 0 {
		input["rate"] = req.Rate
	}
	// ★ 音高参数名是 pitch，取值 [0.5, 2.0]，1 = 原声。
	//   同样是探针实测：pitch 被接受且真的改变基频（同参重跑 md5 不同），
	//   而 emotion / enable_ssml / language_hints 在 v3.5-plus 上被静默忽略
	//   （输出与不传时 md5 完全相同），所以不要往这里加那几个。
	if req.Pitch > 0 {
		input["pitch"] = req.Pitch
	}

	payload := map[string]any{"model": s.model.Model, "input": input}
	var resp struct {
		Output struct {
			Audio struct {
				URL string `json:"url"`
			} `json:"audio"`
		} `json:"output"`
		RequestID string `json:"request_id"`
	}
	if err := s.client.postJSON(ctx, "/api/v1/services/audio/tts/SpeechSynthesizer", payload, &resp); err != nil {
		return ai.SpeechResponse{}, decorate(err, s.model)
	}
	if resp.Output.Audio.URL == "" {
		return ai.SpeechResponse{}, &ai.Error{
			Kind: ai.KindEmptyOutput, Model: s.model.Model,
			Detail: "未返回 audio.url（request_id=" + resp.RequestID + "）",
		}
	}
	return ai.SpeechResponse{
		AudioURL: resp.Output.Audio.URL,
		MIME:     mimeOf(format),
		Model:    s.model.Model,
		Usage:    ai.Usage{Unit: "char", Chars: utf8.RuneCountInString(req.Text)},
	}, nil
}

// Design 文字描述造音色。
func (s *speechAdapter) Design(ctx context.Context, req ai.VoiceDesignRequest) (ai.VoiceRef, error) {
	if strings.TrimSpace(req.Prompt) == "" {
		return ai.VoiceRef{}, &ai.Error{Kind: ai.KindBadContract, Model: s.model.Model, Detail: "voice_prompt 为空"}
	}
	// 供应商约束：预览文本 15~200 字（按字符计）。
	n := utf8.RuneCountInString(req.PreviewText)
	if n < 15 || n > 200 {
		return ai.VoiceRef{}, &ai.Error{
			Kind: ai.KindBadContract, Model: s.model.Model,
			Detail: fmt.Sprintf("preview_text 长度 %d 超出 [15,200]", n),
		}
	}
	input := map[string]any{
		"action":       "create_voice",
		"target_model": s.model.Model, // 须与后续合成模型一致
		"voice_prompt": req.Prompt,
		"preview_text": req.PreviewText,
		"prefix":       "vv",
	}
	if len(req.Lang) > 0 {
		input["language_hints"] = req.Lang
	}
	payload := map[string]any{"model": "voice-enrollment", "input": input}
	return s.createVoice(ctx, payload, nil)
}

// Clone 参考音频复刻音色。
//
// ★ P1 只接受公网 URL：本地文件需要先走「上传换临时 URL」的两步流程（P4 媒体模块负责）。
// 在协议层偷偷读文件会把网络依赖藏进适配器，测试与排障都会变难。
func (s *speechAdapter) Clone(ctx context.Context, req ai.VoiceCloneRequest) (ai.VoiceRef, error) {
	if req.Audio.URL == "" {
		return ai.VoiceRef{}, ai.Unsupported("dashscope", s.model.Model,
			"clone 需要公网可访问的音频 URL（本地文件请先上传换 URL）")
	}
	input := map[string]any{
		"action":       "create_voice",
		"target_model": s.model.Model,
		"url":          req.Audio.URL,
		"prefix":       "vv",
	}
	if len(req.Lang) > 0 {
		input["language_hints"] = req.Lang
	}
	payload := map[string]any{"model": "voice-enrollment", "input": input}
	// oss:// 资源必须显式开启解析，否则被当成非法 URL。
	var hdrs map[string]string
	if strings.HasPrefix(req.Audio.URL, "oss://") {
		hdrs = map[string]string{"X-DashScope-OssResourceResolve": "enable"}
	}
	return s.createVoice(ctx, payload, hdrs)
}

func (s *speechAdapter) createVoice(ctx context.Context, payload any, hdrs map[string]string) (ai.VoiceRef, error) {
	var resp struct {
		Output struct {
			VoiceID string `json:"voice_id"`
		} `json:"output"`
		RequestID string `json:"request_id"`
	}
	if err := s.client.postJSONH(ctx, "/api/v1/services/audio/tts/customization", payload, &resp, hdrs); err != nil {
		return ai.VoiceRef{}, decorate(err, s.model)
	}
	if resp.Output.VoiceID == "" {
		return ai.VoiceRef{}, &ai.Error{
			Kind: ai.KindEmptyOutput, Model: s.model.Model,
			Detail: "未返回 voice_id（request_id=" + resp.RequestID + "）",
		}
	}
	return ai.VoiceRef{Provider: "dashscope", VoiceID: resp.Output.VoiceID, Model: s.model.Model}, nil
}

// decorate 补上 provider/model 上下文（不同适配器复用同一个 Client）。
func decorate(err error, m ai.Model) error {
	if e, ok := ai.As(err); ok {
		e.Provider = "dashscope"
		e.Model = m.Model
		return e
	}
	return err
}

func mimeOf(format string) string {
	switch format {
	case "wav":
		return "audio/wav"
	case "pcm":
		return "audio/L16"
	case "opus":
		return "audio/opus"
	default:
		return "audio/mpeg"
	}
}
