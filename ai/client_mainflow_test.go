package ai_test

import (
	"context"
	"errors"
	"testing"

	"github.com/cdisesx/gollm/ai"
)

// ============================================================================
// 假实现
// ============================================================================

type fakeText struct {
	out string
	err error
}

func (f fakeText) Generate(_ context.Context, _ ai.TextRequest) (ai.TextResponse, error) {
	return ai.TextResponse{Content: f.out, Model: "fake"}, f.err
}

type fakeImage struct {
	n   int
	err error
}

func (f fakeImage) Generate(_ context.Context, _ ai.ImageRequest) (ai.ImageResponse, error) {
	if f.err != nil {
		return ai.ImageResponse{}, f.err
	}
	items := make([]ai.ImageItem, f.n)
	for i := range items {
		items[i] = ai.ImageItem{URL: "https://example.com/a.png"}
	}
	return ai.ImageResponse{Items: items}, nil
}

type fakeSpeech struct{ err error }

func (f fakeSpeech) Synth(_ context.Context, req ai.SpeechRequest) (ai.SpeechResponse, error) {
	if f.err != nil {
		return ai.SpeechResponse{}, f.err
	}
	return ai.SpeechResponse{AudioURL: "https://example.com/a.mp3"}, nil
}
func (f fakeSpeech) Design(context.Context, ai.VoiceDesignRequest) (ai.VoiceRef, error) {
	return ai.VoiceRef{VoiceID: "v1"}, nil
}
func (f fakeSpeech) Clone(context.Context, ai.VoiceCloneRequest) (ai.VoiceRef, error) {
	return ai.VoiceRef{VoiceID: "v2"}, nil
}

type fakeRecorder struct {
	media  []ai.MediaEntry
	speech []ai.SpeechEntry
}

func (r *fakeRecorder) RecordMedia(e ai.MediaEntry)   { r.media = append(r.media, e) }
func (r *fakeRecorder) RecordSpeech(e ai.SpeechEntry) { r.speech = append(r.speech, e) }

func fakeFactory(cap ai.Capability) ai.Factory {
	return func(ai.Provider, ai.Model, string) (ai.Bundle, error) {
		b := ai.Bundle{}
		switch cap {
		case ai.CapText:
			b.Text = fakeText{out: "ok"}
		case ai.CapImage:
			b.Image = fakeImage{n: 2}
		case ai.CapSpeech:
			b.Speech = fakeSpeech{}
		}
		return b, nil
	}
}

func newClient(t *testing.T, cap ai.Capability, rec ai.Recorder) *ai.Client {
	t.Helper()
	c := mustConfig(t)
	opts := []ai.Option{ai.WithFactory("openai", fakeFactory(cap)), ai.WithFactory("dashscope", fakeFactory(cap))}
	if rec != nil {
		opts = append(opts, ai.WithRecorder(rec))
	}
	return ai.New(c, opts...)
}

// TestClientCapabilityRouting 能力路由与包装。
func TestClientCapabilityRouting(t *testing.T) {
	rec := &fakeRecorder{}
	c := newClient(t, ai.CapImage, rec)

	img, err := c.Image("")
	if err != nil {
		t.Fatalf("Image: %v", err)
	}
	ctx := ai.WithCallMeta(context.Background(), ai.CallMeta{Scenario: "film.image", Session: "wk_1", BizID: "sht_7"})
	resp, err := img.Generate(ctx, ai.ImageRequest{Prompt: "女侠"})
	if err != nil || len(resp.Items) != 2 {
		t.Fatalf("Generate: %+v %v", resp, err)
	}
	if len(rec.media) != 1 {
		t.Fatalf("应记录 1 条媒体用量，实际 %d", len(rec.media))
	}
	e := rec.media[0]
	if e.Kind != "image" || e.Model != "image.std" || e.Units != 2 || e.Scenario != "film.image" || e.BizID != "sht_7" {
		t.Fatalf("媒体记录字段不符: %+v", e)
	}
	if e.PricePerUnit != 0.1 || e.CostYuan != 0.2 {
		t.Fatalf("金额计算不符: %+v", e)
	}
}

// TestClientImageFailureStillRecorded 失败也要记账（数量 0、成本 0），否则会漏掉错误率统计。
func TestClientImageFailureStillRecorded(t *testing.T) {
	rec := &fakeRecorder{}
	c := mustConfig(t)
	client := ai.New(c,
		ai.WithFactory("dashscope", func(ai.Provider, ai.Model, string) (ai.Bundle, error) {
			return ai.Bundle{Image: fakeImage{err: errors.New("boom")}}, nil
		}),
		ai.WithRecorder(rec),
	)
	img, err := client.Image("image.std")
	if err != nil {
		t.Fatalf("Image: %v", err)
	}
	if _, err := img.Generate(context.Background(), ai.ImageRequest{Prompt: "x"}); err == nil {
		t.Fatal("应返回错误")
	}
	if len(rec.media) != 1 || rec.media[0].Status != "error" || rec.media[0].Units != 0 || rec.media[0].CostYuan != 0 {
		t.Fatalf("失败记录不符: %+v", rec.media)
	}
}

// TestClientSpeechRecording 语音按字符记账。
func TestClientSpeechRecording(t *testing.T) {
	rec := &fakeRecorder{}
	c := newClient(t, ai.CapSpeech, rec)
	sp, err := c.Speech("speech.voice")
	if err != nil {
		t.Fatalf("Speech: %v", err)
	}
	text := "你好，世界" // 5 个字符
	if _, err := sp.Synth(context.Background(), ai.SpeechRequest{Text: text, Voice: "v1"}); err != nil {
		t.Fatalf("Synth: %v", err)
	}
	if len(rec.speech) != 1 || rec.speech[0].Chars != 5 || rec.speech[0].Voice != "v1" {
		t.Fatalf("语音记录不符: %+v", rec.speech)
	}
}

// TestClientErrors 未注册协议 / 能力缺失。
func TestClientErrors(t *testing.T) {
	c := mustConfig(t)
	client := ai.New(c) // 不注册任何 factory
	if _, err := client.Text(""); err == nil {
		t.Fatal("未注册协议应报错")
	} else if e, ok := ai.As(err); !ok || e.Kind != ai.KindUnsupported {
		t.Fatalf("错误分类不符: %v", err)
	}

	// 声明的能力与请求不一致 → 直接拒绝，不发请求
	if _, err := client.Image("text.fast"); err == nil {
		t.Fatal("能力不匹配应报错")
	} else if e, ok := ai.As(err); !ok || e.Kind != ai.KindCapabilityMismatch {
		t.Fatalf("错误分类不符: %v", err)
	}
}

// TestModelsSummary 摘要不含密钥。
func TestModelsSummary(t *testing.T) {
	c := newClient(t, ai.CapText, nil)
	models := c.Models()
	if len(models) != 4 {
		t.Fatalf("模型数不符: %d", len(models))
	}
	for _, m := range models {
		if m.Key == "" || m.Provider == "" {
			t.Fatalf("摘要字段缺失: %+v", m)
		}
	}
}
