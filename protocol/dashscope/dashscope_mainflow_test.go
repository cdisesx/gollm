package dashscope_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/cdisesx/gollm/ai"
	dashscope "github.com/cdisesx/gollm/protocol/dashscope"
)

// newServer 起一个假百炼：三个端点分别校验请求形状并回固定响应。
func newServer(t *testing.T, capture map[string]map[string]any) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()

	mux.HandleFunc("/api/v1/services/audio/tts/SpeechSynthesizer", func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			t.Errorf("缺少鉴权头")
		}
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		capture["synth"] = body
		_, _ = io.WriteString(w, `{"output":{"audio":{"url":"https://cdn.example.com/a.mp3"}},"request_id":"r1"}`)
	})

	mux.HandleFunc("/api/v1/services/audio/tts/customization", func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		capture["voice"] = body
		_, _ = io.WriteString(w, `{"output":{"voice_id":"cosyvoice-v-123"},"request_id":"r2"}`)
	})

	mux.HandleFunc("/api/v1/services/aigc/multimodal-generation/generation", func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		capture["image"] = body
		_, _ = io.WriteString(w, `{
			"output":{"choices":[{"message":{"content":[{"image":"https://cdn.example.com/a.png"}]}}]},
			"usage":{"width":928,"height":1664},
			"request_id":"r3"
		}`)
	})

	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv
}

func TestSpeechSynth(t *testing.T) {
	capture := map[string]map[string]any{}
	srv := newServer(t, capture)
	c := dashscope.New(srv.URL, "k", 5*time.Second)
	sp := dashscope.NewSpeech(c, ai.Model{Provider: "dashscope", Model: "cosyvoice-v3.5-plus", Capabilities: []string{"speech"}})

	resp, err := sp.Synth(context.Background(), ai.SpeechRequest{
		Text: "你好，世界", Voice: "v1", Rate: 1.2, Format: "wav", Instruction: "冷峻",
	})
	if err != nil {
		t.Fatalf("Synth: %v", err)
	}
	if resp.AudioURL == "" || resp.Usage.Chars != 5 {
		t.Fatalf("响应不符: %+v", resp)
	}

	body := capture["synth"]
	if body["model"] != "cosyvoice-v3.5-plus" {
		t.Fatalf("model: %v", body["model"])
	}
	input, _ := body["input"].(map[string]any)
	if input["voice"] != "v1" || input["rate"] != 1.2 || input["format"] != "wav" || input["instruction"] != "冷峻" {
		t.Fatalf("input 不符: %v", input)
	}
}

func TestVoiceDesignAndClone(t *testing.T) {
	capture := map[string]map[string]any{}
	srv := newServer(t, capture)
	c := dashscope.New(srv.URL, "k", 5*time.Second)
	m := ai.Model{Provider: "dashscope", Model: "cosyvoice-v3.5-plus"}
	sp := dashscope.NewSpeech(c, m)

	ref, err := sp.Design(context.Background(), ai.VoiceDesignRequest{
		Prompt: "清亮少年音", PreviewText: "这是一段用于预览的声音样例文本，长度合规。",
	})
	if err != nil {
		t.Fatalf("Design: %v", err)
	}
	if ref.VoiceID != "cosyvoice-v-123" || ref.Model != m.Model {
		t.Fatalf("VoiceRef 不符: %+v", ref)
	}
	body := capture["voice"]
	if body["model"] != "voice-enrollment" {
		t.Fatalf("customization model: %v", body["model"])
	}
	input, _ := body["input"].(map[string]any)
	if input["action"] != "create_voice" || input["target_model"] != m.Model || input["prefix"] != "vv" {
		t.Fatalf("design input 不符: %v", input)
	}

	// 预览文本过短 → 本地拦截（不发请求）
	if _, err := sp.Design(context.Background(), ai.VoiceDesignRequest{Prompt: "x", PreviewText: "太短"}); err == nil {
		t.Fatal("预览文本过短应报错")
	} else if ai.KindOf(err) != ai.KindBadContract {
		t.Fatalf("错误分类: %v", err)
	}

	// Clone 需要公网 URL
	if _, err := sp.Clone(context.Background(), ai.VoiceCloneRequest{Audio: ai.AudioRef{Path: "a.wav"}}); err == nil {
		t.Fatal("本地路径应被拒绝")
	} else if ai.KindOf(err) != ai.KindUnsupported {
		t.Fatalf("错误分类: %v", err)
	}
	if _, err := sp.Clone(context.Background(), ai.VoiceCloneRequest{Audio: ai.AudioRef{URL: "https://x/a.wav"}}); err != nil {
		t.Fatalf("Clone: %v", err)
	}
}

func TestImageGenerate(t *testing.T) {
	capture := map[string]map[string]any{}
	srv := newServer(t, capture)
	c := dashscope.New(srv.URL, "k", 5*time.Second)
	im := dashscope.NewImage(c, ai.Model{
		Provider: "dashscope", Model: "qwen-image",
		Params: map[string]string{"size": "928*1664"},
	})

	resp, err := im.Generate(context.Background(), ai.ImageRequest{
		Prompt: "女侠站在城门下",
		Refs:   []ai.ImageRef{{Data: []byte("img"), MIME: "image/png"}},
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(resp.Items) != 1 || resp.Items[0].URL == "" || resp.Usage.Images != 1 {
		t.Fatalf("响应不符: %+v", resp)
	}

	body := capture["image"]
	params, _ := body["parameters"].(map[string]any)
	if params["size"] != "928*1664" || params["n"] != float64(1) {
		t.Fatalf("参数不符: %v", params)
	}
	input, _ := body["input"].(map[string]any)
	msgs, _ := input["messages"].([]any)
	if len(msgs) != 1 {
		t.Fatalf("messages: %v", msgs)
	}
	msg, _ := msgs[0].(map[string]any)
	content, _ := msg["content"].([]any)
	if len(content) != 2 {
		t.Fatalf("content 应含 1 图 + 1 文本，实际 %v", content)
	}
	img, _ := content[0].(map[string]any)
	if !strings.HasPrefix(img["image"].(string), "data:image/png;base64,") {
		t.Fatalf("参考图未转 data URI: %v", img["image"])
	}
	txt, _ := content[1].(map[string]any)
	if txt["text"] != "女侠站在城门下" {
		t.Fatalf("提示词位置不符: %v", txt)
	}
}

// TestAuthErrorMapping 401 必须映射为 auth（不可重试）。
func TestAuthErrorMapping(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"code":"InvalidApiKey","message":"bad key"}`)
	}))
	defer srv.Close()

	c := dashscope.New(srv.URL, "bad", 3*time.Second)
	sp := dashscope.NewSpeech(c, ai.Model{Model: "cosyvoice"})
	_, err := sp.Synth(context.Background(), ai.SpeechRequest{Text: "hi"})
	if err == nil || ai.KindOf(err) != ai.KindAuth {
		t.Fatalf("应映射为 auth: %v", err)
	}
	if ai.Retryable(err) {
		t.Fatal("auth 错误不应可重试")
	}
}
