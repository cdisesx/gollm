package aikit_test

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/cdisesx/gollm/ai"
	"github.com/cdisesx/gollm/aikit"
	"github.com/cdisesx/gollm/llmjournal"
)

// TestAikitEndToEnd 三类能力走通「门面 → 协议 → 账本」，全部用本地假供应商，不访问网络。
//
// ★ 这是 P1 的验收测试：
//   - 文本：走 llmjournal.Journal（token 记账）
//   - 图像：走 ai.Recorder → AddMedia（张数 + 单价）
//   - 语音：走 ai.Recorder → AddTTS（字符数）
func TestAikitEndToEnd(t *testing.T) {
	mux := http.NewServeMux()

	mux.HandleFunc("/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"model":"deepseek-chat","choices":[{"message":{"content":"{\"scenes\":[]}"}}],"usage":{"prompt_tokens":30,"completion_tokens":10}}`)
	})
	mux.HandleFunc("/api/v1/services/aigc/multimodal-generation/generation", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"output":{"choices":[{"message":{"content":[{"image":"https://cdn/a.png"}]}}]},"usage":{"width":1024,"height":1024}}`)
	})
	mux.HandleFunc("/api/v1/services/audio/tts/SpeechSynthesizer", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"output":{"audio":{"url":"https://cdn/a.mp3"}}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	cfgJSON := fmt.Sprintf(`{
	  "schema_version": 2,
	  "providers": {
	    "ds":   { "protocol": "openai",    "base_url": %q, "api_key_env": "DS_KEY", "timeout": "10s" },
	    "dash": { "protocol": "dashscope", "base_url": %q, "api_key_env": "DASH_KEY", "timeout": "10s" }
	  },
	  "models": {
	    "text.fast":    { "provider": "ds",   "model": "deepseek-chat", "capabilities": ["text"] },
	    "image.std":    { "provider": "dash", "model": "qwen-image", "capabilities": ["image"], "price_per_unit": 0.1, "unit": "张" },
	    "speech.voice": { "provider": "dash", "model": "cosyvoice-v3.5-plus", "capabilities": ["speech"] }
	  },
	  "aliases": { "text": "text.fast", "image": "image.std", "speech": "speech.voice" }
	}`, srv.URL, srv.URL)
	cfg, err := ai.ParseConfig([]byte(cfgJSON))
	if err != nil {
		t.Fatalf("ParseConfig: %v", err)
	}

	rec := llmjournal.NewRecorder(llmjournal.Config{
		Enabled: false, // 只计数与内存观测，不落盘
		Prices:  llmjournal.DefaultPriceTable(),
	})
	defer rec.Close()

	client, err := aikit.New(cfg, aikit.Options{
		Keys:     map[string]string{"DS_KEY": "k1", "DASH_KEY": "k2"},
		Recorder: rec,
	})
	if err != nil {
		t.Fatalf("aikit.New: %v", err)
	}

	// ---- 文本 ----
	txt, err := client.Text("")
	if err != nil {
		t.Fatalf("Text: %v", err)
	}
	textCtx := ai.WithCallMeta(context.Background(), ai.CallMeta{Scenario: "script.parse", Session: "wk_1"})
	tr, err := txt.Generate(textCtx, ai.TextRequest{Messages: []ai.Message{{Role: "user", Text: "解析这段"}}})
	if err != nil {
		t.Fatalf("Generate text: %v", err)
	}
	if tr.Content != `{"scenes":[]}` || tr.Usage.PromptTokens != 30 {
		t.Fatalf("文本响应不符: %+v", tr)
	}

	// ---- 图像 ----
	img, err := client.Image("")
	if err != nil {
		t.Fatalf("Image: %v", err)
	}
	imgCtx := ai.WithCallMeta(context.Background(), ai.CallMeta{Scenario: "film.image", Session: "wk_1", BizID: "sht_7"})
	ir, err := img.Generate(imgCtx, ai.ImageRequest{
		Prompt: "女侠", Size: "1024*1024", N: 1,
		Refs: []ai.ImageRef{
			{URL: "https://cdn.example/ref.png"},
			// 宿主把本地图读成字节（Label 保留来源路径）—— 账本要记这个路径，
			// 否则观测页只能说"内联了 32KB"，说不出是哪张图。
			{Data: []byte("PNGDATA"), MIME: "image/png", Label: "assets/a/c1.png"},
		},
	})
	if err != nil {
		t.Fatalf("Generate image: %v", err)
	}
	if len(ir.Items) != 1 || ir.Items[0].URL == "" {
		t.Fatalf("图像响应不符: %+v", ir)
	}

	// ---- 语音 ----
	sp, err := client.Speech("")
	if err != nil {
		t.Fatalf("Speech: %v", err)
	}
	speechCtx := ai.WithCallMeta(context.Background(), ai.CallMeta{Scenario: "dub.synth", Session: "wk_1"})
	sr, err := sp.Synth(speechCtx, ai.SpeechRequest{
		Text: "你好，世界", Voice: "v1",
		Instruction: "温柔一点", Format: "wav", Rate: 0.9,
	})
	if err != nil || sr.AudioURL == "" {
		t.Fatalf("Synth: %+v %v", sr, err)
	}

	// ---- 账本断言 ----
	recent := rec.Recent(20)
	byKind := map[string]llmjournal.Record{}
	for _, r := range recent {
		byKind[r.Kind] = r
	}

	text, ok := byKind[""] // 历史兼容：Kind 空串 = LLM
	if !ok || text.PromptTokens != 30 || text.Scenario != "script.parse" {
		t.Fatalf("文本账本不符: %+v", text)
	}
	image, ok := byKind[llmjournal.KindImage]
	if !ok || image.Units != 1 || image.CostYuan != 0.1 || image.BizID != "sht_7" {
		t.Fatalf("图像账本不符: %+v", image)
	}
	// 观测页要看"喂了哪几张图、用什么尺寸"：参考图与参数必须穿过适配层
	if len(image.RequestRefs) != 2 ||
		image.RequestRefs[0] != "https://cdn.example/ref.png" ||
		image.RequestRefs[1] != "assets/a/c1.png" {
		t.Fatalf("图像参考图未记账: %+v", image.RequestRefs)
	}
	if image.RequestParams["size"] != "1024*1024" || image.RequestParams["n"] != 1 {
		t.Fatalf("图像参数未记账: %+v", image.RequestParams)
	}
	tts, ok := byKind[llmjournal.KindTTS]
	if !ok || tts.Chars != 5 || tts.Voice != "v1" || tts.Scenario != "dub.synth" {
		t.Fatalf("语音账本不符: %+v", tts)
	}
	// 待合成全文 + 语气/格式/语速：缺了就只能看到"5 个字符"
	if tts.RequestText != "你好，世界" {
		t.Fatalf("TTS 文本未记账: %q", tts.RequestText)
	}
	if tts.RequestParams["instruction"] != "温柔一点" ||
		tts.RequestParams["format"] != "wav" || tts.RequestParams["rate"] != 0.9 {
		t.Fatalf("TTS 参数未记账: %+v", tts.RequestParams)
	}
}

// TestPromptFingerprintReachesLedger 跨包契约：ai.CallMeta.Prompt → llmjournal.Meta → Record.Prompt。
//
// 这条链断了不会报错，只会让「换了一版提示词之后成本/效果变化」永远无法归因，
// 所以必须有测试钉住。
func TestPromptFingerprintReachesLedger(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"model":"deepseek-chat","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":5,"completion_tokens":1}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	cfg, err := ai.ParseConfig([]byte(fmt.Sprintf(`{
	  "schema_version": 2,
	  "providers": { "ds": { "protocol": "openai", "base_url": %q, "api_key_env": "DS_KEY" } },
	  "models": { "text.fast": { "provider": "ds", "model": "deepseek-chat", "capabilities": ["text"] } },
	  "aliases": { "text": "text.fast" }
	}`, srv.URL)))
	if err != nil {
		t.Fatal(err)
	}
	rec := llmjournal.NewRecorder(llmjournal.Config{Enabled: false, Prices: llmjournal.DefaultPriceTable()})
	defer rec.Close()
	client, err := aikit.New(cfg, aikit.Options{Keys: map[string]string{"DS_KEY": "k"}, Recorder: rec})
	if err != nil {
		t.Fatal(err)
	}
	txt, err := client.Text("")
	if err != nil {
		t.Fatal(err)
	}

	ctx := ai.WithCallMeta(context.Background(), ai.CallMeta{
		Scenario: "intent_route",
		Session:  "s1",
		Prompt:   "a1b2c3d4e5f60718",
	})
	if _, err := txt.Generate(ctx, ai.TextRequest{Messages: []ai.Message{{Role: "user", Text: "hi"}}}); err != nil {
		t.Fatal(err)
	}

	recs := rec.Recent(1)
	if len(recs) != 1 {
		t.Fatalf("应有 1 条记录，实际 %d", len(recs))
	}
	r := recs[0]
	if r.Prompt != "a1b2c3d4e5f60718" {
		t.Fatalf("指纹未进账本：%q", r.Prompt)
	}
	if r.Scenario != "intent_route" || r.Session != "s1" {
		t.Fatalf("场景/会话丢失：%q / %q", r.Scenario, r.Session)
	}
}
