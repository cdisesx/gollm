package ark_test

// 主流程测试：用 httptest 起假方舟，验证请求形状与响应解析。
//
// ★ 为什么不上真实网络：这些断言要的是「我们发出的 JSON 长什么样」，
// 真实调用既慢又花钱，且方舟一改字段测试就红。协议形状用假服务锁死，
// 真实连通性交给 probes/llm（需要 Key 时手动跑）。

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
	"github.com/cdisesx/gollm/protocol/ark"
)

// fakeArk 记录最近一次请求，并按路由返回预置响应。
type fakeArk struct {
	lastPath string
	lastBody map[string]any
	handler  func(w http.ResponseWriter, r *http.Request)
}

func (f *fakeArk) start(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.lastPath = r.URL.Path
		if r.Body != nil {
			raw, _ := io.ReadAll(r.Body)
			if len(raw) > 0 {
				_ = json.Unmarshal(raw, &f.lastBody)
			}
		}
		if got := r.Header.Get("Authorization"); !strings.HasPrefix(got, "Bearer ") {
			t.Errorf("缺少 Bearer 鉴权头，实际 %q", got)
		}
		f.handler(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// TestImageGenerate 图像：尺寸写法归一、参考图编码、失败项不计张数。
func TestImageGenerate(t *testing.T) {
	f := &fakeArk{}
	f.handler = func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{
			"model": "doubao-seedream-4-0-250828",
			"data": []map[string]any{
				{"url": "https://cdn.example.com/a.png", "size": "2048x2048"},
				{"error": map[string]string{"code": "OutputImageSensitiveContentDetected", "message": "blocked"}},
			},
			"usage": map[string]any{"generated_images": 1},
		})
	}
	srv := f.start(t)

	c := ark.New(srv.URL, "test-key", 5*time.Second)
	img := ark.NewImage(c, ai.Model{Model: "doubao-seedream-4-0-250828"})

	resp, err := img.Generate(context.Background(), ai.ImageRequest{
		Model:  "doubao-seedream-4-0-250828",
		Prompt: "一只猫",
		Size:   "1024*1024", // 百炼写法，方舟要 1024x1024
		N:      2,
	})
	if err != nil {
		t.Fatalf("Generate 失败: %v", err)
	}

	if f.lastPath != "/api/v3/images/generations" {
		t.Fatalf("路径不符: %s", f.lastPath)
	}
	if got := f.lastBody["size"]; got != "1024x1024" {
		t.Fatalf("尺寸未归一为 x 写法: %v", got)
	}
	if got := f.lastBody["response_format"]; got != "url" {
		t.Fatalf("response_format 应为 url: %v", got)
	}
	// 带 error 的项必须被丢弃：它是"部分失败"，不能计入按张计费
	if len(resp.Items) != 1 {
		t.Fatalf("应只有 1 张可用图，实际 %d", len(resp.Items))
	}
	if resp.Items[0].Width != 2048 || resp.Items[0].Height != 2048 {
		t.Fatalf("尺寸解析错误: %dx%d", resp.Items[0].Width, resp.Items[0].Height)
	}
	if resp.Usage.Images != 1 {
		t.Fatalf("计费用量应为 1，实际 %d", resp.Usage.Images)
	}
}

// TestImageAllFailed 全部失败时必须报错，而不是返回空结果让上游"成功但没东西"。
func TestImageAllFailed(t *testing.T) {
	f := &fakeArk{}
	f.handler = func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{
			"data": []map[string]any{
				{"error": map[string]string{"code": "Sensitive", "message": "blocked"}},
			},
		})
	}
	srv := f.start(t)

	img := ark.NewImage(ark.New(srv.URL, "k", time.Second), ai.Model{Model: "m"})
	_, err := img.Generate(context.Background(), ai.ImageRequest{Prompt: "x"})
	if err == nil {
		t.Fatal("全部失败应返回错误")
	}
	if ai.KindOf(err) != ai.KindEmptyOutput {
		t.Fatalf("错误分类应为 empty_output，实际 %v", ai.KindOf(err))
	}
}

// TestVideoSubmit 视频提交：content 结构、分辨率小写、透传 ratio。
func TestVideoSubmit(t *testing.T) {
	f := &fakeArk{}
	f.handler = func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"id": "cgt-20251125163544-qrj4f"})
	}
	srv := f.start(t)

	v := ark.NewVideo(ark.New(srv.URL, "k", 5*time.Second), ai.Model{Model: "doubao-seedance-1-0-pro-250528"})
	task, err := v.Submit(context.Background(), ai.VideoRequest{
		Model:      "doubao-seedance-1-0-pro-250528",
		Prompt:     "女孩抱着狐狸",
		Resolution: "720P",
		Duration:   5,
		Options:    map[string]any{"ratio": "16:9", "watermark": false},
	})
	if err != nil {
		t.Fatalf("Submit 失败: %v", err)
	}
	if task.ProviderTaskID != "cgt-20251125163544-qrj4f" {
		t.Fatalf("任务 ID 解析错误: %s", task.ProviderTaskID)
	}
	if f.lastPath != "/api/v3/contents/generations/tasks" {
		t.Fatalf("路径不符: %s", f.lastPath)
	}
	if got := f.lastBody["resolution"]; got != "720p" {
		t.Fatalf("分辨率应转小写: %v", got)
	}
	if got := f.lastBody["duration"]; got != float64(5) {
		t.Fatalf("时长传递错误: %v", got)
	}
	content, ok := f.lastBody["content"].([]any)
	if !ok || len(content) == 0 {
		t.Fatalf("content 结构错误: %v", f.lastBody["content"])
	}
	first, _ := content[0].(map[string]any)
	if first["type"] != "text" || first["text"] != "女孩抱着狐狸" {
		t.Fatalf("content[0] 应为文本块: %v", first)
	}
	if f.lastBody["ratio"] != "16:9" {
		t.Fatalf("Options 未透传: %v", f.lastBody["ratio"])
	}
}

// TestVideoPoll 状态映射：succeeded / 中间态 / 失败终态。
func TestVideoPoll(t *testing.T) {
	cases := []struct {
		name     string
		status   string
		wantStat ai.VideoStatus
		wantURL  string
	}{
		{"成功", "succeeded", ai.VideoSucceeded, "https://cdn.example.com/v.mp4"},
		{"排队", "queued", ai.VideoRunning, ""},
		{"运行中", "running", ai.VideoRunning, ""},
		{"失败", "failed", ai.VideoFailed, ""},
		{"已取消", "cancelled", ai.VideoFailed, ""},
		{"超时", "expired", ai.VideoFailed, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeArk{}
			f.handler = func(w http.ResponseWriter, r *http.Request) {
				body := map[string]any{"id": "cgt-x", "status": tc.status}
				if tc.status == "succeeded" {
					body["content"] = map[string]any{"video_url": tc.wantURL}
					body["usage"] = map[string]any{"duration": 5}
				}
				if tc.status == "failed" {
					body["error"] = map[string]string{"code": "InternalError", "message": "boom"}
				}
				writeJSON(w, 200, body)
			}
			srv := f.start(t)

			v := ark.NewVideo(ark.New(srv.URL, "k", 5*time.Second), ai.Model{Model: "m"})
			p, err := v.Poll(context.Background(), "cgt-x")
			if err != nil {
				t.Fatalf("Poll 失败: %v", err)
			}
			if p.Status != tc.wantStat {
				t.Fatalf("状态映射错误: 期望 %s 实际 %s", tc.wantStat, p.Status)
			}
			if tc.wantURL != "" && p.URL != tc.wantURL {
				t.Fatalf("视频地址错误: %s", p.URL)
			}
			if tc.status == "succeeded" && p.Seconds != 5 {
				t.Fatalf("时长应回填 5，实际 %v", p.Seconds)
			}
		})
	}
}

// TestErrorMapping 错误分类：404 是配置问题不可重试，401 是鉴权，429 可退避。
func TestErrorMapping(t *testing.T) {
	cases := []struct {
		status int
		want   ai.ErrorKind
	}{
		{401, ai.KindAuth},
		{403, ai.KindAuth},
		{404, ai.KindModelNotFound},
		{429, ai.KindRateLimited},
		{400, ai.KindBadContract},
		{500, ai.KindServiceFault},
	}
	for _, tc := range cases {
		f := &fakeArk{}
		f.handler = func(w http.ResponseWriter, r *http.Request) {
			writeJSON(w, tc.status, map[string]any{
				"error": map[string]string{"code": "X", "message": "err"},
			})
		}
		srv := f.start(t)

		img := ark.NewImage(ark.New(srv.URL, "k", time.Second), ai.Model{Model: "m"})
		_, err := img.Generate(context.Background(), ai.ImageRequest{Prompt: "x"})
		if err == nil {
			t.Fatalf("status %d 应报错", tc.status)
		}
		if got := ai.KindOf(err); got != tc.want {
			t.Fatalf("status %d 分类错误: 期望 %s 实际 %s", tc.status, tc.want, got)
		}
	}
}

// TestBaseURLNormalize 宿主把 /api/v3 也填进 base_url 时不能拼出双前缀。
func TestBaseURLNormalize(t *testing.T) {
	f := &fakeArk{}
	f.handler = func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, map[string]any{"id": "cgt-1"})
	}
	srv := f.start(t)

	// 故意带 /api/v3（很多人习惯这么填）
	c := ark.New(srv.URL+"/api/v3", "k", 5*time.Second)
	v := ark.NewVideo(c, ai.Model{Model: "m"})
	if _, err := v.Submit(context.Background(), ai.VideoRequest{Prompt: "x"}); err != nil {
		t.Fatalf("Submit 失败: %v", err)
	}
	if f.lastPath != "/api/v3/contents/generations/tasks" {
		t.Fatalf("路径被拼错: %s", f.lastPath)
	}
}
