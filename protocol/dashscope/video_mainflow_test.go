package dashscope_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/cdisesx/gollm/ai"
	dashscope "github.com/cdisesx/gollm/protocol/dashscope"
)

// TestVideoSubmitAndPoll 覆盖视频生成主流程：
// 提交时必须带 X-DashScope-Async（漏了等于接口不存在），
// 轮询要能把 PENDING/RUNNING/SUCCEEDED 正确映射，并回传实际秒数。
func TestVideoSubmitAndPoll(t *testing.T) {
	var submitted map[string]any
	var asyncHeader string
	polls := 0

	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/services/aigc/video-generation/video-synthesis", func(w http.ResponseWriter, r *http.Request) {
		asyncHeader = r.Header.Get("X-DashScope-Async")
		_ = json.NewDecoder(r.Body).Decode(&submitted)
		_, _ = io.WriteString(w, `{"output":{"task_id":"t-123","task_status":"PENDING"},"request_id":"r1"}`)
	})
	mux.HandleFunc("/api/v1/tasks/t-123", func(w http.ResponseWriter, _ *http.Request) {
		polls++
		if polls < 3 {
			_, _ = io.WriteString(w, `{"output":{"task_id":"t-123","task_status":"RUNNING"}}`)
			return
		}
		_, _ = io.WriteString(w, `{"output":{"task_id":"t-123","task_status":"SUCCEEDED",
			"video_url":"https://cdn.example.com/v.mp4","usage":{"video_duration":5}}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	v := dashscope.NewVideo(dashscope.New(srv.URL, "sk-test", 0), ai.Model{
		Model: "wan2.5-t2v-preview",
		Unit:  "秒",
		Params: map[string]string{
			"prompt_extend": "true",
		},
	})

	task, err := v.Submit(context.Background(), ai.VideoRequest{
		Prompt:     "雨夜霓虹街头，一位剑客撑伞而立",
		Resolution: "720P",
		Duration:   5,
	})
	if err != nil {
		t.Fatalf("提交失败: %v", err)
	}
	if asyncHeader != "enable" {
		t.Fatalf("缺少 X-DashScope-Async: enable（实际 %q）", asyncHeader)
	}
	if task.ProviderTaskID != "t-123" {
		t.Fatalf("任务号错误: %s", task.ProviderTaskID)
	}
	if submitted["model"] != "wan2.5-t2v-preview" {
		t.Fatalf("模型名错误: %v", submitted["model"])
	}
	params, _ := submitted["parameters"].(map[string]any)
	if params["resolution"] != "720P" {
		t.Fatalf("分辨率未透传: %v", params)
	}
	if params["duration"] != float64(5) && params["duration"] != 5 {
		t.Fatalf("时长未透传: %v", params["duration"])
	}
	// 注册表里的默认参数要合并进来，且字符串 "true" 要转成布尔
	if params["prompt_extend"] != true {
		t.Fatalf("注册表默认参数未生效或未转布尔: %v", params["prompt_extend"])
	}

	// 前两次 RUNNING，第三次 SUCCEEDED
	for i := 0; i < 2; i++ {
		p, err := v.Poll(context.Background(), "t-123")
		if err != nil {
			t.Fatalf("轮询失败: %v", err)
		}
		if p.Status != ai.VideoRunning {
			t.Fatalf("第 %d 次轮询应为 RUNNING，实际 %s", i+1, p.Status)
		}
	}
	p, err := v.Poll(context.Background(), "t-123")
	if err != nil {
		t.Fatalf("轮询失败: %v", err)
	}
	if p.Status != ai.VideoSucceeded {
		t.Fatalf("应为 SUCCEEDED，实际 %s", p.Status)
	}
	if p.URL == "" || p.Seconds != 5 {
		t.Fatalf("产物或时长缺失: %+v", p)
	}
}

// TestVideoFailureMapping 厂商返回 FAILED 时必须是 Failed + 可读原因，不能静默成功。
func TestVideoFailureMapping(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/tasks/t-bad", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"output":{"task_status":"FAILED","message":"内容审核未通过"}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	v := dashscope.NewVideo(dashscope.New(srv.URL, "sk-test", 0), ai.Model{Model: "wan2.5-t2v-preview"})
	p, err := v.Poll(context.Background(), "t-bad")
	if err != nil {
		t.Fatalf("轮询不应报错: %v", err)
	}
	if p.Status != ai.VideoFailed {
		t.Fatalf("应为 FAILED，实际 %s", p.Status)
	}
	if !strings.Contains(p.Error, "审核") {
		t.Fatalf("失败原因丢失: %q", p.Error)
	}
}

// TestVideoFramesMediaArray 首尾帧/参考图必须落成 input.media[]。
//
// ★ 这条守的是一个很容易“静默退化”的行为：适配器早先只会把第一张图塞进
//
//	input.img_url（wan2.x 口径）。一旦有人在改协议时把 Frames 分支删掉，
//	请求仍然会成功提交、仍会出片——只是尾帧和参考图被悄悄丢掉了，
//	用户看到的只是“怎么不像我选的那张”。所以断言 payload 形状，而不是仅断言无错误。
func TestVideoFramesMediaArray(t *testing.T) {
	var submitted map[string]any
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/services/aigc/video-generation/video-synthesis", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&submitted)
		_, _ = io.WriteString(w, `{"output":{"task_id":"t-frames","task_status":"PENDING"}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	v := dashscope.NewVideo(dashscope.New(srv.URL, "sk-test", 0), ai.Model{Model: "wan3.0-video"})
	_, err := v.Submit(context.Background(), ai.VideoRequest{
		Prompt: "剑客收刀转身",
		Frames: []ai.VideoFrame{
			{Type: ai.FrameFirst, Image: ai.ImageRef{URL: "https://cdn.example.com/a.png"}},
			{Type: ai.FrameLast, Image: ai.ImageRef{URL: "https://cdn.example.com/b.png"}},
		},
	})
	if err != nil {
		t.Fatalf("提交失败: %v", err)
	}

	input, _ := submitted["input"].(map[string]any)
	if input == nil {
		t.Fatalf("payload 里没有 input: %v", submitted)
	}
	if _, bad := input["img_url"]; bad {
		t.Fatalf("有 Frames 时不该再写 img_url（会与 media 冲突）: %v", input)
	}
	raw, _ := input["media"].([]any)
	if len(raw) != 2 {
		t.Fatalf("media 应有 2 项，实际 %d: %v", len(raw), input["media"])
	}
	first, _ := raw[0].(map[string]any)
	last, _ := raw[1].(map[string]any)
	if first["type"] != "first_frame" || first["url"] != "https://cdn.example.com/a.png" {
		t.Fatalf("首帧不对: %v", first)
	}
	if last["type"] != "last_frame" || last["url"] != "https://cdn.example.com/b.png" {
		t.Fatalf("尾帧不对: %v", last)
	}
}

// TestVideoRefsStillImgURL 老调用方只填 Refs 时必须保持 img_url（向后兼容）。
func TestVideoRefsStillImgURL(t *testing.T) {
	var submitted map[string]any
	mux := http.NewServeMux()
	mux.HandleFunc("/api/v1/services/aigc/video-generation/video-synthesis", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&submitted)
		_, _ = io.WriteString(w, `{"output":{"task_id":"t-refs","task_status":"PENDING"}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	v := dashscope.NewVideo(dashscope.New(srv.URL, "sk-test", 0), ai.Model{Model: "wan2.5-i2v"})
	if _, err := v.Submit(context.Background(), ai.VideoRequest{
		Prompt: "雨夜",
		Refs:   []ai.ImageRef{{URL: "https://cdn.example.com/only.png"}},
	}); err != nil {
		t.Fatalf("提交失败: %v", err)
	}
	input, _ := submitted["input"].(map[string]any)
	if input["img_url"] != "https://cdn.example.com/only.png" {
		t.Fatalf("向后兼容被破坏，img_url = %v", input["img_url"])
	}
	if _, bad := input["media"]; bad {
		t.Fatalf("只给 Refs 时不该写 media: %v", input)
	}
}
