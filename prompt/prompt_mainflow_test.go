package prompt

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const samplePrompt = `# 意图路由：把用户一句话映射到封闭意图枚举
# 这份文件同时是格式示例

@id intent.route
@version v1
@desc 意图识别，输出 JSON
@model text.fast
@scene intent_route
@tag intent
@tag router
@var topic required 用户原话，尽量保留原文
@var scene default=works 当前场景：works / library / voice
@example user 帮我做三集短剧
@example assistant {"intent":"work.create","confidence":0.92}
@output {"type":"object","required":["intent","confidence"]}

====== system
你是漫剧工作台的意图路由器。
只输出 JSON，不要解释，不要 markdown 代码块。

====== user
用户说：{{topic}}
当前场景：{{scene}}

====== end
`

// TestPromptMainflow 主流程：解析 → 渲染 → 指纹 → 注册表 → 锁。
func TestPromptMainflow(t *testing.T) {
	spec, err := Parse("intent/route.prompt", []byte(samplePrompt))
	if err != nil {
		t.Fatalf("解析失败：%v", err)
	}

	// 1) 元信息
	if spec.ID != "intent.route" || spec.Version != "v1" {
		t.Fatalf("元信息错误：id=%q version=%q", spec.ID, spec.Version)
	}
	if spec.SceneName() != "intent_route" {
		t.Fatalf("场景应取 @scene，实际 %q", spec.SceneName())
	}
	if len(spec.Vars) != 2 || len(spec.Examples) != 2 {
		t.Fatalf("变量/示例数量错误：vars=%d examples=%d", len(spec.Vars), len(spec.Examples))
	}
	if spec.Output == nil || !strings.Contains(string(spec.Output.Schema), `"intent"`) {
		t.Fatalf("输出契约缺失")
	}
	// 段内容不应带入分隔行
	if strings.Contains(spec.System[0], "======") || strings.Contains(spec.User, "======") {
		t.Fatalf("正文混入了分隔符：system=%q user=%q", spec.System[0], spec.User)
	}

	// 2) 渲染：默认值生效
	r, err := spec.Render(map[string]string{"topic": "帮我做三集短剧"})
	if err != nil {
		t.Fatalf("渲染失败：%v", err)
	}
	if !strings.Contains(r.User, "用户说：帮我做三集短剧") {
		t.Fatalf("变量未替换：%q", r.User)
	}
	if !strings.Contains(r.User, "当前场景：works") {
		t.Fatalf("默认值未生效：%q", r.User)
	}
	if r.Vars["scene"] != "works" {
		t.Fatalf("生效值表缺少默认值：%v", r.Vars)
	}
	if !r.JSONMode || len(r.Schema) == 0 {
		t.Fatalf("有 @output 时应开启 JSON 模式")
	}
	if r.Scene != "intent_route" || r.Model != "text.fast" {
		t.Fatalf("场景/模型未透传：%q / %q", r.Scene, r.Model)
	}
	if len(r.System) != 1 || !strings.Contains(r.System[0], "意图路由器") {
		t.Fatalf("system 段异常：%v", r.System)
	}

	// 3) 渲染：显式覆盖默认值
	r2, _ := spec.Render(map[string]string{"topic": "找白青云的图", "scene": "library"})
	if !strings.Contains(r2.User, "当前场景：library") {
		t.Fatalf("显式值未覆盖默认值：%q", r2.User)
	}

	// 4) 指纹：稳定 + 内容敏感
	fp := spec.Fingerprint()
	if len(fp) != 16 {
		t.Fatalf("指纹应为 16 位，实际 %d", len(fp))
	}
	again, _ := Parse("intent/route.prompt", []byte(samplePrompt))
	if again.Fingerprint() != fp {
		t.Fatalf("同内容指纹不稳定：%s vs %s", fp, again.Fingerprint())
	}
	changed := strings.Replace(samplePrompt, "只输出 JSON，不要解释", "只输出 JSON", 1)
	c2, err := Parse("intent/route.prompt", []byte(changed))
	if err != nil {
		t.Fatalf("改文案后解析失败：%v", err)
	}
	if c2.Fingerprint() == fp {
		t.Fatalf("内容变化后指纹未变（版本归因会失效）")
	}

	// 5) 注册表：目录 → ID 由路径推断
	dir := t.TempDir()
	writeFile(t, filepath.Join(dir, "intent", "route.prompt"), samplePrompt)
	writeFile(t, filepath.Join(dir, "film", "episode_parse.prompt"), strings.NewReplacer(
		"@id intent.route", "@id film.episode_parse",
		"@version v1", "@version v2",
		"intent_route", "film_episode_parse",
	).Replace(samplePrompt))
	// 评测集目录不应被当成提示词
	writeFile(t, filepath.Join(dir, "eval", "intent.route.jsonl"), `{"vars":{"topic":"x"}}`)

	reg, err := Load(dir)
	if err != nil {
		t.Fatalf("加载注册表失败：%v", err)
	}
	if reg.Count() != 2 {
		t.Fatalf("应注册 2 条，实际 %d：%v", reg.Count(), reg.IDs())
	}
	if ids := reg.IDs(); ids[0] != "film.episode_parse" || ids[1] != "intent.route" {
		t.Fatalf("ID 应字典序：%v", ids)
	}
	if _, ok := reg.Get("film.episode_parse"); !ok {
		t.Fatalf("按 ID 取不到")
	}
	if _, err := reg.Render("nope.none", nil); err == nil {
		t.Fatalf("渲染未注册 ID 应报错")
	}

	// 6) 锁文件：生成 → 比对无漂移 → 改内容报漂移
	lockPath := filepath.Join(dir, "prompt.lock")
	if err := reg.BuildLock().Save(lockPath); err != nil {
		t.Fatalf("写锁失败：%v", err)
	}
	loaded, err := LoadLock(lockPath)
	if err != nil {
		t.Fatalf("读锁失败：%v", err)
	}
	if d := reg.Check(loaded); len(d) != 0 {
		t.Fatalf("刚生成就漂移：%+v", d)
	}

	// 版本号不变、内容偷改 → DriftContent（最危险的一种）
	writeFile(t, filepath.Join(dir, "intent", "route.prompt"),
		strings.Replace(samplePrompt, "不要解释", "可以解释", 1))
	reg2, err := Load(dir)
	if err != nil {
		t.Fatalf("重新加载失败：%v", err)
	}
	drifts := reg2.Check(loaded)
	if len(drifts) != 1 || drifts[0].Kind != DriftContent || drifts[0].ID != "intent.route" {
		t.Fatalf("应报 1 条内容漂移，实际 %+v", drifts)
	}
	if !strings.Contains(drifts[0].Describe(), "版本未变") {
		t.Fatalf("漂移描述不够直白：%s", drifts[0].Describe())
	}

	// 新增一条 → DriftAdded
	writeFile(t, filepath.Join(dir, "voice", "preview.prompt"), strings.NewReplacer(
		"@id intent.route", "@id voice.preview",
		"intent_route", "voice_preview",
	).Replace(samplePrompt))
	reg3, _ := Load(dir)
	drifts = reg3.Check(loaded)
	if len(drifts) != 2 {
		t.Fatalf("应报 2 条漂移（内容 + 新增），实际 %d：%+v", len(drifts), drifts)
	}
	var foundAdded bool
	for _, d := range drifts {
		if d.ID == "voice.preview" && d.Kind == DriftAdded {
			foundAdded = true
		}
	}
	if !foundAdded {
		t.Fatalf("未识别新增提示词：%+v", drifts)
	}
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}
