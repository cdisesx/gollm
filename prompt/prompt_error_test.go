package prompt

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestParseErrors 契约必须「严格失败」：错误路径要能被单测钉住，
// 否则模板一多，就会有人把 `{{topic}}` 写在 ====== 之前而毫无察觉。
func TestParseErrors(t *testing.T) {
	cases := []struct {
		name string
		file string
		body string
		code string
		hint string
	}{
		{
			name: "头部混入正文",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n你是路由器\n====== system\nx\n",
			code: CodeSyntax, hint: "====== 之后",
		},
		{
			name: "未知指令",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n@foo bar\n====== system\nx\n",
			code: CodeSyntax, hint: "未知指令",
		},
		{
			name: "未知段名",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n====== prompt\nx\n",
			code: CodeSyntax, hint: "未知段名",
		},
		{
			name: "使用未声明变量",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n====== user\n你好 {{topic}}\n",
			code: CodeVars, hint: "未声明",
		},
		{
			name: "死变量",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n@var topic required 原话\n====== system\nx\n",
			code: CodeVars, hint: "未使用",
		},
		{
			name: "变量名非 snake_case",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n@var Topic required 原话\n====== user\n{{Topic}}\n",
			code: CodeMeta, hint: "不合法",
		},
		{
			name: "变量重复声明",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n@var topic required 原话\n@var topic default=x 又一遍\n====== user\n{{topic}}\n",
			code: CodeVars, hint: "重复声明",
		},
		{
			name: "ID 与路径不符",
			file: "intent/route.prompt",
			body: "@id intent.router\n@version v1\n====== system\nx\n",
			code: CodeMeta, hint: "不一致",
		},
		{
			name: "缺少版本",
			file: "intent/route.prompt",
			body: "@id intent.route\n====== system\nx\n",
			code: CodeMeta, hint: "@version",
		},
		{
			name: "版本号格式非法",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version 1.0\n====== system\nx\n",
			code: CodeMeta, hint: "不合法",
		},
		{
			name: "ID 非法",
			file: "route.prompt",
			body: "@id route\n@version v1\n====== system\nx\n",
			code: CodeMeta, hint: "不合法",
		},
		{
			name: "输出契约非法 JSON",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n@output {bad json}\n====== system\nx\n",
			code: CodeSyntax, hint: "@output",
		},
		{
			name: "示例角色非法",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n@example bot hi\n====== system\nx\n",
			code: CodeSyntax, hint: "角色",
		},
		{
			name: "没有任何正文",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n",
			code: CodeMeta, hint: "没有任何正文",
		},
		{
			name: "段重复",
			file: "intent/route.prompt",
			body: "@id intent.route\n@version v1\n====== system\na\n====== system\nb\n",
			code: CodeSyntax, hint: "重复",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := Parse(c.file, []byte(c.body))
			if err == nil {
				t.Fatalf("应报错但没有")
			}
			var pe *Error
			if !errors.As(err, &pe) {
				t.Fatalf("错误类型不是 *prompt.Error：%T", err)
			}
			if pe.Code != c.code {
				t.Fatalf("错误码应为 %s，实际 %s（%v）", c.code, pe.Code, err)
			}
			if !strings.Contains(err.Error(), c.hint) {
				t.Fatalf("错误信息应包含 %q，实际 %q", c.hint, err.Error())
			}
			// 有行号才好改
			if pe.Line == 0 && pe.Code != CodeMeta {
				t.Fatalf("语法/契约错误应带行号：%v", err)
			}
		})
	}
}

// TestRenderErrors 渲染期严格性。
func TestRenderErrors(t *testing.T) {
	spec, err := Parse("intent/route.prompt", []byte(samplePrompt))
	if err != nil {
		t.Fatal(err)
	}

	// 缺必填
	if _, err := spec.Render(nil); err == nil {
		t.Fatalf("缺必填变量应报错")
	} else if !strings.Contains(err.Error(), "topic") {
		t.Fatalf("错误信息应点名缺哪个变量：%v", err)
	}

	// 传了未声明变量（常见拼写错误）
	_, err = spec.Render(map[string]string{"topic": "x", "topics": "y"})
	if err == nil || !strings.Contains(err.Error(), "topics") {
		t.Fatalf("未声明变量应报错并点名：%v", err)
	}

	// 空字符串视同未提供（业务侧表单里空的输入不该被当成有效值）
	if _, err := spec.Render(map[string]string{"topic": "   "}); err == nil {
		t.Fatalf("空白必填值应报错")
	}
}

// TestLoadErrors 注册表加载级错误。
func TestLoadErrors(t *testing.T) {
	t.Run("目录为空", func(t *testing.T) {
		dir := t.TempDir()
		if _, err := Load(dir); err == nil || !strings.Contains(err.Error(), "没有 .prompt") {
			t.Fatalf("空目录应报错：%v", err)
		}
	})

	t.Run("目录不存在", func(t *testing.T) {
		if _, err := Load(filepath.Join(t.TempDir(), "nope")); err == nil {
			t.Fatalf("不存在目录应报错")
		}
	})

	t.Run("同 ID 冲突", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, "intent", "route.prompt"), samplePrompt)
		// 换个目录但 ID 相同：模拟复制模板忘了改 ID
		writeFile(t, filepath.Join(dir, "film", "route.prompt"),
			strings.Replace(samplePrompt, "@id intent.route", "@id intent.route", 1))
		_, err := Load(dir)
		if err == nil {
			t.Fatalf("同 ID 应报错")
		}
		var pe *Error
		if !errors.As(err, &pe) || pe.Code != CodeMeta {
			// film/route.prompt 的 ID 与路径不符会先被 Parse 拦下，这也是正确行为
			if !strings.Contains(err.Error(), "不一致") {
				t.Fatalf("应因 ID 与路径不符或重复而失败：%v", err)
			}
		}
	})

	t.Run("锁文件缺失", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, "intent", "route.prompt"), samplePrompt)
		reg, err := Load(dir)
		if err != nil {
			t.Fatal(err)
		}
		lockPath := filepath.Join(dir, "prompt.lock")
		if err := reg.BuildLock().Save(lockPath); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadLock(filepath.Join(dir, "missing.lock")); err == nil {
			t.Fatalf("缺失锁文件应报错")
		}

		// 锁文件损坏
		if err := os.WriteFile(lockPath, []byte("{not json"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadLock(lockPath); err == nil {
			t.Fatalf("损坏锁文件应报错")
		}
	})

	t.Run("锁里多出的条目算删除", func(t *testing.T) {
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, "intent", "route.prompt"), samplePrompt)
		reg, _ := Load(dir)
		lock := reg.BuildLock()
		lock.Prompts["ghost.entry"] = LockEntry{Version: "v1", Fingerprint: "deadbeefdeadbeef"}
		drifts := reg.Check(lock)
		if len(drifts) != 1 || drifts[0].Kind != DriftRemoved {
			t.Fatalf("应识别为已删除：%+v", drifts)
		}
	})
}

// TestNoInlineComment 行尾注释必须明确拒绝，而不是被当成值的一部分。
func TestNoInlineComment(t *testing.T) {
	_, err := Parse("intent/route.prompt", []byte(
		"@id intent.route  # 说明\n@version v1\n====== system\nx\n"))
	if err == nil {
		t.Fatalf("行尾注释应报错")
	}
	if !strings.Contains(err.Error(), "行尾注释") {
		t.Fatalf("错误信息应直接点明行尾注释：%v", err)
	}
}
