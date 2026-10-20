package prompt

import (
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Registry 提示词注册表。加载后只读，可并发读。
type Registry struct {
	root string
	byID map[string]*Spec
	ids  []string
}

// Load 扫描目录下所有 *.prompt 并建立注册表。
//
// 约定：
//   - 文件路径决定 ID：intent/route.prompt → intent.route；
//   - 同一 ID 只能出现一份（多版本并存会让「跑的是哪版」变成玄学；
//     要换版本就改内容与 @version，靠锁文件显式确认漂移）；
//   - 任一文件解析失败即整体失败——提示词是启动期资产，不带病上线。
func Load(root string) (*Registry, error) {
	info, err := os.Stat(root)
	if err != nil {
		return nil, errf(CodeSyntax, root, "提示词目录不可读：%v", err)
	}
	if !info.IsDir() {
		return nil, errf(CodeSyntax, root, "提示词路径不是目录")
	}

	r := &Registry{root: root, byID: map[string]*Spec{}}
	var firstErr error

	walkErr := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			// 评测集目录只放 .jsonl，不参与注册；显式跳过可让错误信息更干净。
			if d.Name() == "eval" && path != root {
				return fs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".prompt") {
			return nil
		}
		rel, relErr := filepath.Rel(root, path)
		if relErr != nil {
			rel = path
		}
		rel = filepath.ToSlash(rel)
		// 读取用真实路径，File 用相对路径：报错信息不暴露本机绝对路径，
		// 指纹也不受 checkout 位置影响。
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			if firstErr == nil {
				firstErr = errf(CodeSyntax, rel, "读取失败：%v", readErr)
			}
			return nil
		}
		spec, parseErr := Parse(rel, raw)
		if parseErr != nil {
			if firstErr == nil {
				firstErr = parseErr
			}
			return nil
		}
		if prev, dup := r.byID[spec.ID]; dup {
			if firstErr == nil {
				firstErr = errf(CodeDup, rel, "提示词 ID %q 与 %s 重复", spec.ID, prev.File)
			}
			return nil
		}
		r.byID[spec.ID] = spec
		return nil
	})
	if walkErr != nil {
		return nil, errf(CodeSyntax, root, "遍历失败：%v", walkErr)
	}
	if firstErr != nil {
		return nil, firstErr
	}
	if len(r.byID) == 0 {
		return nil, errf(CodeSyntax, root, "目录下没有 .prompt 文件")
	}

	r.ids = make([]string, 0, len(r.byID))
	for id := range r.byID {
		r.ids = append(r.ids, id)
	}
	sort.Strings(r.ids)
	return r, nil
}

// Root 注册表根目录。
func (r *Registry) Root() string { return r.root }

// Count 提示词数量。
func (r *Registry) Count() int { return len(r.ids) }

// IDs 已注册 ID（字典序）。
func (r *Registry) IDs() []string { return append([]string{}, r.ids...) }

// Get 按 ID 取定义。
func (r *Registry) Get(id string) (*Spec, bool) {
	s, ok := r.byID[id]
	return s, ok
}

// List 全部定义（按 ID 字典序）。
func (r *Registry) List() []*Spec {
	out := make([]*Spec, 0, len(r.ids))
	for _, id := range r.ids {
		out = append(out, r.byID[id])
	}
	return out
}

// Render 按 ID 渲染。
func (r *Registry) Render(id string, vars map[string]string) (*Rendered, error) {
	s, ok := r.byID[id]
	if !ok {
		return nil, errf(CodeNotFound, r.root, "未注册的提示词 %q（已有：%s）", id, strings.Join(r.ids, ", "))
	}
	return s.Render(vars)
}
