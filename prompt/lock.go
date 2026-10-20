package prompt

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// LockSchema 锁文件格式版本。
const LockSchema = 1

// LockEntry 一条提示词的锁定快照。
type LockEntry struct {
	Version     string `json:"version"`
	Fingerprint string `json:"fingerprint"`
}

// Lock 提示词锁文件。提交进仓库，让「提示词改了」变成一次显式 diff，
// 而不是某天发现成本翻倍、效果漂移后回溯不了。
type Lock struct {
	SchemaVersion int                  `json:"schema_version"`
	Prompts       map[string]LockEntry `json:"prompts"`
}

// BuildLock 从注册表生成锁快照。
func (r *Registry) BuildLock() *Lock {
	l := &Lock{SchemaVersion: LockSchema, Prompts: make(map[string]LockEntry, len(r.ids))}
	for _, id := range r.ids {
		s := r.byID[id]
		l.Prompts[id] = LockEntry{Version: s.Version, Fingerprint: s.Fingerprint()}
	}
	return l
}

// Save 写出锁文件（稳定输出：id 排序、两空格缩进、末尾换行）。
func (l *Lock) Save(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return errf(CodeSyntax, path, "创建目录失败：%v", err)
	}
	data, err := json.MarshalIndent(l, "", "  ")
	if err != nil {
		return errf(CodeSyntax, path, "序列化失败：%v", err)
	}
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		return errf(CodeSyntax, path, "写入失败：%v", err)
	}
	return nil
}

// LoadLock 读取锁文件。
func LoadLock(path string) (*Lock, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, errf(CodeDrift, path, "读取失败：%v", err)
	}
	var l Lock
	if err := json.Unmarshal(raw, &l); err != nil {
		return nil, errf(CodeDrift, path, "解析失败：%v", err)
	}
	if l.SchemaVersion != LockSchema {
		return nil, errf(CodeDrift, path, "锁文件版本 %d 与当前 %d 不一致", l.SchemaVersion, LockSchema)
	}
	if l.Prompts == nil {
		l.Prompts = map[string]LockEntry{}
	}
	return &l, nil
}

// 漂移类型。
const (
	DriftAdded   = "added"   // 仓库新增，锁里没有
	DriftRemoved = "removed" // 锁里有，仓库已删
	DriftVersion = "version" // 版本号变了
	DriftContent = "content" // 版本号没变但内容变了（最危险）
)

// Drift 一条漂移。
type Drift struct {
	ID   string
	Kind string
	Want string // 锁文件中的值
	Got  string // 当前值
}

// Check 比对当前注册表与锁文件，返回漂移列表（按 ID 排序）。
func (r *Registry) Check(l *Lock) []Drift {
	var out []Drift
	for _, id := range r.ids {
		s := r.byID[id]
		got := LockEntry{Version: s.Version, Fingerprint: s.Fingerprint()}
		want, ok := l.Prompts[id]
		switch {
		case !ok:
			out = append(out, Drift{ID: id, Kind: DriftAdded, Want: "", Got: got.Version + "/" + got.Fingerprint})
		case want.Version != got.Version:
			out = append(out, Drift{ID: id, Kind: DriftVersion, Want: want.Version, Got: got.Version})
		case want.Fingerprint != got.Fingerprint:
			out = append(out, Drift{ID: id, Kind: DriftContent, Want: want.Fingerprint, Got: got.Fingerprint})
		}
	}
	for id, want := range l.Prompts {
		if _, ok := r.byID[id]; !ok {
			out = append(out, Drift{ID: id, Kind: DriftRemoved, Want: want.Version + "/" + want.Fingerprint, Got: ""})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].ID != out[j].ID {
			return out[i].ID < out[j].ID
		}
		return out[i].Kind < out[j].Kind
	})
	return out
}

// Describe 人类可读描述（CLI 输出用）。
func (d Drift) Describe() string {
	switch d.Kind {
	case DriftAdded:
		return d.ID + "：仓库新增（" + d.Got + "），锁文件未收录"
	case DriftRemoved:
		return d.ID + "：锁文件有（" + d.Want + "），仓库已删除"
	case DriftVersion:
		return d.ID + "：版本变化 " + d.Want + " → " + d.Got
	default:
		return d.ID + "：内容变化但版本未变（" + strings.TrimSpace(d.Want) + " → " + strings.TrimSpace(d.Got) + "）"
	}
}
