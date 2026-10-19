package llmjournal

import (
	"context"

	"github.com/cdisesx/gollm/llm"
)

// Message 日记里记录的输入消息。
//
// ★ 用类型别名直接复用 llm.Message：日记要记的就是"发给模型的那条消息"，
// 两者必须同一个东西。另造一份结构就得写转换，而转换是"哪天 llm 加了字段
// 却忘了同步"的温床 —— 日记漏记字段是最糟的（看起来完整，实际少东西）。
type Message = llm.Message

// ScenarioUnknown 未标注场景。
//
// ★ 出现它 = 有调用点漏打标注：记录照常落盘并聚合到「未标注」，
// 同时可在指标里观察到 —— 不静默吞掉，否则"成本少了一块"会表现为
// "某个功能突然变便宜了"这种误导性结论。
//
// 场景本身是**调用方自定义**的（每个项目的功能维度不同），建议用常量管理，
// 避免同一调用点在不同版本写出不同词导致聚合结果裂成多行。
const ScenarioUnknown = "unknown"

// Meta 一次调用的运维标注。
//
// ★★ 为什么走 ctx 而不是塞进 llm.Request：Request 是「给模型发什么」的业务契约，
// Scenario 是「谁在调」的运维信息。把运维关注点焊进业务契约会让所有测试桩、
// 所有调用点被迫跟着改，还让 llm 包开始"知道"业务场景名。
type Meta struct {
	// Scenario 业务场景（见包注释，建议调用方用常量管理）。
	Scenario string
	// SessionID 会话/任务标识（多会话并发时用于把日记按会话归堆）。
	SessionID string
	// Attempt 同一逻辑调用内的第几次尝试（1 起）。契约失败重试时递增。
	Attempt int
}

type metaCtxKey struct{}

// WithMeta 在 ctx 上打调用标注。
//
// ★ 合并语义（不是整体替换）：只覆盖 m 里非零的字段。标注发生在不同层 ——
// 上层知道会话，下层知道场景；若整体替换，下层打标注就会抹掉上层的会话信息。
func WithMeta(ctx context.Context, m Meta) context.Context {
	cur := metaFrom(ctx)
	if m.Scenario != "" {
		cur.Scenario = m.Scenario
	}
	if m.SessionID != "" {
		cur.SessionID = m.SessionID
	}
	if m.Attempt > 0 {
		cur.Attempt = m.Attempt
	}
	return context.WithValue(ctx, metaCtxKey{}, cur)
}

// MetaFrom 导出给横切模块读取调用标注用。只暴露"读"，不暴露"写"。
func MetaFrom(ctx context.Context) Meta { return metaFrom(ctx) }

func metaFrom(ctx context.Context) Meta {
	if ctx == nil {
		return Meta{}
	}
	m, _ := ctx.Value(metaCtxKey{}).(Meta)
	return m
}
