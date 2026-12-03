package ai

import (
	"context"
	"errors"
	"fmt"
)

// ErrorKind 错误分类。上层据此决定重试/降级，禁止盲目重试。
type ErrorKind string

const (
	KindServiceFault       ErrorKind = "service_fault"       // 网络/5xx/超时，可重试
	KindBadContract        ErrorKind = "bad_contract"        // 输出不合法/参数被拒，重试大概率无效
	KindEmptyOutput        ErrorKind = "empty_output"        // 返回空内容，不重试
	KindRateLimited        ErrorKind = "rate_limited"        // 429，可退避重试
	KindAuth               ErrorKind = "auth"                // 401/403，不可重试
	KindModelNotFound      ErrorKind = "model_not_found"     // 404，模型名/版本不存在，重试无效
	KindUnsupported        ErrorKind = "unsupported"         // 该模型不支持此能力/参数
	KindCapabilityMismatch ErrorKind = "capability_mismatch" // 注册表声明不支持，未发请求
)

// Error 带分类的调用错误。Detail 必须已脱敏、已截断。
type Error struct {
	Kind       ErrorKind
	Provider   string
	Model      string
	HTTPStatus int
	Code       string
	Detail     string
}

func (e *Error) Error() string {
	s := fmt.Sprintf("ai: %s", e.Kind)
	if e.Provider != "" || e.Model != "" {
		s += fmt.Sprintf(" [%s/%s]", e.Provider, e.Model)
	}
	if e.HTTPStatus > 0 {
		s += fmt.Sprintf(" http=%d", e.HTTPStatus)
	}
	if e.Code != "" {
		s += " code=" + e.Code
	}
	if e.Detail != "" {
		s += ": " + e.Detail
	}
	return s
}

// As 取出 *Error。
func As(err error) (*Error, bool) {
	var e *Error
	if errors.As(err, &e) {
		return e, true
	}
	return nil, false
}

// KindOf 返回错误类别（非本包错误 → service_fault，宁可按可重试处理）。
func KindOf(err error) ErrorKind {
	if e, ok := As(err); ok {
		return e.Kind
	}
	return KindServiceFault
}

// Retryable 该错误是否建议重试。
func Retryable(err error) bool {
	switch KindOf(err) {
	case KindServiceFault, KindRateLimited:
		return true
	}
	return false
}

// Unsupported 构造「该模型不支持此能力」错误（选型阶段就拦，不发请求）。
func Unsupported(provider, model, detail string) *Error {
	return &Error{Kind: KindUnsupported, Provider: provider, Model: model, Detail: detail}
}

// CallMeta 一次业务调用的运维标注（与 llmjournal.Meta 对齐，但不互相依赖）。
type CallMeta struct {
	Scenario string // 业务场景（成本看板的唯一功能维度）
	Session  string // 项目/任务标识，用于把跨多次调用归堆
	BizID    string // 业务对象 ID（镜头/候选），对账锚点
	Prompt   string // 提示词版本指纹（未用受管提示词时留空）
}

type metaKey struct{}

// WithCallMeta 在 ctx 上打标注（合并语义：只覆盖非空字段）。
func WithCallMeta(ctx context.Context, m CallMeta) context.Context {
	cur := CallMetaFrom(ctx)
	if m.Scenario != "" {
		cur.Scenario = m.Scenario
	}
	if m.Session != "" {
		cur.Session = m.Session
	}
	if m.BizID != "" {
		cur.BizID = m.BizID
	}
	if m.Prompt != "" {
		cur.Prompt = m.Prompt
	}
	return context.WithValue(ctx, metaKey{}, cur)
}

// CallMetaFrom 读取标注（无则零值）。
func CallMetaFrom(ctx context.Context) CallMeta {
	if ctx == nil {
		return CallMeta{}
	}
	m, _ := ctx.Value(metaKey{}).(CallMeta)
	return m
}
