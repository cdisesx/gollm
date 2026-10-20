package prompt

import "fmt"

// 错误码。与 gollm/ai 的 Kind 分离：提示词错误发生在「调模型之前」，
// 属于内容/契约缺陷，不是供应商错误，排障路径完全不同。
const (
	// CodeSyntax 文件语法错误（头部混入正文、段名未知、指令缺参数）。
	CodeSyntax = "E_PROMPT_SYNTAX"
	// CodeMeta 元信息缺失或非法（id / version / 变量名格式）。
	CodeMeta = "E_PROMPT_META"
	// CodeVars 变量契约不闭合（用了没声明、声明了没用、必填冲突）。
	CodeVars = "E_PROMPT_VARS"
	// CodeRender 渲染期错误（必填变量缺失、传了未声明变量）。
	CodeRender = "E_PROMPT_RENDER"
	// CodeDup 同一 id 重复注册（多文件冲突，或版本并存）。
	CodeDup = "E_PROMPT_DUP"
	// CodeNotFound 渲染了不存在的提示词。
	CodeNotFound = "E_PROMPT_NOT_FOUND"
	// CodeDrift 内容与锁文件不一致。
	CodeDrift = "E_PROMPT_DRIFT"
)

// Error 提示词错误。带文件与行号——提示词是给人改的，没有定位等于没报错。
type Error struct {
	Code   string
	File   string
	Line   int
	Detail string
}

func (e *Error) Error() string {
	var pos string
	switch {
	case e.File != "" && e.Line > 0:
		pos = fmt.Sprintf("%s:%d: ", e.File, e.Line)
	case e.File != "":
		pos = e.File + ": "
	}
	return pos + e.Code + ": " + e.Detail
}

func errAt(code, file string, line int, format string, args ...any) *Error {
	return &Error{Code: code, File: file, Line: line, Detail: fmt.Sprintf(format, args...)}
}

func errf(code, file, format string, args ...any) *Error {
	return &Error{Code: code, File: file, Detail: fmt.Sprintf(format, args...)}
}
