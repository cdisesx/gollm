package llmjournal

import "strings"

// ============================================================================
// 开关解析（LLM_LOG）
// ============================================================================

// ParseSwitch 解析 LLM_LOG 的取值。
//
// 返回 (是否落盘, 告警文案)。告警文案为空 = 取值合法。
//
// 语义：**只控制"写不写文件"，不控制"算不算 token"**。
//
//	空 / on / true / yes / y / 1  → 落盘开启（**空值取开启**）
//	off / false / no / n / 0      → 停落盘（token 计数照常）
//	其它                           → 按开启处理，并给出明确告警（不静默兜底）
//
// ★ 为什么 LLM_LOG=false 必须算"关"而不是"非法"：false 是最自然会写出来的
// 关闭写法。把它判成非法再回落到默认（开启），等于给用户埋陷阱 —— 他以为关了，
// 日志其实还在写。陷阱比噪声危险得多。所以合法集要把常见写法都收进来。
//
// ★ 为什么带"空值取开启"：默认有留痕，才谈得上"出问题时能回看"。关闭必须显式。
func ParseSwitch(v string) (bool, string) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "on", "true", "yes", "y", "1":
		return true, ""
	case "off", "false", "no", "n", "0":
		return false, ""
	default:
		return true, "LLM_LOG=" + v + " 无法识别（按默认开启处理）；" +
			"合法取值：on/off（也接受 true/false、1/0、yes/no）"
	}
}
