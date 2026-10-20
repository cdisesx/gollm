package llmjournal

// ============================================================================
// 本地 token 估算（服务端没给 usage 时的兜底）
// ============================================================================

// asciiCharsPerToken 启发式口径：ASCII 平均 4 字符 ≈ 1 token。
//
// ★ 为什么敢用这么粗的口径：估算值的用途是**看趋势**（今日 vs 昨日、
// 解析 vs 菜单匹配谁更贵），不是计费对账。粗口径只要**单调**（内容变多
// 估算必不减少）就够用了；追求精确就得引入 tokenizer 依赖与模型词表，
// 而词表会随模型换代失效 —— 那是"看起来精确、其实更容易过期"的假精确。
const asciiCharsPerToken = 4

// EstimateTokens 估算一段文本的 token 数。
//
// 口径（与开发方案 §9.4 一致）：
//   - 宽字符（CJK / 全角 / 假名 / 谚文 / emoji 等）1 字符 ≈ 1 token；
//   - 其余（ASCII 及拉丁扩展）累计后 4 字符 ≈ 1 token（向上取整）。
//
// 已知偏差（刻意接受）：带重音的拉丁字母（如 é）、西里尔字母按 ASCII 桶
// 计算会**低估**；但它们在食谱语料里占比极低，且低估方向一致
// ⇒ 不影响"看趋势"的用途。
func EstimateTokens(s string) int {
	wide, narrow := 0, 0
	for _, r := range s {
		if isWideRune(r) {
			wide++
			continue
		}
		narrow++
	}
	tok := wide
	if narrow > 0 {
		tok += (narrow + asciiCharsPerToken - 1) / asciiCharsPerToken
	}
	return tok
}

// estimatePromptTokens 估算整段输入（各条消息之和）。
func estimatePromptTokens(msgs []Message) int {
	total := 0
	for _, m := range msgs {
		total += EstimateTokens(m.Content)
	}
	return total
}

// isWideRune 是否为"按 1 字符 1 token 计"的宽字符。
//
// 区间取自东亚文字与全角/emoji 的码位范围，不引第三方依赖。
func isWideRune(r rune) bool {
	switch {
	case r >= 0x1100 && r <= 0x115F, // 谚文字母（Hangul Jamo）
		r >= 0x2E80 && r <= 0x303E,   // CJK 部首扩展 / 康熙部首 / CJK 符号
		r >= 0x3041 && r <= 0x33FF,   // 平假名 / 片假名 / CJK 兼容
		r >= 0x3400 && r <= 0x4DBF,   // CJK 扩展 A
		r >= 0x4E00 && r <= 0x9FFF,   // CJK 基本区
		r >= 0xA000 && r <= 0xA4CF,   // 彝文
		r >= 0xAC00 && r <= 0xD7A3,   // 谚文音节
		r >= 0xF900 && r <= 0xFAFF,   // CJK 兼容表意文字
		r >= 0xFE30 && r <= 0xFE6F,   // CJK 兼容形式
		r >= 0xFF00 && r <= 0xFF60,   // 全角形式
		r >= 0xFFE0 && r <= 0xFFE6,   // 全角符号（￥￦ 等）
		r >= 0x1F300 && r <= 0x1FAFF, // emoji
		r >= 0x20000 && r <= 0x3FFFD: // CJK 扩展 B 及以后
		return true
	}
	return false
}
