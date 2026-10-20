package llmjournal

import (
	"context"

	"github.com/cdisesx/gollm/llm"
)

// Message 日记里记录的输入消息。
//
// ★ 用类型别名直接复用 llm.Message（而不是另造一个同结构的日记专用类型）：
//
//	日记要记的就是"发给模型的那条消息"，两者**必须**是同一个东西。
//	另造一份结构就得写转换，而转换是"哪天 llm 加了字段却忘了同步"的温床
//	—— 日记漏记字段是最糟的：它看起来完整，实际少东西。
type Message = llm.Message

// ============================================================================
// 调用标注（场景 / 会话 / 尝试序号）—— 走 ctx，不进业务契约
// ============================================================================

// 场景标识（写入日记的 scenario 字段）。
//
// ★ 为什么场景是**必填枚举**而不是自由字符串：
//
//	场景是成本看板唯一的「功能维度」——看板要回答"哪个功能最烧钱"，
//	就必须让同一个调用点在所有版本里都写同一个词。自由字符串一旦
//	出现 "timedub-extract" / "timedubExtract" 这类同义变体，聚合结果
//	就会裂成多行，且错误不报、只是数字偏小 —— 这种"静默错账"比崩溃更难发现。
//
// ★ 与 PRD §4.3 的对应关系（表里 7 行 = 下面 7 个常量，一一对应）：
//
//	storyboard_parse  → 分镜文本解析       llm/parse.go（标注打在 projects 调用侧）
//	directing         → 视觉编排（多模态） directing/service.go
//	character_prompt  → 声纹角色提示词优化 voices/character.go
//	timedub_extract   → 时间轴台词提取     timedub/extract.go
//	timedub_prompt    → 提示词生成         timedub/promptgen.go
//	timedub_mix       → AI 混音决策        timedub/mix.go
//	timedub_verify    → 台词完整性校验     timedub/verify.go
const (
	// ScenarioStoryboardParse 分镜文本解析（六模块第一步，产出 characters + segments）。
	ScenarioStoryboardParse = "storyboard_parse"
	// ScenarioDirecting 视觉编排（多模态，prompt_tokens 里含图片，成本结构最贵）。
	ScenarioDirecting = "directing"
	// ScenarioCharacterPrompt 声纹角色提示词优化（人物特征 → TTS 声音描述）。
	ScenarioCharacterPrompt = "character_prompt"
	// ScenarioTimedubExtract 时间轴台词提取（自由格式提示词 → Script）。
	ScenarioTimedubExtract = "timedub_extract"
	// ScenarioTimedubPrompt 按角色批量生成音频提示词。
	ScenarioTimedubPrompt = "timedub_prompt"
	// ScenarioTimedubMix AI 混音决策（声波特征 → 剪辑操作序列）。
	ScenarioTimedubMix = "timedub_mix"
	// ScenarioTimedubVerify 台词完整性校验（漏句检出的 LLM 落位）。
	ScenarioTimedubVerify = "timedub_verify"

	// ScenarioImageGen 文生图（分镜图生成，按张计费）。
	ScenarioImageGen = "image_gen"
	// ScenarioVideoGen 文生/图生视频（分镜组视频，按秒计费）。
	ScenarioVideoGen = "video_gen"
	// ScenarioAssetParse 资产图片识别（视觉模型看图分类，按 token 计费）。
	ScenarioAssetParse = "asset_parse"
	// ScenarioScriptExtract 剧本智能搜：从自然语言需求抽取检索清单（纯文本）。
	//
	// ★ 与 asset_parse 分开的原因：两者都是「素材库」功能，但一个是看图、一个是读字，
	//	单价与耗量量级不同；混在一栏就看不出「搜一次花多少、解析一张花多少」。
	ScenarioScriptExtract = "script_extract"
	// ScenarioScriptRank 剧本智能搜：候选精选排序（可选回环，纯文本）。
	ScenarioScriptRank = "script_rank"
	// ScenarioTTSSynth 语音合成（TTS：声纹生成后的配音合成）。
	//
	// ★ 单独一个场景而不是并进 timedub_*：它按**字符**计费、
	//	单价量级与 token 完全不同，混进同一个功能桶会让"这个功能贵不贵"失去意义。
	ScenarioTTSSynth = "tts_synth"

	// ScenarioUnknown 未标注场景。
	//
	// ★ 出现它 = 有调用点漏打标注（可观测性缺口，PRD EX-3）：
	//	记录照常落盘并聚合到「未标注」，同时告警提醒补标注 —— 不静默吞掉，
	//	否则"成本少了一块"会表现为"某个功能突然变便宜了"这种误导性结论。
	ScenarioUnknown = "unknown"
)

// AllScenarios 全部合法场景（顺序与 PRD §4.3 表格一致，供前端下拉 / 测试遍历）。
//
// ★ unknown 放最后：它是兜底桶，不是可主动选择的业务功能。
func AllScenarios() []string {
	return []string{
		ScenarioStoryboardParse,
		ScenarioDirecting,
		ScenarioCharacterPrompt,
		ScenarioTimedubExtract,
		ScenarioTimedubPrompt,
		ScenarioTimedubMix,
		ScenarioTimedubVerify,
		ScenarioImageGen,
		ScenarioVideoGen,
		ScenarioAssetParse,
		ScenarioScriptExtract,
		ScenarioScriptRank,
		ScenarioTTSSynth,
		ScenarioUnknown,
	}
}

// IsKnownScenario 是否为已登记场景（unknown 也算"已登记"，但它自身是一条告警）。
func IsKnownScenario(s string) bool {
	for _, v := range AllScenarios() {
		if v == s {
			return true
		}
	}
	return false
}

// Meta 一次调用的运维标注。
//
// ★★ 为什么走 ctx 而不是塞进 llm.Request：
//
//	`llm.Request` 是「**给模型发什么**」的**业务契约**，`Scenario` 是
//	「**谁在调**」的**运维信息**。把运维关注点焊进业务契约有两个后果：
//	  ① 所有测试桩、所有调用点都被迫跟着改（为运维需求付业务成本）；
//	  ② `llm` 包开始"知道"业务场景名 —— 而它的职责边界（llm.go 包注释）
//	    是「只发消息、收文本、分类错误」，不该有任何业务语义。
//	⇒ 日记是横切关注点，ctx 携带最贴合；`llm` 包保持零业务场景知识。
type Meta struct {
	// Scenario 见 Scenario* 常量。
	Scenario string
	// SessionID 会话标识（多会话并发时用于把日记按会话归堆）。
	//
	// 用它承载「项目 / 任务 ID」，
	// 便于按一次生成任务把跨多个调用点的成本串起来。
	SessionID string
	// Prompt 提示词版本指纹（prompt.Spec.Fingerprint）。
	//
	// 为什么进账本：同一场景换一版提示词，成本与效果都可能变；
	// 没有指纹，事后只能靠"大概那天改过"来回忆。
	Prompt string
	// Attempt 同一逻辑调用内的第几次尝试（1 起）。契约失败重试时递增。
	Attempt int
}

type metaCtxKey struct{}

// WithMeta 在 ctx 上打调用标注。
//
// ★ 合并语义（不是整体替换）：只覆盖 **m 里非零** 的字段。
//
//	为什么：标注发生在不同层 —— 上层（httpapi）知道项目/任务，
//	下层（timedub.mix）知道场景。若整体替换，下层打标注就会**抹掉**上层的
//	会话信息，于是"谁在调"与"哪次尝试"只能二选一。合并让各层只声明
//	自己知道的那部分。
func WithMeta(ctx context.Context, m Meta) context.Context {
	cur := metaFrom(ctx)
	if m.Scenario != "" {
		cur.Scenario = m.Scenario
	}
	if m.SessionID != "" {
		cur.SessionID = m.SessionID
	}
	if m.Prompt != "" {
		cur.Prompt = m.Prompt
	}
	if m.Attempt > 0 {
		cur.Attempt = m.Attempt
	}
	return context.WithValue(ctx, metaCtxKey{}, cur)
}

// MetaFrom 导出给横切模块（如 audiolog）读取调用标注用。
//
// ★ 只暴露"读"，不暴露"写"：写标注必须走 WithMeta（合并语义），
//
//	直接改结构体副本会让上层标注静默丢失。
func MetaFrom(ctx context.Context) Meta { return metaFrom(ctx) }

// metaFrom 取出调用标注；无标注返回零值（由调用方补默认值）。
func metaFrom(ctx context.Context) Meta {
	if ctx == nil {
		return Meta{}
	}
	m, _ := ctx.Value(metaCtxKey{}).(Meta)
	return m
}
