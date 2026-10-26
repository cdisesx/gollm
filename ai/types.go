// Package ai 是 gollm 的能力门面：把「文本 / 图像 / 视频 / 语音 / 向量」抽象成
// 互相独立的能力接口，并用注册表把「模型别名 → 供应商 → 协议适配器」串起来。
//
// ★ 为什么不是一个 Model 大接口（2.0 方案 §4.2）：
//
//	供应商能力并不整齐（DeepSeek 只有文本，阿里四类都有，字节原生协议又不同）。
//	定义包含全部方法的 Model 接口，会让每个适配器写一堆 ErrUnsupported，
//	把「能力差异」变成运行时错误；多接口 + 注册表声明，能在选型时就拒绝。
//
// ★ 边界：本包只负责「怎么和模型说话、说一次多少钱」，不知道「为什么说」。
// 业务场景、提示词内容、工作流编排都在宿主。
package ai

import (
	"context"
	"time"
)

// Capability 能力标识。注册表用它声明模型能做什么，路由用它选定实现。
type Capability string

const (
	CapText   Capability = "text"
	CapImage  Capability = "image"
	CapVideo  Capability = "video"
	CapSpeech Capability = "speech"
	CapEmbed  Capability = "embed"
)

// ValidCapability 判断能力名是否合法（注册表加载时校验）。
func ValidCapability(c Capability) bool {
	switch c {
	case CapText, CapImage, CapVideo, CapSpeech, CapEmbed:
		return true
	}
	return false
}

// Usage 一次调用的用量。计量单位按能力不同：文本/向量=token，图像=张，视频=秒，语音=字符。
type Usage struct {
	Unit             string
	PromptTokens     int
	CompletionTokens int
	CacheHitTokens   int
	Chars            int
	Images           int
	Seconds          float64
}

// ImageRef 一张参考图。三者择一：URL / Data（原始字节）/ Path（本地路径，由宿主导入）。
// ★ 协议适配器只消费 URL 或 Data；Path 的存在是为了让宿主不必自己读文件。
type ImageRef struct {
	URL  string
	Path string
	Data []byte
	MIME string
	// Label 人类可读来源（本地路径 / 文件名），**仅供记账**，不参与协议序列化。
	//
	// ★ 为什么需要它：宿主常把本地图读成 Data 直接发（省一次上传），
	//	这时 URL/Path 都是空的，账本只能记成"inline:image/png 32KB"——
	//	观测页便答不出"到底喂了哪几张图"，而这正是排查"生成得不像"的第一问。
	Label string
}

// AudioRef 一段参考音频（音色复刻用）。语义同 ImageRef。
type AudioRef struct {
	URL  string
	Path string
	Data []byte
	MIME string
}

// Message 一条对话消息。Images 非空时按多模态块发送。
type Message struct {
	Role   string // system | user | assistant | tool
	Text   string
	Images []ImageRef

	// ToolCalls assistant 请求调用的工具。非空时 Text 通常为空。
	//
	// ★ 为什么要显式带上它而不是"把调用塞进 Text"：多轮工具循环里，
	//   历史必须原样回喂（assistant 说"我要调 X" + tool 回"结果是 Y"），
	//   把调用压成文本会让模型下一轮认不出自己已经调过。
	ToolCalls []ToolCall
	// ToolCallID 仅 Role="tool"：本次结果回答的是哪个调用。
	ToolCallID string
}

// ToolSpec 工具声明（协议无关）。
type ToolSpec struct {
	Name        string
	Description string
	// Parameters JSON Schema（type=object + properties + required）；nil = 无参数。
	Parameters any
}

// ToolCall 模型请求的一次工具调用。
type ToolCall struct {
	ID   string
	Name string
	// Arguments JSON 字符串，**未校验**（模型可能产出不合法 JSON）。
	Arguments string
}

// TextRequest 文本生成请求。
type TextRequest struct {
	Model           string    // 别名或注册表 key；空 = 用 aliases.text
	System          []string  // 系统提示（可多条，按顺序拼）
	Messages        []Message // 对话消息
	JSONMode        bool      // 要求 JSON 输出
	MaxTokens       int
	Temperature     *float64
	DisableThinking bool       // 结构化抽取等场景关闭推理，避免思考吃掉预算
	Tools           []ToolSpec // 工具声明（function calling）
	ToolChoice      string     // auto | none | required；空 = 不传
}

// TextResponse 文本生成结果。
type TextResponse struct {
	Content string
	Model   string // 供应商实际返回的模型名（可能带版本后缀）
	Usage   Usage
	Elapsed time.Duration
	// ToolCalls 模型请求执行的工具；非空时 Content 通常为空。
	ToolCalls []ToolCall
	// StopReason stop / tool_calls / length / content_filter。
	StopReason string
}

// ImageRequest 图像生成请求。
type ImageRequest struct {
	Model  string
	Prompt string
	Refs   []ImageRef // 参考图（支持多图参考的模型才用得上）
	Size   string     // 如 "1024*1024"；空 = 供应商默认
	N      int        // 生成张数；0 = 1
	// Options 供应商 parameters 下的附加键（seed / thinking_mode / watermark /
	// enable_sequential / color_palette…），原样合并进请求体。
	//
	// ★ 为什么要这个口子：各图像模型的参数集差异很大（万相有 thinking_mode/seed，
	//   千问没有；组图模式只有万相有）。每加一个参数就改一次 ImageRequest 字段，
	//   会让这个结构变成「所有厂商参数的并集」——谁都不敢删，谁也不敢改名。
	//   这里只保留跨厂商真正通用的四个（size/n/refs/prompt），其余走 Options。
	// ★ 合并优先级：模型注册表 params < Size/N 字段 < Options，后者覆盖前者。
	Options map[string]any
}

// ImageItem 一张生成结果。URL 与 Data 二选一（多数供应商返回 URL）。
type ImageItem struct {
	URL    string
	Data   []byte
	MIME   string
	Width  int
	Height int
}

// ImageResponse 图像生成结果。
type ImageResponse struct {
	Items []ImageItem
	Model string
	Usage Usage
}

// SpeechRequest 语音合成请求。
type SpeechRequest struct {
	Model       string
	Voice       string // 供应商音色 ID（来自 Design/Clone 或系统预置）
	Text        string
	Format      string  // mp3 | wav | pcm | opus；空 = mp3
	Rate        float64 // 语速 [0.5, 2.0]；0 = 不传
	// Pitch 音高倍率（1 = 原声，>1 更尖，<1 更低）；0 = 不传。
	//
	// ★ 与 Rate 是两件事：Rate 改「念得多快」，Pitch 改「声音多高」。
	//   真机验证（cosyvoice-v3.5-plus）：pitch 只移基频、共振峰基本不动，
	//   所以是「同一个人换调门」，不是变声器；但它会连带改变音素时长，
	//   调用方若依赖音频时长（如时间轴对齐）必须重新测量。
	//
	// ★ 实测对「单字语气词」并不友好：少女声纹的「哼！」默认 pitch 情绪是
	//   angry，压到 0.85 变 surprised、抬到 1.05 变 happy。别指望它修正
	//   语气词的情绪，只用于角色基调与长句色彩。
	Pitch       float64
	Instruction string // 自由指令（自然语言描述语气），优先于固定情绪枚举
}

// SpeechResponse 语音合成结果。多数供应商返回 24h 有效的下载 URL。
type SpeechResponse struct {
	AudioURL string
	Data     []byte
	MIME     string
	Model    string
	Usage    Usage
}

// VoiceDesignRequest 文字描述造音色。
type VoiceDesignRequest struct {
	Model       string
	Prompt      string   // 声音描述（供应商有长度限制，适配器校验）
	PreviewText string   // 预览文本；供应商通常要求 15~200 字
	Lang        []string // 语种提示，如 ["zh"]
}

// VoiceCloneRequest 参考音频复刻音色。
type VoiceCloneRequest struct {
	Model string
	Audio AudioRef
	Lang  []string
}

// FileUploader 把字节上传到供应商的临时存储，得到一个供应商自己可读的 URL。
//
// ★ 收字节而不是路径：协议层不碰文件系统（同 ImageRef 的约定）。
// 宿主负责读盘、判大小与 MIME；协议层只负责搬运与签名。
//
// ★ 为什么要它：音色复刻只收公网可访问的 URL（DashScope 的 create_voice
// 直接拒收本地路径），中间必须有这一步。临时存储通常 24~48h 有效，
// 所以只适合作「一次性换取」的桥梁，不能当产物的存储。
type FileUploader interface {
	// Upload 上传一份字节，model 表示「这份文件将用于哪个模型」
	// （供应商据此决定存储位置与配额）。
	Upload(ctx context.Context, model, name string, data []byte) (string, error)
}

// VoiceRef 生成出的音色引用。
type VoiceRef struct {
	Provider string
	VoiceID  string
	Model    string // 驱动音色的 TTS 模型（须与后续合成一致）
}

// ============================================================================
// 能力接口（多接口，不造上帝对象）
// ============================================================================

// Text 文本生成能力。
type Text interface {
	Generate(ctx context.Context, req TextRequest) (TextResponse, error)
}

// Image 图像生成能力。
type Image interface {
	Generate(ctx context.Context, req ImageRequest) (ImageResponse, error)
}

// Speech 语音能力（合成 + 造音色 + 复刻）。
type Speech interface {
	Synth(ctx context.Context, req SpeechRequest) (SpeechResponse, error)
	Design(ctx context.Context, req VoiceDesignRequest) (VoiceRef, error)
	Clone(ctx context.Context, req VoiceCloneRequest) (VoiceRef, error)
}
