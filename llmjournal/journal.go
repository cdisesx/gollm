// Package llmjournal 是「LLM 调用日记 + 成本账」的实现。
//
// 需求（PRD「LLM 成本日志与看板」v1.0 + 原开发方案 §九）：
//
//	每次调用大模型都留一条本地记录：完整输入 + 模型原始输出 + token 计数 +
//	耗时 + 结果状态 + **本次花掉多少钱**；`LLM_LOG=off` 可停落盘，
//	**但 token / 成本计数必须继续**。
//
// 设计要点（照着读代码时对照这几条）：
//
//	① **装饰器落点**：本包包装 `llm.Completer`（全项目对模型补全的唯一依赖点），
//	   插在客户端与调用方之间。业务代码除了打场景标注（ctx）之外零改动，
//	   测试桩照旧不用实现日记。
//	② **一个进程一个 Recorder，多个模型客户端共用**：常见有文本
//	   （qwen3.8-flash）与视觉（qwen3.8-omni-flash）两个客户端，单价不同。
//	   Recorder 持有唯一的落盘队列与累计计数，`Wrap(model, client)` 各自
//	   产出带模型名的 Journal —— **写者必须唯一**（多个 sink 写同一文件会
//	   交错写坏 JSONL 行，见 sink.go）。
//	③ **计数与落盘解耦**：计数路径**恒执行、无分支**；落盘只由 `sink != nil`
//	   控制 ⇒ 「关了日志仍能看成本」不是特例代码，而是结构使然。
//	④ **旁路绝不阻塞**：落盘走单写协程 + 有界队列，**队列满即丢弃并计数**
//	   —— 日记的价值远低于"用户及时收到回复"，宁可日志有缺口（并告警），
//	   不可拖慢体验。
//	⑤ **成本在记录时算死**：金额 + 当时的单价一起落盘，改价不影响历史
//	   （PRD FR-3 / §七 数据）。
//	⑥ **不碰 llm 包契约**：场景/会话标注走 ctx（见 meta.go），
//	   `llm.Request` / `llm.Response` 保持原样。
//
// 零第三方依赖：encoding/json + os + sync + time 足够。
package llmjournal

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cdisesx/gollm/llm"
)

// ============================================================================
// 常量
// ============================================================================

// 记录状态（写入日记的 status 字段）。
//
// ★ 取值与 `llm.ErrorKind` 一一对应，不另造词汇 —— 排查时要能在
// 「解析失败日志」与「日记记录」之间直接对上，多一套同义词就多一次翻译。
const (
	StatusOK           = "ok"
	StatusBadContract  = "bad_contract"
	StatusEmptyOutput  = "empty_output"
	StatusServiceFault = "service_fault"
)

// usage_source 取值（token 数的来源，决定它能不能当账用）。
const (
	// UsageServer 服务端返回的权威 usage。
	UsageServer = "server"
	// UsageEstimated 本地估算（**只用于看趋势，不用于计费对账**）。
	UsageEstimated = "estimated"
	// UsageNone 无可计内容（值与 0 都无意义）。
	UsageNone = "none"
)

// cost_source 取值（成本可信度，决定它能不能拿去对账）。
const (
	// CostSourceBilled 实付口径：token 来自服务端 usage，成本可直接与账单核对。
	CostSourceBilled = "billed"
	// CostSourceEstimated 估算口径：token 是本地估算，成本**只用于看趋势**，不可对账。
	CostSourceEstimated = "estimated"
	// CostSourceUnpriced 无单价配置：成本记 0（PRD EX-2），需要补单价表。
	CostSourceUnpriced = "unpriced"
	// CostSourceNone 无 token 可计（空调用），成本 0，不构成"缺配置"。
	CostSourceNone = "none"
	// CostSourceRecomputed 补算口径：记录落盘时**没有**算出成本（当时缺单价，
	// 或是本功能上线前的旧日志），看板读取时用当前单价表按记录自身的
	// tokens / 字符 / 时刻临时补算出来的金额。
	//
	// ★ 与「改价不改历史」不冲突：补算只作用于**从未算出过金额**的记录，
	//	billed / estimated / counted 一律原样保留。它补的是"当时没记的账"，
	//	而不是"重算已经记过的账"。
	CostSourceRecomputed = "recomputed"
	// CostSourceCounted 精确计数口径：TTS 按输入字符数计费，字符是我们自己数的，
	// 不依赖服务端回 usage，也不涉及估算 —— 可直接用于对账。
	CostSourceCounted = "counted"
)

// DefaultQueueSize 落盘缓冲默认条数。
const DefaultQueueSize = 1024

// ============================================================================
// 配置
// ============================================================================

// Config 记账器配置（由调用方从环境变量/配置文件组装）。
type Config struct {
	// Enabled 落盘开关（对应 LLM_LOG）。false = 只计数不落盘。
	Enabled bool

	// Dir 日记目录（对应 LLM_LOG_DIR，自动创建）。Enabled 且为空 → 降级。
	Dir string

	// QueueSize 落盘缓冲条数（对应 LLM_LOG_QUEUE）；≤0 → DefaultQueueSize。
	QueueSize int

	// KeepDays 日记保留天数（对应 LLM_LOG_KEEP_DAYS）。0 = **不清理**（默认）。
	KeepDays int

	// Prices 单价表（进程内注入，优先于 PriceFile；测试与探针用）。
	Prices *PriceTable

	// PriceFile 单价表文件（对应 LLM_PRICES_FILE）。空 = 不读文件，用内置示例表。
	PriceFile string

	// OmitDetails 不落「观测详情」：消息正文 / 输出 / 图视频提示词与参数。
	//
	// ★ 只影响"看得见的内容"，不影响计量与成本：tokens / 字符 / 张数 / 秒数 /
	// 金额照常记账。适合"要账不要内容"的场景（隐私、体积）。
	// 记录里会留 details_omitted=true，观测页据此提示"详情未记录"。
	OmitDetails bool
}

// ============================================================================
// 记录契约（JSONL，一行 = 一次调用）
// ============================================================================

// Record 一次 LLM 调用的完整留痕（含成本）。
//
// ★ 一"条"= 一次 **Complete 调用**，不是一次业务逻辑调用：
// 契约失败重试会真的二次计费，所以重试必须各记一条（用 Attempt 区分）。
type Record struct {
	// --- 调用身份 ---
	TS      string `json:"ts"`      // 调用开始时刻（RFC3339 带毫秒）
	CallID  uint64 `json:"call_id"` // 进程内单调自增（对账 / 去重锚点）
	Attempt int    `json:"attempt"` // 同一逻辑调用的第几次尝试（重试递增）

	// --- 记录类型 ---
	//
	// ★ 空串 = LLM（历史数据兼容：老日志没有这个字段，语义正是 LLM）。
	//	"tts" = 语音合成，此时 token 字段全为 0，看字符数（Chars）。
	//	两类记录同文件同账本：看板要回答"这个月 AI 一共花了多少"，
	//	拆成两个账本就得在两处加总，漏一处就永远对不上。
	Kind string `json:"kind,omitempty"`
	// Chars 语音合成的输入字符数（仅 Kind=tts 有意义；按字符计费，输出不计费）。
	Chars int `json:"chars,omitempty"`

	// --- 媒体生成（图/视频）的计量 ---
	//
	// ★ 为什么复用同一本账而不是另开一个账本：看板要回答"这个月 AI 一共花了
	// 多少"，图/视频恰恰是漫剧的大头；拆账本就得在两处加总，漏一处永远对不上。
	// Units 图=张数、视频=秒数；Unit 是给人看的单位。
	Units int    `json:"units,omitempty"`
	Unit  string `json:"unit,omitempty"`
	// TaskType 视频任务类型：text2video / image2video / reference（由 input.media 决定）。
	TaskType string `json:"task_type,omitempty"`
	// ProviderTaskID 供应商任务 ID（排查/对账直接拿它去查）。
	ProviderTaskID string `json:"provider_task_id,omitempty"`
	// Voice 合成使用的音色（排查"是不是某个复刻音色特别贵"时要用）。
	Voice string `json:"voice,omitempty"`

	// --- 调用来源（运维标注，见 meta.go）---
	Scenario string `json:"scenario"`
	Session  string `json:"session,omitempty"`
	// Prompt 提示词版本指纹（空 = 未使用受管提示词，例如自由拼接的临时调用）。
	Prompt string `json:"prompt,omitempty"`

	// --- 模型 ---
	ModelReq  string `json:"model_req"`            // 请求的模型名
	ModelResp string `json:"model_resp,omitempty"` // 服务端回包里的模型名（核对实际档位）

	// --- 输入输出全文 ---
	// DetailsOmitted 本条记录刻意未落详情（Config.OmitDetails）。
	DetailsOmitted bool `json:"details_omitted,omitempty"`

	// RequestPrompt 图/视频生成时提交的最终提示词（LLM 调用为空，正文在 Messages）。
	RequestPrompt string `json:"request_prompt,omitempty"`
	// RequestText 语音合成（Kind=tts）提交的**待合成全文**。
	//
	// ★ 与 RequestPrompt 分开而不是复用：提示词回答「要模型做什么」，
	// 待合成文本回答「要念的到底是什么」。混用一个字段，观测页就会把台词
	// 标成"提示词"，排查"这句为什么念错/这么久"时先被自己的标签误导一次。
	// 早期 TTS 记录只有 Chars（按字符计费不需要正文），该字段为空即"未记录"。
	RequestText string `json:"request_text,omitempty"`
	// RequestRefs 图/视频生成时附带的参考图路径（本地相对路径，不存 base64）。
	RequestRefs []string `json:"request_refs,omitempty"`
	// RequestParams 图/视频/语音生成时的参数快照（尺寸/分辨率/时长/audio/format/rate…）。
	RequestParams map[string]any `json:"request_params,omitempty"`

	Messages []Message `json:"messages"`         // 完整输入（含系统提示词 / Few-Shot / 上下文）
	Output   string    `json:"output,omitempty"` // 模型原始输出（逐字，不裁剪）

	// --- 结果 ---
	Status string `json:"status"`          // 见 Status* 常量
	Error  string `json:"error,omitempty"` // 失败摘要（已截断，**不含凭证**）

	// --- token / 规模 ---
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	// PromptCacheHitTokens 输入中命中上下文缓存的 token 数（厂商不返回则为 0）。
	//
	// ★ 单独落这一列，是因为它的单价可能只有标准价的 1/50：
	//	不记下来，事后就无法解释"为什么这条 8 万 token 只花了 3 块钱"。
	PromptCacheHitTokens int    `json:"prompt_cache_hit_tokens,omitempty"`
	UsageSource          string `json:"usage_source"` // 见 Usage* 常量
	ElapsedMs            int64  `json:"elapsed_ms"`
	PromptBytes          int    `json:"prompt_bytes"`
	OutputBytes          int    `json:"output_bytes"`

	// --- 成本（PRD FR-3：记录时算死，历史不随单价变动）---
	//
	// ★ 金额与单价一起存：只存金额，事后答不出"这条 3.2 元怎么算的"；
	// 只存单价，历史金额会随改价漂移。两者都存才既可复算、又不可篡改。
	CostYuan          float64 `json:"cost_yuan"`                      // 本次成本（元）
	CostSource        string  `json:"cost_source"`                    // billed / estimated / unpriced / none
	PriceInPerKTok    float64 `json:"price_in_per_ktok,omitempty"`    // 输入（未命中）单价快照（元/千 token）
	PriceOutPerKTok   float64 `json:"price_out_per_ktok,omitempty"`   // 输出单价快照（元/千 token）
	PriceCachePerKTok float64 `json:"price_cache_per_ktok,omitempty"` // 输入（缓存命中）单价快照（元/千 token）
	PriceTier         string  `json:"price_tier,omitempty"`           // standard / offpeak（分时计价的档位）
	PriceCharPerK     float64 `json:"price_char_per_k,omitempty"`     // TTS 输入单价快照（元/千字符）
	PricePerUnit      float64 `json:"price_per_unit,omitempty"`       // 图/视频单价快照（元/张 或 元/秒）
	Resolution        string  `json:"resolution,omitempty"`           // 视频分辨率档位（480P/720P/1080P）
	BizID             string  `json:"biz_id,omitempty"`               // 关联业务对象（镜头/分镜组/候选 ID），对账锚点
	PricedModel       string  `json:"priced_model,omitempty"`         // 实际命中的单价配置键（前缀匹配时可核对）
}

// promptBytes 输入字节数（估算对账 + 体积观察；不含 JSON 包装开销）。
func promptBytes(msgs []Message) int {
	n := 0
	for _, m := range msgs {
		n += len(m.Content)
	}
	return n
}

// truncate 截断（与 llm 包同口径；失败摘要不进正文，避免把超长错误整条落盘）。
func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "...(truncated)"
}

// ============================================================================
// Recorder：进程级记账器（唯一写者 + 共享计数 + 单价表）
// ============================================================================

// scenarioStat 分场景累计（成本看板「按场景分布」的数据源）。
type scenarioStat struct {
	Calls            uint64
	PromptTokens     uint64
	CompletionTokens uint64
	TotalTokens      uint64
	CostMicro        uint64
}

// Recorder 进程级记账器。
//
// ★ 为什么不叫 Journal：`Journal` 现在是"某个模型客户端上的装饰器"（见 Wrap），
// 而落盘队列、累计计数、单价表都是**全进程唯一**的东西，必须有个统管者。
// 混成一个对象会导致"两个客户端 = 两个队列 = 两个写者"，写坏 JSONL。
type Recorder struct {
	sink        *asyncSink // nil = 落盘关闭（或降级）—— 计数不受影响
	dir         string
	setupErr    string
	omitDetails bool // 不落消息正文/提示词/参数（见 Config.OmitDetails）

	// now 生成记录时刻。★ 可注入：跨天轮转的测试需要一个走得动的"今天"。
	now func() time.Time

	// ---- 累计计数（★ 全部原子量：Complete 会被多个 goroutine 并发调用）----
	callID             atomic.Uint64
	calls              atomic.Uint64 // 调用次数（含重试与失败）
	promptTokens       atomic.Uint64
	completionTokens   atomic.Uint64
	totalTokens        atomic.Uint64
	estimatedCalls     atomic.Uint64 // 走了本地估算的调用数
	unpricedCalls      atomic.Uint64 // 缺单价配置的调用数（EX-2 告警依据）
	chars              atomic.Uint64 // 语音合成的累计输入字符数
	costMicro          atomic.Uint64 // 累计成本（微元）
	estimatedCostMicro atomic.Uint64 // 其中估算口径部分（微元）

	// 分场景累计（读多写少，用 RWMutex 而非 atomic：要遍历，原子量给不了快照）
	scMu  sync.RWMutex
	scens map[string]*scenarioStat

	// 单价表（热更：整体替换指针，读者无锁）
	prices atomic.Pointer[PriceTable]
	// priceFile 单价文件路径（空 = 无文件，仅用注入/内置表）。
	priceFile string
	// priceWarn 单价加载告警（空 = 正常）。启动日志打印一次。
	priceWarn string
	// priceMu 串行化文件读写（保存/重载可能并发）。
	priceMu sync.Mutex

	// ---- 最近调用（内存环，供「AI 调用观测」实时查看）----
	//
	// ★ 只放内存、不落第二份盘：完整记录已经在 JSONL 里；这里是为了让页面
	// 每 3 秒轮询时不必重复扫几十 MB 的文件。
	recentMu sync.Mutex
	recent   []Record
	// recentLoaded 是否已完成首次装载（从日志尾读最近 N 条）
	recentLoaded bool
	// tailPath/tailOff 增量尾读游标（避免每次轮询重扫几十 MB）
	tailPath string
	tailOff  int64

	closeOnce sync.Once
}

// NewRecorder 创建记账器。
//
// 落盘起不来（目录建不出）**不返回错误**：那是运维环境问题，不该拦住服务启动
// —— 按契约降级为「不落盘 + 计数」，原因通过 SetupWarning() 暴露，由调用方打印。
func NewRecorder(cfg Config) *Recorder {
	r := &Recorder{now: time.Now, scens: map[string]*scenarioStat{}}
	r.omitDetails = cfg.OmitDetails

	// ---- 单价表：注入优先 → 文件 → 内置示例 ----
	if cfg.Prices != nil {
		r.prices.Store(cfg.Prices)
	}
	r.priceFile = strings.TrimSpace(cfg.PriceFile)
	if r.priceFile != "" {
		t, warn, err := LoadPriceFile(r.priceFile)
		if cfg.Prices == nil {
			r.prices.Store(t)
		}
		r.priceWarn = warn
		if err != nil {
			// ★ 保留原始错误供启动日志说明"为什么单价是示例值"
			r.priceWarn = warn
		}
	} else if cfg.Prices == nil {
		r.prices.Store(DefaultPriceTable())
		r.priceWarn = "未配置 LLM_PRICES_FILE，使用内置示例单价（未核对，成本仅供参考）"
	}

	// ---- 落盘 ----
	if !cfg.Enabled {
		// ★ 关闭路径：不建目录、不起协程、不占缓冲 —— 零开销。
		return r
	}
	if strings.TrimSpace(cfg.Dir) == "" {
		r.setupErr = "未指定 LLM_LOG_DIR（也无默认值），已降级为不落盘；token / 成本计数不受影响"
		return r
	}
	if err := os.MkdirAll(cfg.Dir, 0o755); err != nil {
		r.setupErr = fmt.Sprintf("创建日记目录失败（%s）：%v；已降级为不落盘，token / 成本计数不受影响",
			cfg.Dir, err)
		return r
	}
	r.dir = cfg.Dir
	r.sink = newAsyncSink(&fileWriter{dir: cfg.Dir, keepDays: cfg.KeepDays}, cfg.QueueSize)
	return r
}

// Wrap 用记账器包装一个模型客户端，返回该客户端的装饰器。
//
// model 只用于「记录这次请求用的是哪个模型」（`llm.Request` 里没有模型字段：
// 模型是 Client 的配置，不是每次请求的参数）。
//
// ★ 返回 error 只用于**编程错误**（inner 为 nil）；环境问题一律降级不报错。
func (r *Recorder) Wrap(model string, inner llm.Completer) (*Journal, error) {
	if inner == nil {
		return nil, errors.New("llmjournal: inner Completer 不能为 nil")
	}
	return &Journal{rec: r, inner: inner, model: model}, nil
}

// ============================================================================
// Journal：某个模型客户端上的装饰器
// ============================================================================

// Journal 给 llm.Completer 加"留痕 + 计数 + 计费"的装饰器。
//
// 实现 `llm.Completer`，因此对上层完全透明。
type Journal struct {
	rec   *Recorder
	inner llm.Completer
	model string
}

// Complete 实现 llm.Completer。
//
// 执行顺序（★ 顺序本身就是设计）：
//
//	① 取号 → ② **先把业务调用走完** → ③ 计数（恒执行）→ ④ 落盘（受开关控制）
//
// ★ 为什么业务调用在前：日记的成败绝不能反过来影响业务结果。
// 先算完再记，意味着"记账环节出任何问题"都发生在业务已经有结果之后，
// 最坏也只是少一条日志 —— 而反过来（先记后调）就可能因为写盘问题
// 把一个本来能成功的调用变成失败。
func (j *Journal) Complete(ctx context.Context, req llm.Request) (llm.Response, error) {
	callID := j.rec.callID.Add(1)
	start := time.Now() // 单调时钟：耗时不受注入时钟影响

	resp, err := j.inner.Complete(ctx, req) // ★ ② 业务先走完

	rec := j.buildRecord(ctx, callID, req, resp, err, time.Since(start))
	j.rec.observe(rec) // ★ ③ 恒执行（没有 if —— 这是"关了日志仍计数"的落点）

	if j.rec.sink != nil { // ★ ④ 只有落盘受开关控制
		j.rec.sink.Emit(rec)
	}
	return resp, err
}

// Model 该装饰器绑定的模型名（启动日志/排查用）。
func (j *Journal) Model() string { return j.model }

// buildRecord 组装一条记录（纯函数式：只读输入，不碰共享状态）。
func (j *Journal) buildRecord(ctx context.Context, callID uint64, req llm.Request,
	resp llm.Response, callErr error, elapsed time.Duration) Record {

	m := metaFrom(ctx)
	scenario := m.Scenario
	if scenario == "" {
		scenario = ScenarioUnknown
	}
	attempt := m.Attempt
	if attempt <= 0 {
		attempt = 1
	}

	now := j.rec.now() // ★ 只取一次：TS 与分时计价必须基于同一个时刻
	rec := Record{
		TS:          now.Format("2006-01-02T15:04:05.000-07:00"),
		CallID:      callID,
		Attempt:     attempt,
		Scenario:    scenario,
		Session:     m.SessionID,
		Prompt:      m.Prompt,
		ModelReq:    j.model,
		ModelResp:   resp.Model,
		Messages:    req.Messages,
		Output:      resp.Content,
		Status:      StatusOK,
		ElapsedMs:   elapsed.Milliseconds(),
		PromptBytes: promptBytes(req.Messages),
		OutputBytes: len(resp.Content),
	}
	if callErr != nil {
		rec.Status = statusOf(callErr)
		rec.Error = truncate(callErr.Error(), 300)
	}

	// ★ 账要、内容不要：tokens 已按原始 messages 估完，这里再清正文，
	// 既不影响成本口径，也不把提示词/图片落到磁盘。
	if j.rec.omitDetails {
		rec.Messages = nil
		rec.Output = ""
		rec.PromptBytes = 0
		rec.OutputBytes = 0
		rec.DetailsOmitted = true
	}

	// ---- token：服务端 usage 优先，缺失则本地估算 ----
	switch {
	case callErr == nil && (resp.PromptTokens > 0 || resp.CompletionTokens > 0):
		rec.PromptTokens = resp.PromptTokens
		rec.CompletionTokens = resp.CompletionTokens
		rec.PromptCacheHitTokens = resp.CacheHitTokens
		rec.UsageSource = UsageServer
	default:
		// 失败调用（被拒 / 超时 / 服务故障）拿不到服务端 usage；
		// 成功但服务端不返 usage 也同样落这一支。
		// ★ 估算的是"**尝试发出去**的那份输入"：即使请求在传输层就失败，
		//	它也是真实占用过预算的请求，记下来才能看出成本趋势。
		rec.PromptTokens = estimatePromptTokens(req.Messages)
		rec.CompletionTokens = EstimateTokens(resp.Content)
		switch {
		case rec.PromptTokens+rec.CompletionTokens > 0:
			rec.UsageSource = UsageEstimated
		default:
			rec.UsageSource = UsageNone
		}
	}
	rec.TotalTokens = rec.PromptTokens + rec.CompletionTokens

	// ---- 成本：按「实际计费的模型」+ 调用时刻 + 缓存命中 折算（PRD FR-2/3/4）----
	j.applyCost(&rec, now)
	return rec
}

// applyCost 折算成本并写回 Record。
//
// ★ 计价模型的选取顺序是「ModelResp → ModelReq」，两个都试：
//
//	优先 ModelResp（服务端回包里的实际模型）：请求 A 但服务端路由到 B 时，
//	账单按 B 算 —— 记账跟着账单走，才谈得上对账。
//	但**回包里的名字未必是配置里写的名字**：DeepSeek 可能回带版本号
//	（DeepSeek-V4.1-Flash-1017），千问会回带日期快照。若只认 ModelResp，
//	这些调用会被判成"缺单价"、金额记 0，而看板上只表现为"某功能突然不花钱了"。
//	⇒ 所以 ModelResp 查不到就回退 ModelReq；两边都查不到才算真的缺单价。
func (j *Journal) applyCost(rec *Record, at time.Time) {
	t := j.rec.prices.Load()

	if rec.TotalTokens == 0 {
		// 空调用（如直接报错、无任何输入输出）→ 成本 0，且不算"缺单价"。
		rec.CostSource = CostSourceNone
		return
	}
	if t == nil {
		rec.CostSource = CostSourceUnpriced
		return
	}

	pricedModel := ""
	var cost float64
	var tier string
	for _, cand := range distinctModels(rec.ModelResp, rec.ModelReq) {
		c, tr, ok := t.CostAt(cand, rec.PromptTokens, rec.PromptCacheHitTokens,
			rec.CompletionTokens, at)
		if ok {
			pricedModel, cost, tier = cand, c, tr
			break
		}
	}
	if pricedModel == "" {
		// EX-2：缺单价 → 成本 0 + 标注 unpriced（不静默按 0 元当成"没花钱"）
		rec.CostSource = CostSourceUnpriced
		return
	}
	// 单价快照取**本次实际生效**的档位价（分时/缓存），保证事后能逐条复算
	rate, _, _ := t.RateFor(pricedModel, at)
	rec.CostYuan = cost
	rec.PriceInPerKTok = rate.Input
	rec.PriceOutPerKTok = rate.Output
	rec.PriceCachePerKTok = rate.InputCacheHit
	rec.PriceTier = tier
	rec.PricedModel = pricedModel
	switch rec.UsageSource {
	case UsageServer:
		rec.CostSource = CostSourceBilled
	case UsageEstimated:
		// PRD FR-4：估算 token 的成本标 estimated，只用于趋势，不用于对账
		rec.CostSource = CostSourceEstimated
	default:
		rec.CostSource = CostSourceNone
	}
}

// distinctModels 去空去重（用于「resp 优先、req 兜底」的计价回退）。
func distinctModels(names ...string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(names))
	for _, n := range names {
		n = strings.TrimSpace(n)
		if n == "" || seen[n] {
			continue
		}
		seen[n] = true
		out = append(out, n)
	}
	return out
}

// statusOf 把错误映射成记录状态。
//
// ★ 非 llm.CallError 的错误统一归 service_fault（与调用方分类保持一致），
// 但**原始错误文本仍完整记进 Error 字段** —— 分类可以粗，证据不能丢，
// 否则排查时只剩一句"服务故障"。
func statusOf(err error) string {
	ce := llm.AsCallError(err)
	if ce == nil {
		return StatusServiceFault
	}
	switch ce.Kind {
	case llm.KindBadContract:
		return StatusBadContract
	case llm.KindEmptyOutput:
		return StatusEmptyOutput
	default:
		return StatusServiceFault
	}
}

// recentMax 内存环最多保留的调用条数。
const recentMax = 100

// observe 累计指标（★ 恒执行：与日志开关无关）并保留最近调用快照。
func (r *Recorder) observe(rec Record) {
	p, c := uint64(rec.PromptTokens), uint64(rec.CompletionTokens)
	r.calls.Add(1)
	r.promptTokens.Add(p)
	r.completionTokens.Add(c)
	r.totalTokens.Add(p + c)

	costMicro := uint64(0)
	if rec.CostYuan > 0 {
		costMicro = uint64(costToMicro(rec.CostYuan))
		r.costMicro.Add(costMicro)
		if rec.CostSource == CostSourceEstimated {
			r.estimatedCostMicro.Add(costMicro)
		}
	}
	if rec.UsageSource == UsageEstimated {
		r.estimatedCalls.Add(1)
	}
	if rec.CostSource == CostSourceUnpriced {
		r.unpricedCalls.Add(1)
	}

	if rec.Chars > 0 {
		r.chars.Add(uint64(rec.Chars))
	}

	r.scMu.Lock()
	st := r.scens[rec.Scenario]
	if st == nil {
		st = &scenarioStat{}
		r.scens[rec.Scenario] = st
	}
	st.Calls++
	st.PromptTokens += p
	st.CompletionTokens += c
	st.TotalTokens += p + c
	st.CostMicro += costMicro
	r.scMu.Unlock()

	r.pushRecent(rec)
}

// pushRecent 把刚发生的记录放进内存环（实时性；落盘后 tail 会按 (call_id,ts) 去重）。
func (r *Recorder) pushRecent(rec Record) {
	r.recentMu.Lock()
	defer r.recentMu.Unlock()
	r.appendRecentLocked(sanitizeRecent(rec))
}

// appendRecentLocked 追加并裁剪（调用方须持锁）。
func (r *Recorder) appendRecentLocked(rec Record) {
	r.recent = append(r.recent, rec)
	if len(r.recent) > recentMax {
		r.recent = r.recent[len(r.recent)-recentMax:]
	}
}

// hasRecentLocked 环里是否已有同一条（call_id 会跨进程重复，必须带 ts 才唯一）。
func (r *Recorder) hasRecentLocked(rec Record) bool {
	for i := len(r.recent) - 1; i >= 0; i-- {
		if r.recent[i].CallID == rec.CallID && r.recent[i].TS == rec.TS {
			return true
		}
	}
	return false
}

// Recent 取最近调用（倒序，最新在前）。limit <= 0 用 50。
//
// ★ 数据来源是**日志文件**而不是纯内存：进程重启后内存环为空，
// 若只看内存，"AI 调用观测"一重启就空白。这里首次调用时从最近日志
// 装载末尾 N 条，之后用 (路径, 偏移) 增量尾读，避免每次轮询重扫几十 MB。
func (r *Recorder) Recent(limit int) []Record {
	if limit <= 0 {
		limit = 50
	}
	r.recentMu.Lock()
	defer r.recentMu.Unlock()

	if !r.recentLoaded {
		r.loadRecentLocked()
		r.recentLoaded = true
	} else {
		r.tailRecentLocked()
	}

	n := len(r.recent)
	if limit > n {
		limit = n
	}
	out := make([]Record, 0, limit)
	for i := n - 1; i >= n-limit; i-- {
		out = append(out, r.recent[i])
	}
	return out
}

// loadRecentLocked 首次装载：扫最近 3 天文件，并与已有内存记录合并。
//
// ★ 为什么不能直接清空：首次调用 Recent 时，刚发生的记录可能还在落盘队列里
// （尚未写进文件）。清空再装载会把它们弄丢（表现为"点了生成，观测页却看不到"）。
func (r *Recorder) loadRecentLocked() {
	var disk []Record
	now := r.now()
	files := r.listLogFiles(now.AddDate(0, 0, -3), now)
	for _, path := range files {
		_, _, _ = scanFile(path, 0, func(rec Record) {
			rec = sanitizeRecent(rec)
			disk = append(disk, rec)
			if len(disk) > recentMax {
				disk = disk[len(disk)-recentMax:]
			}
		})
		r.tailPath = path
	}
	if r.tailPath != "" {
		if st, err := os.Stat(r.tailPath); err == nil {
			r.tailOff = st.Size()
		}
	}
	// 合并：磁盘记录在前，内存里尚未落盘的追加在后（按 TS 重排）
	for _, live := range r.recent {
		if !containsRecent(disk, live) {
			disk = append(disk, live)
		}
	}
	sort.SliceStable(disk, func(i, j int) bool { return disk[i].TS < disk[j].TS })
	if len(disk) > recentMax {
		disk = disk[len(disk)-recentMax:]
	}
	r.recent = disk
}

// containsRecent 判断列表里是否已有同一条（call_id 跨进程会重复，必须带 ts）。
func containsRecent(list []Record, rec Record) bool {
	for i := len(list) - 1; i >= 0; i-- {
		if list[i].CallID == rec.CallID && list[i].TS == rec.TS {
			return true
		}
	}
	return false
}

// tailRecentLocked 增量尾读：只读上次位置之后的新行（半个行留给下次）。
func (r *Recorder) tailRecentLocked() {
	now := r.now()
	files := r.listLogFiles(now.AddDate(0, 0, -3), now)
	if len(files) == 0 {
		return
	}
	newest := files[len(files)-1]
	if newest != r.tailPath {
		// 跨天新文件：从头读（刚创建，通常很小）
		r.tailPath = newest
		r.tailOff = 0
	}
	st, err := os.Stat(r.tailPath)
	if err != nil {
		return
	}
	if st.Size() < r.tailOff { // 被截断/重建
		r.tailOff = 0
	}
	if st.Size() == r.tailOff {
		return
	}
	f, err := os.Open(r.tailPath)
	if err != nil {
		return
	}
	defer f.Close()
	if _, err := f.Seek(r.tailOff, io.SeekStart); err != nil {
		return
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return
	}
	text := string(data)
	end := strings.LastIndexByte(text, '\n') + 1
	if end <= 0 {
		return // 只有半行，等下次写完
	}
	for _, ln := range strings.Split(text[:end], "\n") {
		ln = strings.TrimSpace(ln)
		if ln == "" {
			continue
		}
		var rec Record
		if json.Unmarshal([]byte(ln), &rec) != nil {
			continue // 损坏行跳过（与查询层同口径）
		}
		if r.hasRecentLocked(rec) {
			continue // 已由 pushRecent 实时加入
		}
		r.appendRecentLocked(sanitizeRecent(rec))
	}
	r.tailOff += int64(end)
}

// sanitizeRecent 复制记录并把过大的 data URI 换成占位串。
//
// ★ 保留小图以便页面直接预览；大图只留尺寸说明，需要原图时走 Find 读落盘记录。
func sanitizeRecent(rec Record) Record {
	const inlineKeep = 256 << 10
	if len(rec.Messages) == 0 {
		return rec
	}
	msgs := make([]llm.Message, len(rec.Messages))
	copy(msgs, rec.Messages)
	for i := range msgs {
		if len(msgs[i].Parts) == 0 {
			continue
		}
		parts := make([]llm.ContentPart, len(msgs[i].Parts))
		copy(parts, msgs[i].Parts)
		for j := range parts {
			u := parts[j].ImageURL
			if u == nil || !strings.HasPrefix(u.URL, "data:") || len(u.URL) <= inlineKeep {
				continue
			}
			comma := strings.Index(u.URL, ",")
			prefix := "data:image/unknown;base64,"
			if comma > 0 {
				prefix = u.URL[:comma+1]
			}
			parts[j].ImageURL = &llm.ImageURL{URL: fmt.Sprintf("%s<内联图片 %dKB，点开详情查看原图>", prefix, len(u.URL)/1024)}
		}
		msgs[i].Parts = parts
	}
	rec.Messages = msgs
	return rec
}

// costToMicro 元 → 微元（整数，用于累计；避免 float64 累加漂移）。
func costToMicro(yuan float64) int64 {
	if yuan <= 0 {
		return 0
	}
	return int64(yuan*microYuan + 0.5)
}

func microToYuan(m uint64) float64 { return float64(m) / microYuan }

// ============================================================================
// 生命周期与自检
// ============================================================================

// SetupWarning 落盘初始化降级原因（空 = 一切正常）。
func (r *Recorder) SetupWarning() string { return r.setupErr }

// PriceWarning 单价加载告警（空 = 一切正常）。
func (r *Recorder) PriceWarning() string { return r.priceWarn }

// LogTarget 日记目录（落盘启用时非空；供启动日志显示）。
func (r *Recorder) LogTarget() string { return r.dir }

// Close 收尾：把队列里已排队的记录写完再关文件（幂等）。
//
// ★ 必须调用（应用在退出路径上调）：不调就会丢掉最后一批记录 ——
// 而"崩溃 / 重启前的最后几条"恰恰是排查最需要的那几条。
func (r *Recorder) Close() {
	r.closeOnce.Do(func() {
		if r.sink != nil {
			r.sink.Close()
		}
	})
}

// FlushForTest 等待已投递的记录全部落盘（跨包测试的同步点；生产不需要）。
//
// ★ 单独导出一个"测试用"名字，而不是把 flush 直接导出：
//
//	生产代码看到 flush 会忍不住在退出路径之外调用它，而刷新是 Close 的职责。
func (r *Recorder) FlushForTest(timeout time.Duration) bool { return r.flush(timeout) }

// flush 等待已投递的记录全部落盘（测试同步点；生产不需要）。
func (r *Recorder) flush(timeout time.Duration) bool {
	if r.sink == nil {
		return true
	}
	return r.sink.flush(timeout)
}

// ============================================================================
// 单价表：读取 / 热更
// ============================================================================

// Prices 当前生效的单价表（只读，禁止修改返回对象）。
func (r *Recorder) Prices() *PriceTable { return r.prices.Load() }

// PriceFile 单价文件路径（空 = 无文件）。
func (r *Recorder) PriceFile() string { return r.priceFile }

// SetPrices 进程内替换单价表（不落盘；落盘用 SavePrices）。
func (r *Recorder) SetPrices(t *PriceTable) {
	if t == nil {
		return
	}
	r.prices.Store(t)
	r.priceWarn = ""
}

// ReloadPrices 从文件重新载入单价表（热更入口：看板「重新加载」按钮 / 文件监视）。
func (r *Recorder) ReloadPrices() error {
	if r.priceFile == "" {
		return fmt.Errorf("llmjournal: 未配置单价文件（LLM_PRICES_FILE 为空）")
	}
	r.priceMu.Lock()
	defer r.priceMu.Unlock()
	t, warn, err := LoadPriceFile(r.priceFile)
	if err != nil {
		r.priceWarn = warn // 保留旧表继续跑（不让一次改错价停掉记账）
		return err
	}
	r.prices.Store(t)
	r.priceWarn = ""
	return nil
}

// SavePrices 校验 → 写文件 → 生效。
//
// ★ 先写文件再换内存：反过来的话，一旦写盘失败，进程里跑的是新价、
// 磁盘上还是旧价，重启即"价格悄悄回滚"，且没有任何提示。
func (r *Recorder) SavePrices(t *PriceTable) error {
	if t == nil {
		return fmt.Errorf("llmjournal: 单价表为空")
	}
	// 复用解析器做同一套校验（负价 / NaN / 空表）
	raw, err := marshalPrices(t)
	if err != nil {
		return err
	}
	parsed, err := ParsePriceTable(raw)
	if err != nil {
		return err
	}
	parsed.UpdatedAt = r.now().Format(time.RFC3339)
	parsed.Note = t.Note

	if r.priceFile != "" {
		r.priceMu.Lock()
		err = SavePriceFile(r.priceFile, parsed)
		r.priceMu.Unlock()
		if err != nil {
			return err
		}
	}
	r.SetPrices(parsed)
	return nil
}

// WatchPrices 文件监视：单价文件被外部编辑后自动生效（默认 1 分钟粒度）。
//
// ★ 为什么用轮询而不是 fsnotify：零第三方依赖是项目硬性要求
// （AGENTS.md §硬性要求 3）。1 分钟粒度对"改个价格"完全够用。
func (r *Recorder) WatchPrices(ctx context.Context, interval time.Duration) {
	if r.priceFile == "" {
		return
	}
	if interval <= 0 {
		interval = time.Minute
	}
	var lastMod time.Time
	if fi, err := os.Stat(r.priceFile); err == nil {
		lastMod = fi.ModTime()
	}
	tk := time.NewTicker(interval)
	defer tk.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tk.C:
			fi, err := os.Stat(r.priceFile)
			if err != nil {
				continue // 文件被临时移走（编辑中）→ 不动当前表
			}
			if fi.ModTime().Equal(lastMod) {
				continue
			}
			lastMod = fi.ModTime()
			_ = r.ReloadPrices() // 失败时 ReloadPrices 内部保留旧表 + 记 priceWarn
		}
	}
}

// ============================================================================
// 累计指标（LLM 日记 / Token 成本层）
// ============================================================================

// Stats 记账层累计指标快照。
type Stats struct {
	Calls            uint64 // 累计调用次数（含重试与失败）
	PromptTokens     uint64
	CompletionTokens uint64
	TotalTokens      uint64
	EstimatedCalls   uint64 // 走了本地估算的调用数（成本为估算口径）
	UnpricedCalls    uint64 // 缺单价配置的调用数（成本记 0，需补单价表）
	TTSChars         uint64 // 语音合成累计输入字符数

	CostYuan          float64 // 累计成本（元）
	EstimatedCostYuan float64 // 其中「估算口径」部分（元），不可用于对账

	TokensByScenario map[string]uint64  // 分场景 token
	CallsByScenario  map[string]uint64  // 分场景调用次数
	CostByScenario   map[string]float64 // 分场景成本（元）

	JournalEnabled   bool   // 落盘是否**真的**在工作（关闭或降级均为 false）
	JournalWritten   uint64 // 累计落盘条数
	JournalDropped   uint64 // 队列满丢弃条数
	JournalWriteFail uint64 // 写盘失败次数

	PriceModels   []string // 已配置单价的模型
	PriceVerified bool     // 单价是否已核对
}

// Stats 取累计指标快照。
func (r *Recorder) Stats() Stats {
	st := Stats{
		Calls:             r.calls.Load(),
		PromptTokens:      r.promptTokens.Load(),
		CompletionTokens:  r.completionTokens.Load(),
		TotalTokens:       r.totalTokens.Load(),
		EstimatedCalls:    r.estimatedCalls.Load(),
		UnpricedCalls:     r.unpricedCalls.Load(),
		TTSChars:          r.chars.Load(),
		CostYuan:          microToYuan(r.costMicro.Load()),
		EstimatedCostYuan: microToYuan(r.estimatedCostMicro.Load()),
		TokensByScenario:  map[string]uint64{},
		CallsByScenario:   map[string]uint64{},
		CostByScenario:    map[string]float64{},
	}
	r.scMu.RLock()
	for k, v := range r.scens {
		st.TokensByScenario[k] = v.TotalTokens
		st.CallsByScenario[k] = v.Calls
		st.CostByScenario[k] = microToYuan(v.CostMicro)
	}
	r.scMu.RUnlock()

	if r.sink != nil {
		st.JournalEnabled = true
		st.JournalWritten = r.sink.written.Load()
		st.JournalDropped = r.sink.dropped.Load()
		st.JournalWriteFail = r.sink.writeFail.Load()
	}
	if t := r.prices.Load(); t != nil {
		st.PriceModels = t.PricedModels()
		st.PriceVerified = t.Verified
	}
	return st
}

// ============================================================================
// 语音合成（TTS）记账
// ============================================================================

// Kind 取值（Record.Kind）。
const (
	// KindLLM 文本/多模态大模型调用（Record.Kind 为空串时的语义）。
	KindLLM = "llm"
	// KindImage 文生图（按张计费，数量在 Units，单位「张」）。
	KindImage = "image"
	// KindVideo 文生/图生视频（按秒计费，数量在 Units，单位「秒」）。
	KindVideo = "video"
	// KindTTS 语音合成调用（按输入字符计费）。
	KindTTS = "tts"
)

// TTSInput 一次语音合成的记账入参。
//
// ★ 只收"算钱必需 + 排查够用"的字段：字符数、模型、音色、耗时、状态。
//
//	不塞待合成全文 —— 台词正文已在项目数据里，账本再存一份只会让
//	日志体积翻倍，而且两处正文哪天不一致反而更难查。
//
// ★ 上面那条是 v1 的判断，v2 起 Text 改为必传（默认仍不落盘以外的地方）：
//
//	观测页要回答的问题从"花了多少"扩到"到底念了什么"—— 尤其是同一句台词
//	在不同音色/语速下重试时，只凭字符数根本分不出两次请求差在哪。
//	体积代价可接受（一句台词几十字节），而缺失会直接让页面变成一串数字。
type TTSInput struct {
	// Model 合成模型（如 cosyvoice-v3.5-plus），用于查字符单价。
	Model string
	// Chars 输入字符数（按 rune 计，与百炼「按输入文本字符数」口径一致）。
	Chars int
	// Voice 音色（系统音色名 / 复刻或设计得到的 voice_id）。
	Voice string
	// Text 待合成全文（观测页展示"念的是什么"）。
	Text string
	// Instruction 自由指令（自然语言描述语气/情绪）。
	Instruction string
	// Params 其余合成参数快照（format / rate / instruction …）。
	//
	// ★ 用 map 而不是给每项加字段：不同供应商参数还在变，账本先按"原样留痕"
	// 存一坨，避免以后每接一家就要改一次 Record 契约。
	Params map[string]any
	// Scenario 业务场景（默认 ScenarioTTSSynth）。
	Scenario string
	// Session 项目 / 任务标识。
	Session string
	// Status 结果状态：StatusOK / StatusServiceFault。
	Status string
	// Error 失败摘要（已截断，不含凭证）。
	Error string
	// ElapsedMs 耗时（毫秒）。
	ElapsedMs int64
}

// AddTTS 记录一次语音合成的成本，返回落盘的那条记录（便于测试断言）。
//
// ★ 成本为什么按字符而不是按音频时长：
//
//	百炼的计费规则就是「按输入文本字符数计费，输出不计费」。按时长估算要先
//	假设"多少字对应多少秒"，而语速、语气、停顿都会让这个假设漂 —— 凭空多
//	一层误差，还不好解释。字符数是账单的真实口径，直接数最准。
//	（音频时长只影响"够不够长"，不影响花多少钱。）
func (r *Recorder) AddTTS(in TTSInput) Record {
	now := r.now()
	scenario := in.Scenario
	if scenario == "" {
		scenario = ScenarioTTSSynth
	}
	status := in.Status
	if status == "" {
		status = StatusOK
	}
	chars := in.Chars
	if chars < 0 {
		chars = 0
	}

	rec := Record{
		TS:        now.Format("2006-01-02T15:04:05.000-07:00"),
		CallID:    r.callID.Add(1),
		Attempt:   1,
		Kind:      KindTTS,
		Scenario:  scenario,
		Session:   in.Session,
		ModelReq:  in.Model,
		ModelResp: in.Model,
		Voice:     in.Voice,
		Chars:     chars,
		Status:    status,
		Error:     truncate(in.Error, 300),
		ElapsedMs: in.ElapsedMs,
		// 待合成全文 + 参数：观测页要看"念的是什么、用什么语气念的"。
		// ★ 只是留痕，不参与计价（计价只认 chars × 字符单价）。
		RequestText:   in.Text,
		RequestParams: ttsParams(in),
	}
	// OmitDetails 的口径与其他记录一致：只挡"内容"，字符数/金额照记。
	// ★ 漏掉这一处，配置了"要账不要内容"的部署仍会把台词写进日志。
	if r.omitDetails {
		rec.RequestText = ""
		rec.RequestParams = nil
		rec.DetailsOmitted = true
	}

	// ---- 计价：字符数 × 字符单价 ----
	if t := r.prices.Load(); t != nil && chars > 0 {
		if cost, p, ok := t.TTSCost(in.Model, chars); ok {
			rec.CostYuan = cost
			rec.PriceCharPerK = p.PerKChar
			rec.PricedModel = in.Model
			// ★ 标记为 counted：这里不是"估算"，字符数是我们自己数出来的确定值。
			//	与 estimated（本地估 token）区分开 —— 后者只配看趋势，前者能对账。
			rec.CostSource = CostSourceCounted
		} else {
			rec.CostSource = CostSourceUnpriced
		}
	} else if chars == 0 {
		rec.CostSource = CostSourceNone
	} else {
		rec.CostSource = CostSourceUnpriced
	}

	r.observe(rec)
	if r.sink != nil {
		r.sink.Emit(rec)
	}
	return rec
}

// ttsParams 合成参数快照：显式 Params 优先，再补 instruction。
//
// ★ 为什么不在调用方拼：instruction 与 Params 是两个来源（结构化字段 / 适配器
// 透传），分散拼会出现"有的记录带 instruction、有的不带"，而观测页只能
// 按同一形状渲染。没有参数时返回 nil（JSON 里直接省略，不给空对象噪音）。
func ttsParams(in TTSInput) map[string]any {
	var out map[string]any
	if len(in.Params) > 0 {
		out = make(map[string]any, len(in.Params)+1)
		for k, v := range in.Params {
			out[k] = v
		}
	}
	if strings.TrimSpace(in.Instruction) != "" {
		if out == nil {
			out = map[string]any{}
		}
		// 结构化字段优先：适配器若已把 instruction 放进 Params，以这里为准，
		// 避免同一语义两个值（一个截断过、一个没截断）互相打架。
		out["instruction"] = in.Instruction
	}
	return out
}

// ============================================================================
// 图 / 视频生成记账
// ============================================================================

// MediaInput 一次图/视频生成的记账入参。
//
// ★ 与 TTS 的区别：TTS 的单价在 llmjournal 的单价表里（按千字符），
// 而图/视频的单价在**模型注册表**（film/models.json）里 —— 因为同一个模型的
// 价格随分辨率/档位变化，只有注册表知道当前口径。这里接收**已经算好的金额**，
// 同时把单价与数量一起落盘，保证事后可复算（改价不影响历史）。
type MediaInput struct {
	Kind           string  // KindImage / KindVideo
	Model          string  // 模型 ID（qwen-image-2.1-turbo / wan3.0-video）
	Scenario       string  // 默认按 Kind 推断：image_gen / video_gen
	Units          int     // 图=张数，视频=秒数
	Unit           string  // 「张」/「秒」
	TaskType       string  // 视频任务类型（text2video/image2video/reference）
	ProviderTaskID string  // 供应商任务 ID
	PricePerUnit   float64 // 单价快照（元/张 或 元/秒）
	CostYuan       float64 // 本次成本（元）
	Resolution     string  // 视频档位（可空）
	BizID          string  // 关联镜头/分镜组/候选 ID
	Session        string  // 项目 / 集标识
	Status         string  // StatusOK / StatusServiceFault
	Error          string  // 失败摘要
	ElapsedMs      int64
	// Prompt 最终提示词（观测页要看"到底发了什么"）。
	Prompt string
	// Refs 参考图路径（不存 base64：账本不做图片仓库）。
	Refs []string
	// Params 生成参数快照。
	Params map[string]any
	// TS 落盘时刻（RFC3339）。空 = 现在。回填历史数据时用候选的创建时间。
	TS string
}

// AddMedia 记录一次图/视频生成的成本。
//
// ★ 口径为 counted：数量（张数/秒数）是我们自己数出来的确定值，
// 价格来自模型注册表，不依赖服务端回包，因此可直接用于对账。
func (r *Recorder) AddMedia(in MediaInput) Record {
	now := r.now()
	ts := in.TS
	if ts == "" {
		ts = now.Format("2006-01-02T15:04:05.000-07:00")
	}
	kind := in.Kind
	if kind != KindImage && kind != KindVideo {
		kind = KindImage
	}
	scenario := in.Scenario
	if scenario == "" {
		if kind == KindVideo {
			scenario = ScenarioVideoGen
		} else {
			scenario = ScenarioImageGen
		}
	}
	status := in.Status
	if status == "" {
		status = StatusOK
	}
	units := in.Units
	if units < 0 {
		units = 0
	}
	unit := in.Unit
	if unit == "" {
		if kind == KindVideo {
			unit = "秒"
		} else {
			unit = "张"
		}
	}

	rec := Record{
		TS:             ts,
		CallID:         r.callID.Add(1),
		Attempt:        1,
		Kind:           kind,
		Scenario:       scenario,
		Session:        in.Session,
		ModelReq:       in.Model,
		ModelResp:      in.Model,
		Units:          units,
		Unit:           unit,
		TaskType:       in.TaskType,
		ProviderTaskID: in.ProviderTaskID,
		RequestPrompt:  in.Prompt,
		RequestRefs:    in.Refs,
		RequestParams:  in.Params,
		Resolution:     in.Resolution,
		BizID:          in.BizID,
		Status:         status,
		Error:          truncate(in.Error, 300),
		ElapsedMs:      in.ElapsedMs,
		CostYuan:       in.CostYuan,
		PricePerUnit:   in.PricePerUnit,
		UsageSource:    UsageServer, // 数量由业务侧确定（张数 / 供应商 usage 的时长）
	}
	if r.omitDetails {
		rec.RequestPrompt = ""
		rec.RequestRefs = nil
		rec.RequestParams = nil
		rec.DetailsOmitted = true
	}
	switch {
	case in.CostYuan > 0:
		rec.CostSource = CostSourceCounted
	case units == 0:
		rec.CostSource = CostSourceNone
	default:
		rec.CostSource = CostSourceUnpriced
	}

	r.observe(rec)
	if r.sink != nil {
		r.sink.Emit(rec)
	}
	return rec
}
