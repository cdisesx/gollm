// Package llmjournal 是「LLM 调用日记 + 成本账」的实现。
//
// 需求：每次调用大模型都留一条本地记录 —— 完整输入 + 模型原始输出 +
// token 计数 + 耗时 + 结果状态 + **本次花掉多少钱**；`LLM_LOG=off` 可停落盘，
// **但 token / 成本计数必须继续**。
//
// 设计要点：
//
//	① 装饰器落点：包装 llm.Completer（全项目对模型补全的唯一依赖点），插在
//	   客户端与调用方之间。业务代码除了打场景标注（ctx）之外零改动，测试桩照旧。
//	② 一个进程一个 Recorder，多个模型客户端共用：Recorder 持有唯一的落盘队列
//	   与累计计数，Wrap(model, client) 各自产出带模型名的 Journal —— 写者必须唯一。
//	③ 计数与落盘解耦：计数路径恒执行、无分支；落盘只由 sink != nil 控制。
//	④ 旁路绝不阻塞：落盘走单写协程 + 有界队列，队列满即丢弃并计数。
//	⑤ 成本在记录时算死：金额 + 当时单价一起落盘，改价不影响历史。
//	⑥ 不碰 llm 包契约：场景/会话标注走 ctx（见 meta.go）。
//
// 零第三方依赖：encoding/json + os + sync + time 足够。
package llmjournal

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cdisesx/gollm/llm"
)

// ============================================================================
// 常量
// ============================================================================

// 记录状态（写入日记的 status 字段）。取值与 llm.ErrorKind 一一对应，不另造词汇。
const (
	StatusOK           = "ok"
	StatusBadContract  = "bad_contract"
	StatusEmptyOutput  = "empty_output"
	StatusServiceFault = "service_fault"
)

// usage_source 取值（token 数的来源，决定它能不能当账用）。
const (
	UsageServer    = "server"    // 服务端返回的权威 usage
	UsageEstimated = "estimated" // 本地估算（只用于看趋势，不用于计费对账）
	UsageNone      = "none"      // 无可计内容
)

// cost_source 取值（成本可信度，决定它能不能拿去对账）。
const (
	// CostSourceBilled 实付口径：token 来自服务端 usage，成本可直接与账单核对。
	CostSourceBilled = "billed"
	// CostSourceEstimated 估算口径：token 是本地估算，成本只用于看趋势，不可对账。
	CostSourceEstimated = "estimated"
	// CostSourceUnpriced 无单价配置：成本记 0，需要补单价表。
	CostSourceUnpriced = "unpriced"
	// CostSourceNone 无 token 可计（空调用），成本 0，不构成"缺配置"。
	CostSourceNone = "none"
	// CostSourceRecomputed 补算口径：落盘时没算出成本，看板读取时用当前单价表
	// 按记录自身的 tokens / 时刻临时补算。只作用于从未算出过金额的记录。
	CostSourceRecomputed = "recomputed"
)

// DefaultQueueSize 落盘缓冲默认条数。
const DefaultQueueSize = 1024

// ============================================================================
// 配置
// ============================================================================

// Config 记账器配置（全部来自环境变量）。
type Config struct {
	// Enabled 落盘开关（对应 LLM_LOG）。false = 只计数不落盘。
	Enabled bool
	// Dir 日记目录（对应 LLM_LOG_DIR，自动创建）。Enabled 且为空 → 降级。
	Dir string
	// QueueSize 落盘缓冲条数（对应 LLM_LOG_QUEUE）；≤0 → DefaultQueueSize。
	QueueSize int
	// KeepDays 日记保留天数（对应 LLM_LOG_KEEP_DAYS）。0 = 不清理（默认）。
	KeepDays int
	// Prices 单价表（进程内注入，优先于 PriceFile；测试与探针用）。
	Prices *PriceTable
	// PriceFile 单价表文件（对应 LLM_PRICES_FILE）。空 = 不读文件，用内置示例表。
	PriceFile string
}

// ============================================================================
// 记录契约（JSONL，一行 = 一次调用）
// ============================================================================

// Record 一次 LLM 调用的完整留痕（含成本）。
//
// ★ 一条 = 一次 Complete 调用，不是一次业务逻辑调用：
// 契约失败重试会真的二次计费，所以重试必须各记一条（用 Attempt 区分）。
type Record struct {
	// --- 调用身份 ---
	TS      string `json:"ts"`      // 调用开始时刻（RFC3339 带毫秒）
	CallID  uint64 `json:"call_id"` // 进程内单调自增（对账 / 去重锚点）
	Attempt int    `json:"attempt"` // 同一逻辑调用的第几次尝试（重试递增）

	// --- 调用来源（运维标注，见 meta.go）---
	Scenario string `json:"scenario"`
	Session  string `json:"session,omitempty"`

	// --- 模型 ---
	ModelReq  string `json:"model_req"`            // 请求的模型名
	ModelResp string `json:"model_resp,omitempty"` // 服务端回包里的模型名（核对实际档位）

	// --- 输入输出全文 ---
	Messages []Message `json:"messages"`         // 完整输入（含系统提示词 / Few-Shot / 上下文）
	Output   string    `json:"output,omitempty"` // 模型原始输出（逐字，不裁剪）

	// --- 结果 ---
	Status string `json:"status"`          // 见 Status* 常量
	Error  string `json:"error,omitempty"` // 失败摘要（已截断，不含凭证）

	// --- token / 规模 ---
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	// PromptCacheHitTokens 输入中命中上下文缓存的 token 数（厂商不返回则为 0）。
	// ★ 单独落这一列，因为它的单价可能只有标准价的 1/50。
	PromptCacheHitTokens int    `json:"prompt_cache_hit_tokens,omitempty"`
	UsageSource          string `json:"usage_source"` // 见 Usage* 常量
	ElapsedMs            int64  `json:"elapsed_ms"`
	PromptBytes          int    `json:"prompt_bytes"`
	OutputBytes          int    `json:"output_bytes"`

	// --- 成本（记录时算死，历史不随单价变动）---
	// ★ 金额与单价一起存：只存金额答不出"这条 3.2 元怎么算的"；只存单价历史金额会随改价漂移。
	CostYuan          float64 `json:"cost_yuan"`                      // 本次成本（元）
	CostSource        string  `json:"cost_source"`                    // billed / estimated / unpriced / none
	PriceInPerKTok    float64 `json:"price_in_per_ktok,omitempty"`    // 输入（未命中）单价快照（元/千 token）
	PriceOutPerKTok   float64 `json:"price_out_per_ktok,omitempty"`   // 输出单价快照（元/千 token）
	PriceCachePerKTok float64 `json:"price_cache_per_ktok,omitempty"` // 输入（缓存命中）单价快照（元/千 token）
	PriceTier         string  `json:"price_tier,omitempty"`           // standard / offpeak（分时计价的档位）
	PricedModel       string  `json:"priced_model,omitempty"`         // 实际命中的单价配置键
}

func promptBytes(msgs []Message) int {
	n := 0
	for _, m := range msgs {
		n += len(m.Content)
	}
	return n
}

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
// ★ 落盘队列、累计计数、单价表都是全进程唯一的东西，必须有统管者。
// 多个客户端各自持有 Journal 但共用同一个 Recorder（写者唯一）。
type Recorder struct {
	sink     *asyncSink // nil = 落盘关闭（或降级）—— 计数不受影响
	dir      string
	setupErr string

	// now 生成记录时刻。★ 可注入：跨天轮转的测试需要一个走得动的"今天"。
	now func() time.Time

	// ---- 累计计数（★ 全部原子量：Complete 会被多个 goroutine 并发调用）----
	callID             atomic.Uint64
	calls              atomic.Uint64
	promptTokens       atomic.Uint64
	completionTokens   atomic.Uint64
	totalTokens        atomic.Uint64
	estimatedCalls     atomic.Uint64
	unpricedCalls      atomic.Uint64
	costMicro          atomic.Uint64
	estimatedCostMicro atomic.Uint64

	// 分场景累计（读多写少，用 RWMutex：要遍历，原子量给不了快照）
	scMu  sync.RWMutex
	scens map[string]*scenarioStat

	// 单价表（热更：整体替换指针，读者无锁）
	prices    atomic.Pointer[PriceTable]
	priceFile string
	priceWarn string
	priceMu   sync.Mutex

	closeOnce sync.Once
}

// NewRecorder 创建记账器。
//
// 落盘起不来（目录建不出）不返回错误：那是运维环境问题，不该拦住服务启动
// —— 按契约降级为「不落盘 + 计数」，原因通过 SetupWarning() 暴露。
func NewRecorder(cfg Config) *Recorder {
	r := &Recorder{now: time.Now, scens: map[string]*scenarioStat{}}

	// ---- 单价表：注入优先 → 文件 → 内置示例 ----
	if cfg.Prices != nil {
		r.prices.Store(cfg.Prices)
	}
	r.priceFile = strings.TrimSpace(cfg.PriceFile)
	if r.priceFile != "" {
		t, warn, _ := LoadPriceFile(r.priceFile)
		if cfg.Prices == nil {
			r.prices.Store(t)
		}
		r.priceWarn = warn
	} else if cfg.Prices == nil {
		r.prices.Store(DefaultPriceTable())
		r.priceWarn = "未配置 LLM_PRICES_FILE，使用内置示例单价（未核对，成本仅供参考）"
	}

	// ---- 落盘 ----
	if !cfg.Enabled {
		return r // 关闭路径：不建目录、不起协程、不占缓冲 —— 零开销
	}
	if strings.TrimSpace(cfg.Dir) == "" {
		r.setupErr = "未指定 LLM_LOG_DIR（也无默认值），已降级为不落盘；token / 成本计数不受影响"
		return r
	}
	if err := os.MkdirAll(cfg.Dir, 0o755); err != nil {
		r.setupErr = fmt.Sprintf("创建日记目录失败（%s）：%v；已降级为不落盘，token / 成本计数不受影响", cfg.Dir, err)
		return r
	}
	r.dir = cfg.Dir
	r.sink = newAsyncSink(&fileWriter{dir: cfg.Dir, keepDays: cfg.KeepDays}, cfg.QueueSize)
	return r
}

// Wrap 用记账器包装一个模型客户端，返回该客户端的装饰器。
//
// model 只用于「记录这次请求用的是哪个模型」（llm.Request 里没有模型字段）。
// ★ 返回 error 只用于编程错误（inner 为 nil）；环境问题一律降级不报错。
func (r *Recorder) Wrap(model string, inner llm.Completer) (*Journal, error) {
	if inner == nil {
		return nil, errors.New("llmjournal: inner Completer 不能为 nil")
	}
	return &Journal{rec: r, inner: inner, model: model}, nil
}

// ============================================================================
// Journal：某个模型客户端上的装饰器
// ============================================================================

// Journal 给 llm.Completer 加「留痕 + 计数 + 计费」的装饰器。实现 llm.Completer，
// 因此对上层完全透明。
type Journal struct {
	rec   *Recorder
	inner llm.Completer
	model string
}

// Complete 实现 llm.Completer。
//
// 执行顺序（★ 顺序本身就是设计）：
//
//	① 取号 → ② 先把业务调用走完 → ③ 计数（恒执行）→ ④ 落盘（受开关控制）
//
// ★ 为什么业务调用在前：日记的成败绝不能反过来影响业务结果。
func (j *Journal) Complete(ctx context.Context, req llm.Request) (llm.Response, error) {
	callID := j.rec.callID.Add(1)
	start := time.Now()

	resp, err := j.inner.Complete(ctx, req) // ② 业务先走完

	rec := j.buildRecord(ctx, callID, req, resp, err, time.Since(start))
	j.rec.observe(rec) // ③ 恒执行（没有 if）

	if j.rec.sink != nil { // ④ 只有落盘受开关控制
		j.rec.sink.Emit(rec)
	}
	return resp, err
}

// Model 该装饰器绑定的模型名。
func (j *Journal) Model() string { return j.model }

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

	// ---- token：服务端 usage 优先，缺失则本地估算 ----
	switch {
	case callErr == nil && (resp.PromptTokens > 0 || resp.CompletionTokens > 0):
		rec.PromptTokens = resp.PromptTokens
		rec.CompletionTokens = resp.CompletionTokens
		rec.PromptCacheHitTokens = resp.CacheHitTokens
		rec.UsageSource = UsageServer
	default:
		// 失败调用拿不到服务端 usage；成功但服务端不返 usage 也落这一支。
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

	j.applyCost(&rec, now)
	return rec
}

// applyCost 折算成本并写回 Record。
//
// ★ 计价模型的选取顺序是「ModelResp → ModelReq」：优先服务端回包里的实际模型
// （请求 A 但路由到 B 时账单按 B 算），但回包名字可能带版本号/日期快照，
// 查不到就回退 ModelReq；两边都查不到才算真的缺单价。
func (j *Journal) applyCost(rec *Record, at time.Time) {
	t := j.rec.prices.Load()

	if rec.TotalTokens == 0 {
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
		rec.CostSource = CostSourceUnpriced
		return
	}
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
		rec.CostSource = CostSourceEstimated
	default:
		rec.CostSource = CostSourceNone
	}
}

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

// statusOf 把错误映射成记录状态。非 llm.CallError 统一归 service_fault，
// 但原始错误文本仍完整记进 Error 字段（分类可以粗，证据不能丢）。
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

// observe 累计指标（★ 恒执行：与日志开关无关）。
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

// LogTarget 日记目录（落盘启用时非空）。
func (r *Recorder) LogTarget() string { return r.dir }

// Close 收尾：把队列里已排队的记录写完再关文件（幂等）。
// ★ 必须调用：不调就会丢掉最后一批记录，而"崩溃/重启前的最后几条"恰是排查最需要的。
func (r *Recorder) Close() {
	r.closeOnce.Do(func() {
		if r.sink != nil {
			r.sink.Close()
		}
	})
}

// FlushForTest 等待已投递的记录全部落盘（跨包测试的同步点；生产不需要）。
func (r *Recorder) FlushForTest(timeout time.Duration) bool { return r.flush(timeout) }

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

// ReloadPrices 从文件重新载入单价表（热更入口）。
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
// ★ 先写文件再换内存：反过来的话，写盘失败时进程里是新价、磁盘上是旧价，重启即"价格悄悄回滚"。
func (r *Recorder) SavePrices(t *PriceTable) error {
	if t == nil {
		return fmt.Errorf("llmjournal: 单价表为空")
	}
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
// ★ 用轮询而非 fsnotify：保持零第三方依赖；1 分钟粒度对"改个价格"够用。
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
				continue
			}
			if fi.ModTime().Equal(lastMod) {
				continue
			}
			lastMod = fi.ModTime()
			_ = r.ReloadPrices() // 失败时内部保留旧表 + 记 priceWarn
		}
	}
}

// ============================================================================
// 累计指标
// ============================================================================

// Stats 记账层累计指标快照。
type Stats struct {
	Calls            uint64 // 累计调用次数（含重试与失败）
	PromptTokens     uint64
	CompletionTokens uint64
	TotalTokens      uint64
	EstimatedCalls   uint64 // 走了本地估算的调用数（成本为估算口径）
	UnpricedCalls    uint64 // 缺单价配置的调用数（成本记 0，需补单价表）

	CostYuan          float64 // 累计成本（元）
	EstimatedCostYuan float64 // 其中「估算口径」部分（元），不可用于对账

	TokensByScenario map[string]uint64  // 分场景 token
	CallsByScenario  map[string]uint64  // 分场景调用次数
	CostByScenario   map[string]float64 // 分场景成本（元）

	JournalEnabled   bool   // 落盘是否真的在工作（关闭或降级均为 false）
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
