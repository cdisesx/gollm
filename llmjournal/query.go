// query.go —— 成本看板的数据层：扫日记文件 → 筛选 / 分页 / 聚合 / 导出 CSV。
//
// 需求（PRD §六 + FR-5/6/7）：
//
//	总览：今日 / 本周 / 本月成本 + 按场景 / 按模型分布
//	列表：时间 / 场景 / 模型 / prompt / completion / 成本 / 耗时 / 状态，可按条件筛选分页
//	导出：筛选结果 → CSV（供与百炼账单人工核对）
//
// 设计要点：
//
//	① **数据源就是 JSONL 日记本身**，不另建库/另建索引：日记已经是
//	   "每次调用一行、只增不改"的账本，再存一份聚合表就多了一处可能与
//	   原始记录不一致的地方 —— 看板最不能犯的错就是"数字对不上日记"。
//	② **按日期文件裁剪扫描范围**：`llm-YYYYMMDD.jsonl` 的命名本身带日期，
//	   查"本月"就只读本月那 31 个文件，不扫全量历史。
//	③ **行长度不设上限**：directing 单次输出可达 32k token（上百 KB 一行），
//	   bufio.Scanner 默认 64KB 上限会直接报 "token too long" 并让整页空白。
//	   这里用 bufio.Reader.ReadString('\n')，多长的行都能吃。
//	④ **不把全文塞给前端**：列表只回 RecordSummary（不含 messages/output），
//	   否则一页 20 条就能推几百 KB 文本到浏览器。
package llmjournal

import (
	"bufio"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// unmarshalRecord 解析一行日记。
//
// ★ 单独抽一层：后续 Record 若加字段（如 cost 系列），旧数据反序列化后
// 新字段为零值，序列化时再写回就"补 0"—— 所以看板只读不改，
// 任何"顺手修一下旧记录"的念头都要在这里被挡住（PRD §七：只增不改）。
func unmarshalRecord(line string, rec *Record) error {
	return json.Unmarshal([]byte(line), rec)
}

// ============================================================================
// 查询条件
// ============================================================================

// 分页上限（PRD §七 性能：单页 ≤ 100 条）。
const (
	DefaultPageSize = 20
	MaxPageSize     = 100
	// maxScanLines 单次查询最多解析的记录行数（防止误查全量历史把内存吃满）。
	//
	// ★ 触顶时**不做静默截断**：返回 Truncated=true，由前端明确提示
	//	"结果已按最近 N 条截断，请缩小时间范围" —— 静默截断会导致
	//	"成本合计偏小"，而对账场景下偏小比缺失更危险。
	maxScanLines = 200_000
)

// Filter 查询条件（零值 = 不限）。
type Filter struct {
	// From / To 日期区间（本地时区，含首含尾）。零值 = 不限。
	From time.Time
	To   time.Time
	// Scenario / Model / Status 精确匹配；空 = 不限。
	Scenario string
	Model    string
	Status   string
	// Kind 记录类型：llm / tts / image / video（空 = 不限）。
	//
	// ★ 匹配走 kindOf：历史记录没有 kind 字段，它的语义就是 llm。
	//	直接比字符串会让"只看 LLM"漏掉全部旧日志 —— 而这种漏是静默的。
	Kind string
	// Page 从 1 开始；PageSize ≤ 0 用 DefaultPageSize，> MaxPageSize 截到上限。
	Page     int
	PageSize int
}

// normalize 补齐分页默认值并做边界收敛。
func (f Filter) normalize() Filter {
	if f.Page <= 0 {
		f.Page = 1
	}
	if f.PageSize <= 0 {
		f.PageSize = DefaultPageSize
	}
	if f.PageSize > MaxPageSize {
		f.PageSize = MaxPageSize
	}
	return f
}

// active 是否有任何生效的筛选条件（CSV 文件名/提示用）。
func (f Filter) active() bool {
	return !f.From.IsZero() || !f.To.IsZero() ||
		f.Scenario != "" || f.Model != "" || f.Status != ""
}

// ============================================================================
// 结果类型
// ============================================================================

// RecordSummary 列表行（**不含**输入输出全文）。
type RecordSummary struct {
	TS       string `json:"ts"`
	CallID   uint64 `json:"call_id"`
	Attempt  int    `json:"attempt"`
	Scenario string `json:"scenario"`
	// Prompt 提示词版本指纹（空 = 未使用受管提示词）。
	// ★ 看板要回答「哪一版提示词烧钱」，列表不带上它就只能靠猜。
	Prompt string `json:"prompt,omitempty"`
	// Kind 记录类型：llm / tts（历史记录无该字段，一律按 llm）
	Kind    string `json:"kind,omitempty"`
	Session string `json:"session,omitempty"`
	Model   string `json:"model"` // 实际计价模型（resp 优先）
	// Chars 语音合成的输入字符数（仅 tts 有意义）
	Chars int    `json:"chars,omitempty"`
	Voice string `json:"voice,omitempty"`
	// Units/Unit 媒体生成数量与单位（图=张，视频=秒）；LLM/TTS 记录为空。
	Units        int     `json:"units,omitempty"`
	Unit         string  `json:"unit,omitempty"`
	PricePerUnit float64 `json:"price_per_unit,omitempty"`
	Resolution   string  `json:"resolution,omitempty"`
	BizID        string  `json:"biz_id,omitempty"`
	Status       string  `json:"status"`
	PromptTokens int     `json:"prompt_tokens"`
	// PromptCacheHitTokens 输入中命中缓存的 token 数（DeepSeek 才有；0 = 不区分）
	PromptCacheHitTokens int    `json:"prompt_cache_hit_tokens,omitempty"`
	CompletionTokens     int    `json:"completion_tokens"`
	TotalTokens          int    `json:"total_tokens"`
	UsageSource          string `json:"usage_source"`
	// PriceTier 本次计价档位：standard / offpeak（分时计价时才有意义）
	PriceTier  string  `json:"price_tier,omitempty"`
	CostYuan   float64 `json:"cost_yuan"`
	CostSource string  `json:"cost_source"`
	ElapsedMs  int64   `json:"elapsed_ms"`

	// Preview 人类可读摘要（≤120 字）：LLM 取最后一条用户输入，
	// 图/视频取提交的提示词，TTS 取待合成文本。
	//
	// ★ 列表**不**回全文（一页 20 条能推几百 KB），但只给"场景 + 模型 + 金额"，
	// 观测页的"扫一眼最近到底发了什么"就等于没有 —— 摘要正是这一页的主要用途。
	Preview string `json:"preview,omitempty"`
	// Images 本次请求里带的图片数量（多模态消息的 image_url 块 + 媒体参考图）。
	// ★ 单独给数量而不是把图塞进摘要：列表只需要提示"这条带图"，
	//	真看原图是点开详情（Find 读落盘记录，含完整 data URI）。
	Images int `json:"images,omitempty"`
}

// ListResult 分页列表结果。
type ListResult struct {
	Items     []RecordSummary `json:"items"`
	Total     int             `json:"total"`
	Page      int             `json:"page"`
	PageSize  int             `json:"page_size"`
	Truncated bool            `json:"truncated"` // 扫描触顶（结果只覆盖最近 N 条）
}

// Period 一段区间的聚合值。
type Period struct {
	Calls            int `json:"calls"`
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
	// Chars 语音合成输入字符数（与 token 不可相加，单独展示）
	Chars             int     `json:"chars"`
	CostYuan          float64 `json:"cost_yuan"`
	EstimatedCostYuan float64 `json:"estimated_cost_yuan"` // 其中估算口径部分（不可对账）
	UnpricedCalls     int     `json:"unpriced_calls"`
	// RecomputedCalls 本区间内"落盘时没算出钱、读取时按当前单价补算"的条数。
	// ★ 单独计数而不是悄悄算进去：补算金额会随单价变，用户需要知道哪些是补的。
	RecomputedCalls int `json:"recomputed_calls"`
}

// Bucket 一维聚合桶（场景 / 模型）。
type Bucket struct {
	Key string `json:"key"`
	Period
}

// Overview 成本看板总览。
type Overview struct {
	Today Period `json:"today"`
	Week  Period `json:"week"`
	Month Period `json:"month"`

	// Range 当前选中区间的聚合（与 ByScenario / ByModel 口径一致）。
	Range    Period `json:"range"`
	RangeKey string `json:"range_key"` // today / week / month / all
	From     string `json:"from"`      // 选中区间起（YYYY-MM-DD）
	To       string `json:"to"`        // 选中区间止（YYYY-MM-DD）

	ByScenario []Bucket `json:"by_scenario"`
	ByModel    []Bucket `json:"by_model"`
	// ByPrompt 按提示词版本指纹聚合（不含未使用受管提示词的调用）。
	// ★ 场景回答「哪个功能花钱」，提示词版本回答「哪一版提示词花钱」——
	//	后者是改提示词时唯一能拿到的成本反馈。
	ByPrompt []Bucket `json:"by_prompt"`

	// Truncated 扫描触顶（区间内记录过多，聚合只覆盖最近 maxScanLines 条）。
	Truncated bool `json:"truncated"`
	// Scanned 实际解析的记录条数（排障用：与日记行数对得上才说明没漏读）
	Scanned int `json:"scanned"`
}

// ============================================================================
// 时间区间
// ============================================================================

// dateLayout 日记文件与区间用的日期格式。
const dateLayout = "2006-01-02"

// dayStart 当天零点（本地时区）。
func dayStart(t time.Time) time.Time {
	y, m, d := t.Date()
	return time.Date(y, m, d, 0, 0, 0, 0, t.Location())
}

// endOfDay 当天最后一刻（本地时区）。
//
// ★ 筛选用它而不是 dayStart：To 的语义是「含这一整天」（文档与调用方都这么理解），
// 用 dayStart 做上界会把 To 当天 00:00 之后的记录全部排除 ——
// 表现为「选今天却一条都没有」，而且不报错。
func endOfDay(t time.Time) time.Time {
	y, m, d := t.Date()
	return time.Date(y, m, d, 23, 59, 59, int(time.Second)-1, t.Location())
}

// weekStart 本周一零点（ISO 周，周一为首日）。
//
// ★ 为什么不用"今天减 6 天"：那样"本周成本"会随查询时刻滑动，
// 周一早上看到的"本周"里混着上周的钱，和"周报"口径对不上。
func weekStart(t time.Time) time.Time {
	d := dayStart(t)
	// Go 的 Weekday 从 Sunday=0 开始；转成"距本周一的天数"
	off := (int(d.Weekday()) + 6) % 7
	return d.AddDate(0, 0, -off)
}

// monthStart 本月一号零点。
func monthStart(t time.Time) time.Time {
	y, m, _ := t.Date()
	return time.Date(y, m, 1, 0, 0, 0, 0, t.Location())
}

// resolveRange 把 rangeKey 解析成 [from, to] 日期（含首含尾）。
//
//	"today" / "week" / "month" / "all"（all = 不限下界，上界到今天）
func resolveRange(key string, now time.Time) (from, to time.Time, norm string) {
	today := dayStart(now)
	switch strings.ToLower(strings.TrimSpace(key)) {
	case "today":
		return today, today, "today"
	case "week":
		return weekStart(now), today, "week"
	case "month":
		return monthStart(now), today, "month"
	case "", "all":
		return time.Time{}, today, "all"
	default:
		// 无法识别的取值 → 按月度口径（与看板默认一致），不静默变成全量
		return monthStart(now), today, "month"
	}
}

// ============================================================================
// 文件枚举与扫描
// ============================================================================

// dateOf 取记录的日期（本地时区）；解析失败返回零值。
func dateOf(ts string) (time.Time, bool) {
	if ts == "" {
		return time.Time{}, false
	}
	t, err := time.Parse(time.RFC3339, ts)
	if err != nil {
		// 兼容手写的无时区格式（历史数据 / 手工补录）
		if t2, err2 := time.Parse("2006-01-02T15:04:05", ts); err2 == nil {
			return t2, true
		}
		return time.Time{}, false
	}
	return t, true
}

// listLogFiles 列出目录下 [from, to] 内的日记文件（按日期升序）。
//
// from 为零值 = 不限下界。
func (r *Recorder) listLogFiles(from, to time.Time) []string {
	if r.dir == "" {
		return nil
	}
	ents, err := os.ReadDir(r.dir)
	if err != nil {
		return nil
	}
	type entry struct {
		date time.Time
		path string
	}
	var keep []entry
	for _, e := range ents {
		if e.IsDir() || !strings.HasPrefix(e.Name(), fileNamePrefix) || !strings.HasSuffix(e.Name(), fileNameSuffix) {
			continue
		}
		raw := strings.TrimSuffix(strings.TrimPrefix(e.Name(), fileNamePrefix), fileNameSuffix)
		d, perr := time.ParseInLocation(compactDateLayout, raw, time.Local)
		if perr != nil {
			continue // 不是本包的命名规则 → 不碰
		}
		if !to.IsZero() && d.After(dayStart(to)) {
			continue
		}
		if !from.IsZero() && d.Before(dayStart(from)) {
			continue
		}
		keep = append(keep, entry{date: d, path: filepath.Join(r.dir, e.Name())})
	}
	sort.Slice(keep, func(i, j int) bool { return keep[i].date.Before(keep[j].date) })
	out := make([]string, 0, len(keep))
	for _, k := range keep {
		out = append(out, k.path)
	}
	return out
}

// scanFile 逐行解析一个日记文件，对每行调用 fn。
//
// ★ 返回 (行数, 是否触顶, 错误)。解析失败**跳过该行并计数**而不是整体报错：
// 半行（进程被强杀时最后一行）是已知可能，为它让整个看板打不开不值得，
// 但跳过必须留痕（返回 badLines），否则"总数比日记少"会找不到原因。
func scanFile(path string, startLine int, fn func(rec Record)) (lines int, badLines int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()

	br := bufio.NewReaderSize(f, 64*1024)
	for {
		if startLine+lines >= maxScanLines {
			return lines, badLines, errScanLimit
		}
		line, rerr := br.ReadString('\n')
		if len(line) > 0 {
			trimmed := strings.TrimSpace(line)
			if trimmed != "" {
				lines++
				var rec Record
				if uerr := unmarshalRecord(trimmed, &rec); uerr != nil {
					badLines++ // 半行 / 损坏行：跳过但计数
				} else {
					fn(rec)
				}
			}
		}
		if rerr != nil {
			if rerr == io.EOF {
				return lines, badLines, nil
			}
			return lines, badLines, rerr
		}
	}
}

// errScanLimit 扫描触顶哨兵（区分"正常读完"与"被上限截断"）。
var errScanLimit = fmt.Errorf("llmjournal: 扫描达到上限 %d 行", maxScanLines)

// effectiveCost 返回**看板上应当显示**的成本与口径。
//
// 规则（顺序即优先级）：
//
//	① 已经算出过金额（billed / estimated / counted）→ 原样返回，绝不重算。
//	   —— 这是「改价不改历史」的落点：单价怎么调，已记的账都不动。
//	② 明确无内容（cost_source=none 且无 token / 无字符）→ 0 / none。
//	③ 其余（unpriced：写入时没配单价；或旧日志：根本没有 cost 字段）
//	   → 用**当前**单价表，按记录自身的 tokens / 字符 / 时刻临时补算，
//	     口径标 recomputed。
//
// ★ 为什么补算 ③ 是对的：那些记录当时因为"单价表还没填"而记成 0，
//
//	它们不是"花了 0 元"，而是"当时没记"。永久显示 0 会让历史月份的
//	成本凭空少一块，而用户刚补好单价却发现旧账不变，只会以为功能坏了。
func (r *Recorder) effectiveCost(rec Record, at time.Time) (float64, string, string) {
	switch rec.CostSource {
	case CostSourceBilled, CostSourceEstimated, CostSourceCounted:
		return rec.CostYuan, rec.CostSource, rec.PriceTier
	case CostSourceNone:
		return 0, CostSourceNone, ""
	}
	// 无任何可计内容（如纯失败且无输入）→ 不是"缺配置"
	if rec.PromptTokens == 0 && rec.CompletionTokens == 0 && rec.Chars == 0 {
		return 0, CostSourceNone, ""
	}
	t := r.prices.Load()
	if t == nil {
		return 0, costSourceOrUnpriced(rec.CostSource), ""
	}

	// TTS：按输入字符补算（不分时段）
	if rec.Kind == KindTTS {
		if cost, _, ok := t.TTSCost(rec.ModelReq, rec.Chars); ok {
			return cost, CostSourceRecomputed, ""
		}
		return 0, CostSourceUnpriced, ""
	}
	// LLM：resp 名优先、req 名兜底（与写入时同一套回退逻辑）
	for _, cand := range distinctModels(rec.ModelResp, rec.ModelReq) {
		if cost, tier, ok := t.CostAt(cand, rec.PromptTokens, rec.PromptCacheHitTokens,
			rec.CompletionTokens, at); ok {
			// 档位一起带出来：补算的记录同样要显示「谷」，
			// 否则「夜里这条为什么便宜一半」在页面上无从解释。
			return cost, CostSourceRecomputed, tier
		}
	}
	return 0, CostSourceUnpriced, ""
}

// costSourceOrUnpriced 旧记录可能没有 cost_source（空串）→ 统一归到 unpriced 展示。
func costSourceOrUnpriced(s string) string {
	if s == "" {
		return CostSourceUnpriced
	}
	return s
}

// kindOf 记录类型（空串 = 历史 LLM 记录）。
func kindOf(rec Record) string {
	if rec.Kind == "" {
		return KindLLM
	}
	return rec.Kind
}

// summaryOf 从完整记录抽取列表行（含成本补算）。
func (r *Recorder) summaryOf(rec Record, at time.Time) RecordSummary {
	effCost, effSource, effTier := r.effectiveCost(rec, at)
	model := rec.ModelResp
	if model == "" {
		model = rec.ModelReq
	}
	return RecordSummary{
		TS:                   rec.TS,
		CallID:               rec.CallID,
		Attempt:              rec.Attempt,
		Scenario:             rec.Scenario,
		Prompt:               rec.Prompt,
		Kind:                 kindOf(rec),
		Session:              rec.Session,
		Chars:                rec.Chars,
		Voice:                rec.Voice,
		Units:                rec.Units,
		Unit:                 rec.Unit,
		PricePerUnit:         rec.PricePerUnit,
		Resolution:           rec.Resolution,
		BizID:                rec.BizID,
		Model:                model,
		Status:               rec.Status,
		PromptTokens:         rec.PromptTokens,
		PromptCacheHitTokens: rec.PromptCacheHitTokens,
		CompletionTokens:     rec.CompletionTokens,
		TotalTokens:          rec.TotalTokens,
		UsageSource:          rec.UsageSource,
		PriceTier:            effTier,
		CostYuan:             effCost,
		CostSource:           effSource,
		ElapsedMs:            rec.ElapsedMs,
		Preview:              previewOf(rec),
		Images:               imageCountOf(rec),
	}
}

// previewOf 列表摘要（见 RecordSummary.Preview）。
func previewOf(rec Record) string {
	switch {
	case rec.RequestText != "":
		return firstRunes(rec.RequestText, previewRunes)
	case rec.RequestPrompt != "":
		return firstRunes(rec.RequestPrompt, previewRunes)
	}
	// LLM：取**最后一条**用户消息 —— 多轮里最后一条才是"这次到底问什么"，
	// 取第一条会把所有 few-shot 示例的同一句话重复显示几十遍。
	for i := len(rec.Messages) - 1; i >= 0; i-- {
		m := rec.Messages[i]
		if m.Role != "user" {
			continue
		}
		if strings.TrimSpace(m.Content) != "" {
			return firstRunes(m.Content, previewRunes)
		}
		var parts []string
		for _, p := range m.Parts {
			if p.Type == "text" && strings.TrimSpace(p.Text) != "" {
				parts = append(parts, p.Text)
			}
		}
		if len(parts) > 0 {
			return firstRunes(strings.Join(parts, " "), previewRunes)
		}
	}
	return ""
}

// imageCountOf 请求里的图片数量（多模态消息 + 媒体参考图）。
func imageCountOf(rec Record) int {
	n := len(rec.RequestRefs)
	for _, m := range rec.Messages {
		for _, p := range m.Parts {
			if p.Type == "image_url" {
				n++
			}
		}
	}
	return n
}

// previewRunes 摘要长度上限。120 字够看清"这条在干什么"，又不至于把
// 一页 20 行的列表撑成文章。
const previewRunes = 120

// firstRunes 截断到 n 个字符（按 rune，中文不会切出半个字）。
func firstRunes(s string, n int) string {
	// 摘要是一行文本：换行压成空格，否则列表行高会被提示词里的排版撑爆。
	s = strings.Join(strings.Fields(s), " ")
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "…"
}

// match 记录是否满足筛选条件。
func (f Filter) match(rec Record, d time.Time) bool {
	if !f.From.IsZero() && d.Before(dayStart(f.From)) {
		return false
	}
	if !f.To.IsZero() && d.After(endOfDay(f.To)) {
		return false
	}
	if f.Scenario != "" && rec.Scenario != f.Scenario {
		return false
	}
	if f.Model != "" && rec.ModelReq != f.Model && rec.ModelResp != f.Model {
		return false
	}
	if f.Status != "" && rec.Status != f.Status {
		return false
	}
	if f.Kind != "" && kindOf(rec) != f.Kind {
		return false
	}
	return true
}

// ============================================================================
// 功能一：历史列表（分页 + 筛选）
// ============================================================================

// List 按条件分页查询历史记录（**按调用开始时刻倒序**：最近一次在最上面）。
//
// ★ 为什么不能直接依赖"文件内追加顺序"：
//
//	日记是按**调用结束**顺序 append 的，而 ts 记的是**调用开始**时刻。
//	并发场景（本项目任务本就是异步并行的）里，10:00 发起、10:30 完成的调用
//	会排在 10:05 发起、10:06 完成的调用之后 —— 直接倒着读文件，
//	"最新在前"就是错的，而页面看起来毫无异常。
//	⇒ 先收集命中的摘要，再按 ts 显式排序，最后分页。
//
// 内存：只收集摘要（不含输入输出全文），单条约 200B；扫描上限 20 万条，
// 最坏约几十 MB，对一个内部看板可以接受。
func (r *Recorder) List(f Filter) (ListResult, error) {
	f = f.normalize()
	res := ListResult{Page: f.Page, PageSize: f.PageSize, Items: []RecordSummary{}}

	type hit struct {
		at  time.Time
		sum RecordSummary
	}
	var matched []hit

	files := r.listLogFiles(f.From, f.To)
	for _, path := range files {
		recs, truncated, err := readFileRecords(path)
		if err != nil {
			return res, err
		}
		if truncated {
			res.Truncated = true
		}
		for _, rec := range recs {
			d, ok := dateOf(rec.TS)
			if !ok || !f.match(rec, d) {
				continue
			}
			matched = append(matched, hit{at: d, sum: r.summaryOf(rec, d)})
		}
	}

	sort.Slice(matched, func(i, j int) bool { return matched[i].at.After(matched[j].at) })
	res.Total = len(matched)

	start := (f.Page - 1) * f.PageSize
	if start >= len(matched) {
		return res, nil
	}
	end := start + f.PageSize
	if end > len(matched) {
		end = len(matched)
	}
	res.Items = make([]RecordSummary, 0, end-start)
	for _, h := range matched[start:end] {
		res.Items = append(res.Items, h.sum)
	}
	return res, nil
}

// readFileRecords 读一个文件的所有记录（保持文件内顺序）。
func readFileRecords(path string) ([]Record, bool, error) {
	var recs []Record
	_, _, err := scanFile(path, 0, func(rec Record) { recs = append(recs, rec) })
	if err != nil && err != errScanLimit {
		return recs, false, err
	}
	// ★ 触顶说明该文件当天就超过 20 万行：保留全部已读（已按全局上限截断），
	//	由上层置 Truncated 提示"请缩小时间范围"，不静默假装数据完整。
	return recs, err == errScanLimit, nil
}

// ============================================================================
// 功能二：总览与分布
// ============================================================================

// Overview 统计今日 / 本周 / 本月成本与选中区间的分布。
//
// rangeKey 见 resolveRange；now 可注入（测试需要固定"今天"）。
func (r *Recorder) Overview(now time.Time, rangeKey string) (Overview, error) {
	var ov Overview
	today := dayStart(now)
	wStart := weekStart(now)
	mStart := monthStart(now)
	rFrom, rTo, norm := resolveRange(rangeKey, now)
	ov.RangeKey = norm

	// 扫描下界 = 今日/本周/本月/选中区间 四者最早的起点。
	//
	// ★ rangeKey=all（rFrom 为零值）时必须**放开下界**：否则"全部"只会从
	// 本月 1 号开始扫，"上个月的钱"永远看不见 —— 这种"看起来查全部、
	// 实际只查本月"的错，页面上完全没有迹象。
	scanFrom := mStart
	if wStart.Before(scanFrom) {
		scanFrom = wStart
	}
	if rFrom.IsZero() {
		scanFrom = time.Time{}
	} else if rFrom.Before(scanFrom) {
		scanFrom = rFrom
	}

	files := r.listLogFiles(scanFrom, today)
	byScen := map[string]*Period{}
	byModel := map[string]*Period{}
	byPrompt := map[string]*Period{}

	addPeriod := func(p *Period, rec Record, at time.Time) {
		p.Calls++
		p.PromptTokens += rec.PromptTokens
		p.CompletionTokens += rec.CompletionTokens
		p.TotalTokens += rec.TotalTokens
		p.Chars += rec.Chars
		cost, src, _ := r.effectiveCost(rec, at)
		p.CostYuan += cost
		switch src {
		case CostSourceEstimated:
			p.EstimatedCostYuan += cost
		case CostSourceUnpriced:
			p.UnpricedCalls++
		case CostSourceRecomputed:
			p.RecomputedCalls++
		}
	}

	for _, path := range files {
		lines, _, err := scanFile(path, ov.Scanned, func(rec Record) {
			d, ok := dateOf(rec.TS)
			if !ok {
				return
			}
			day := dayStart(d)
			// 今日 / 本周 / 本月（互不排斥，各算各的）
			if day.Equal(today) {
				addPeriod(&ov.Today, rec, d)
			}
			if !day.Before(wStart) && !day.After(today) {
				addPeriod(&ov.Week, rec, d)
			}
			if !day.Before(mStart) && !day.After(today) {
				addPeriod(&ov.Month, rec, d)
			}
			// 选中区间（"all" 时下界不限）
			if (rFrom.IsZero() || !day.Before(rFrom)) && !day.After(rTo) {
				addPeriod(&ov.Range, rec, d)
				model := rec.ModelResp
				if model == "" {
					model = rec.ModelReq
				}
				if model == "" {
					model = "unknown"
				}
				incBucket(byScen, rec.Scenario, rec, d, r)
				incBucket(byModel, model, rec, d, r)
				if rec.Prompt != "" {
					incBucket(byPrompt, rec.Prompt, rec, d, r)
				}
			}
		})
		ov.Scanned += lines
		if err != nil && err != errScanLimit {
			return ov, fmt.Errorf("llmjournal: 读日记 %s 失败: %w", filepath.Base(path), err)
		}
		if err == errScanLimit {
			ov.Truncated = true
			break
		}
	}

	ov.From, ov.To = rFrom.Format(dateLayout), rTo.Format(dateLayout)
	if rFrom.IsZero() {
		ov.From = ""
	}
	ov.ByScenario = sortBuckets(byScen)
	ov.ByModel = sortBuckets(byModel)
	ov.ByPrompt = sortBuckets(byPrompt)
	return ov, nil
}

// incBucket 累加一个分布桶（成本同样走补算）。
func incBucket(m map[string]*Period, key string, rec Record, at time.Time, r *Recorder) {
	if key == "" {
		key = ScenarioUnknown
	}
	p := m[key]
	if p == nil {
		p = &Period{}
		m[key] = p
	}
	p.Calls++
	p.PromptTokens += rec.PromptTokens
	p.CompletionTokens += rec.CompletionTokens
	p.TotalTokens += rec.TotalTokens
	p.Chars += rec.Chars
	cost, src, _ := r.effectiveCost(rec, at)
	p.CostYuan += cost
	switch src {
	case CostSourceEstimated:
		p.EstimatedCostYuan += cost
	case CostSourceUnpriced:
		p.UnpricedCalls++
	case CostSourceRecomputed:
		p.RecomputedCalls++
	}
}

// sortBuckets map → 切片，按成本降序（成本相同按调用数、再按键名），
// 让"最烧钱的功能"永远排第一。
func sortBuckets(m map[string]*Period) []Bucket {
	out := make([]Bucket, 0, len(m))
	for k, v := range m {
		out = append(out, Bucket{Key: k, Period: *v})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].CostYuan != out[j].CostYuan {
			return out[i].CostYuan > out[j].CostYuan
		}
		if out[i].Calls != out[j].Calls {
			return out[i].Calls > out[j].Calls
		}
		return out[i].Key < out[j].Key
	})
	return out
}

// ============================================================================
// 功能二之二：逐日趋势（折线/柱状图的数据源）
// ============================================================================

// Daily 按自然日聚合成本（趋势图用），日期升序。
//
// ★ 为什么单独开一个方法，而不是让调用方按天循环调 Overview：
//
//	Overview 的「今日 / 本周 / 本月」是三个固定窗口，表达不了「最近 14 天走势」；
//	而用 Overview 逐天取「今日」，每次都要从月初重扫一遍文件 ——
//	14 天 × 31 个文件 = 434 次读盘，天数越多越像自罚。
//	这里只扫一遍区间内的文件，按记录自身的日期分桶。
//
// from 零值 = 不限下界（配合 Overview rangeKey=all）。truncated 语义与 Overview 一致。
func (r *Recorder) Daily(from, to time.Time) (buckets []Bucket, truncated bool, err error) {
	byDay := map[string]*Period{}
	files := r.listLogFiles(from, to)
	for _, path := range files {
		_, _, serr := scanFile(path, 0, func(rec Record) {
			d, ok := dateOf(rec.TS)
			if !ok {
				return
			}
			day := dayStart(d)
			if !from.IsZero() && day.Before(dayStart(from)) {
				return
			}
			if !to.IsZero() && day.After(dayStart(to)) {
				return
			}
			incBucket(byDay, day.Format(dateLayout), rec, d, r)
		})
		if serr != nil && serr != errScanLimit {
			return nil, truncated, fmt.Errorf("llmjournal: 读日记 %s 失败: %w", filepath.Base(path), serr)
		}
		if serr == errScanLimit {
			truncated = true
			break
		}
	}
	return sortBucketsAsc(byDay), truncated, nil
}

// sortBucketsAsc map → 切片，按键（日期）升序。
//
// ★ 趋势图必须按时间排：sortBuckets 按金额降序，直接拿来画图会把
// 时间轴画成锯齿，看起来像业务量剧烈波动。
func sortBucketsAsc(m map[string]*Period) []Bucket {
	out := make([]Bucket, 0, len(m))
	for k, v := range m {
		out = append(out, Bucket{Key: k, Period: *v})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Key < out[j].Key })
	return out
}

// ============================================================================
// 功能三：导出 CSV（对账用）
// ============================================================================

// csvHeader 导出列（与列表一致 + 单价快照，便于逐条复算）。
var csvHeader = []string{
	"时间", "call_id", "尝试", "场景", "类型", "会话/项目", "请求模型", "实际模型", "状态",
	"prompt_tokens", "completion_tokens", "total_tokens", "usage_source",
	"缓存命中tokens", "字符数",
	"成本(元)", "成本口径", "计价档位",
	"输入单价(元/千tok)", "输出单价(元/千tok)", "缓存命中单价(元/千tok)",
	"字符单价(元/千字符)", "耗时(ms)",
}

// ExportCSV 把筛选结果写成 CSV（最多 maxExportRows 行，按时间倒序）。
//
// ★ 写 UTF-8 BOM：Excel（尤其中文 Windows 版）不加 BOM 会把中文表头读成乱码，
// 而这张表的唯一用途就是拿去和别人对账 —— 打开是乱码等于没导出。
func (r *Recorder) ExportCSV(w io.Writer, f Filter) (int, error) {
	f2 := f
	f2.Page, f2.PageSize = 1, maxExportRows
	rows, err := r.exportRows(f2)
	if err != nil {
		return 0, err
	}

	if _, err := io.WriteString(w, "\ufeff"); err != nil {
		return 0, err
	}
	cw := csv.NewWriter(w)
	if err := cw.Write(csvHeader); err != nil {
		return 0, err
	}
	for _, row := range rows {
		if err := cw.Write(row); err != nil {
			return 0, err
		}
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		return 0, err
	}
	return len(rows), nil
}

// maxExportRows 单次导出上限（防止一次点导出把整年数据拉进内存）。
const maxExportRows = 50_000

// exportRows 生成 CSV 行（按调用时刻倒序，与列表同口径）。
//
// 含单价快照，保证导出文件能逐条复算金额（对账的唯一依据）。
func (r *Recorder) exportRows(f Filter) ([][]string, error) {
	type row struct {
		at   time.Time
		cols []string
	}
	var rows []row

	files := r.listLogFiles(f.From, f.To)
	for _, path := range files {
		if len(rows) >= maxExportRows {
			break
		}
		recs, _, err := readFileRecords(path)
		if err != nil {
			return nil, err
		}
		for _, rec := range recs {
			d, ok := dateOf(rec.TS)
			if !ok || !f.match(rec, d) {
				continue
			}
			model := rec.ModelResp
			if model == "" {
				model = rec.ModelReq
			}
			cost, costSrc, costTier := r.effectiveCost(rec, d)
			rows = append(rows, row{at: d, cols: []string{
				rec.TS,
				strconv.FormatUint(rec.CallID, 10),
				strconv.Itoa(rec.Attempt),
				rec.Scenario,
				kindOf(rec),
				rec.Session,
				rec.ModelReq,
				model,
				rec.Status,
				strconv.Itoa(rec.PromptTokens),
				strconv.Itoa(rec.CompletionTokens),
				strconv.Itoa(rec.TotalTokens),
				rec.UsageSource,
				strconv.Itoa(rec.PromptCacheHitTokens),
				strconv.Itoa(rec.Chars),
				strconv.FormatFloat(cost, 'f', 6, 64),
				costSrc,
				costTier,
				strconv.FormatFloat(rec.PriceInPerKTok, 'f', 6, 64),
				strconv.FormatFloat(rec.PriceOutPerKTok, 'f', 6, 64),
				strconv.FormatFloat(rec.PriceCachePerKTok, 'f', 6, 64),
				strconv.FormatFloat(rec.PriceCharPerK, 'f', 6, 64),
				strconv.FormatInt(rec.ElapsedMs, 10),
			}})
		}
	}

	sort.Slice(rows, func(i, j int) bool { return rows[i].at.After(rows[j].at) })
	if len(rows) > maxExportRows {
		rows = rows[:maxExportRows]
	}
	out := make([][]string, 0, len(rows))
	for _, rw := range rows {
		out = append(out, rw.cols)
	}
	return out, nil
}

// Find 按 call_id（可带 ts）读取**完整记录**（含原始 data URI，用于查看发给模型的图片）。
//
// ★ 为什么必须带 ts 或取最后一条：call_id 是**进程内自增**，进程重启后从 1 重来，
// 同一个 ID 在历史日志里会重复出现。早期实现返回"第一条匹配"，于是重启后点详情
// 会读到上一次运行的旧记录（表现为"提示词/参数全空"，而列表却有内容）。
//
// 规则：
//   - ts 非空 → 精确匹配 (call_id, ts)，返回该条；
//   - ts 为空 → 遍历全部文件，保留**最后一条**匹配（即最新进程/最新写入）。
func (r *Recorder) Find(callID uint64, ts string) (Record, bool) {
	now := r.now()
	files := r.listLogFiles(now.AddDate(0, 0, -3), now)
	var found Record
	ok := false
	for _, path := range files {
		_, _, err := scanFile(path, 0, func(rec Record) {
			if rec.CallID != callID {
				return
			}
			if ts != "" {
				if rec.TS == ts {
					found = rec
					ok = true
				}
				return
			}
			found = rec
			ok = true
		})
		if err != nil && err != errScanLimit {
			continue
		}
		if ok && ts != "" {
			return found, true
		}
	}
	return found, ok
}
