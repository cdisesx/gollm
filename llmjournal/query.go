// query.go —— 成本看板的数据层：扫日记文件 → 筛选 / 分页 / 聚合 / 导出 CSV。
//
// 设计要点：
//
//	① 数据源就是 JSONL 日记本身，不另建库/索引：日记已经是"每次调用一行、只增不改"
//	   的账本，再存一份聚合表就多了一处可能与原始记录不一致的地方。
//	② 按日期文件裁剪扫描范围：llm-YYYYMMDD.jsonl 的命名本身带日期。
//	③ 行长度不设上限：用 bufio.Reader.ReadString('\n')，多长的行都能吃。
//	④ 不把全文塞给前端：列表只回 RecordSummary（不含 messages/output）。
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

// unmarshalRecord 解析一行日记。看板只读不改（日记只增不改）。
func unmarshalRecord(line string, rec *Record) error {
	return json.Unmarshal([]byte(line), rec)
}

// ============================================================================
// 查询条件
// ============================================================================

const (
	DefaultPageSize = 20
	MaxPageSize     = 100
	// maxScanLines 单次查询最多解析的记录行数。触顶时返回 Truncated=true，
	// 由前端提示"结果已按最近 N 条截断"，不静默截断（静默截断会让成本合计偏小）。
	maxScanLines = 200_000
)

// Filter 查询条件（零值 = 不限）。
type Filter struct {
	From time.Time // 日期区间（本地时区，含首含尾）。零值 = 不限
	To   time.Time
	// Scenario / Model / Status 精确匹配；空 = 不限。
	Scenario string
	Model    string
	Status   string
	// Page 从 1 开始；PageSize ≤ 0 用 DefaultPageSize，> MaxPageSize 截到上限。
	Page     int
	PageSize int
}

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

// ============================================================================
// 结果类型
// ============================================================================

// RecordSummary 列表行（不含输入输出全文）。
type RecordSummary struct {
	TS       string `json:"ts"`
	CallID   uint64 `json:"call_id"`
	Attempt  int    `json:"attempt"`
	Scenario string `json:"scenario"`
	Session  string `json:"session,omitempty"`
	Model    string `json:"model"` // 实际计价模型（resp 优先）

	Status               string  `json:"status"`
	PromptTokens         int     `json:"prompt_tokens"`
	PromptCacheHitTokens int     `json:"prompt_cache_hit_tokens,omitempty"`
	CompletionTokens     int     `json:"completion_tokens"`
	TotalTokens          int     `json:"total_tokens"`
	UsageSource          string  `json:"usage_source"`
	PriceTier            string  `json:"price_tier,omitempty"`
	CostYuan             float64 `json:"cost_yuan"`
	CostSource           string  `json:"cost_source"`
	ElapsedMs            int64   `json:"elapsed_ms"`
}

// ListResult 分页列表结果。
type ListResult struct {
	Items     []RecordSummary `json:"items"`
	Total     int             `json:"total"`
	Page      int             `json:"page"`
	PageSize  int             `json:"page_size"`
	Truncated bool            `json:"truncated"` // 扫描触顶
}

// Period 一段区间的聚合值。
type Period struct {
	Calls            int `json:"calls"`
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`

	CostYuan          float64 `json:"cost_yuan"`
	EstimatedCostYuan float64 `json:"estimated_cost_yuan"` // 其中估算口径部分（不可对账）
	UnpricedCalls     int     `json:"unpriced_calls"`
	RecomputedCalls   int     `json:"recomputed_calls"` // 读取时按当前单价补算的条数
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

	Range    Period `json:"range"`
	RangeKey string `json:"range_key"` // today / week / month / all
	From     string `json:"from"`
	To       string `json:"to"`

	ByScenario []Bucket `json:"by_scenario"`
	ByModel    []Bucket `json:"by_model"`

	Truncated bool `json:"truncated"`
	Scanned   int  `json:"scanned"`
}

// ============================================================================
// 时间区间
// ============================================================================

const dateLayout = "2006-01-02"

func dayStart(t time.Time) time.Time {
	y, m, d := t.Date()
	return time.Date(y, m, d, 0, 0, 0, 0, t.Location())
}

func weekStart(t time.Time) time.Time {
	d := dayStart(t)
	off := (int(d.Weekday()) + 6) % 7 // 转成"距本周一的天数"
	return d.AddDate(0, 0, -off)
}

func monthStart(t time.Time) time.Time {
	y, m, _ := t.Date()
	return time.Date(y, m, 1, 0, 0, 0, 0, t.Location())
}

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
		return monthStart(now), today, "month"
	}
}

// ============================================================================
// 文件枚举与扫描
// ============================================================================

func dateOf(ts string) (time.Time, bool) {
	if ts == "" {
		return time.Time{}, false
	}
	t, err := time.Parse(time.RFC3339, ts)
	if err != nil {
		if t2, err2 := time.Parse("2006-01-02T15:04:05", ts); err2 == nil {
			return t2, true
		}
		return time.Time{}, false
	}
	return t, true
}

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
			continue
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
// 解析失败跳过该行并计数（半行是进程被强杀时已知可能），但不整体报错。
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
					badLines++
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

var errScanLimit = fmt.Errorf("llmjournal: 扫描达到上限 %d 行", maxScanLines)

// effectiveCost 返回看板上应当显示的成本与口径。
// ① 已算出金额（billed/estimated）→ 原样返回，绝不重算。
// ② 无内容（none 且无 token）→ 0/none。
// ③ 其余（unpriced / 旧日志无 cost 字段）→ 用当前单价表临时补算，标 recomputed。
func (r *Recorder) effectiveCost(rec Record, at time.Time) (float64, string, string) {
	switch rec.CostSource {
	case CostSourceBilled, CostSourceEstimated:
		return rec.CostYuan, rec.CostSource, rec.PriceTier
	case CostSourceNone:
		return 0, CostSourceNone, ""
	}
	if rec.PromptTokens == 0 && rec.CompletionTokens == 0 {
		return 0, CostSourceNone, ""
	}
	t := r.prices.Load()
	if t == nil {
		return 0, costSourceOrUnpriced(rec.CostSource), ""
	}
	for _, cand := range distinctModels(rec.ModelResp, rec.ModelReq) {
		if cost, tier, ok := t.CostAt(cand, rec.PromptTokens, rec.PromptCacheHitTokens,
			rec.CompletionTokens, at); ok {
			return cost, CostSourceRecomputed, tier
		}
	}
	return 0, CostSourceUnpriced, ""
}

func costSourceOrUnpriced(s string) string {
	if s == "" {
		return CostSourceUnpriced
	}
	return s
}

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
		Session:              rec.Session,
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
	}
}

func (f Filter) match(rec Record, d time.Time) bool {
	if !f.From.IsZero() && d.Before(dayStart(f.From)) {
		return false
	}
	if !f.To.IsZero() && d.After(dayStart(f.To)) {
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
	return true
}

// ============================================================================
// 功能一：历史列表（分页 + 筛选）
// ============================================================================

// List 按条件分页查询历史记录（按调用开始时刻倒序）。
//
// ★ 不直接依赖文件内追加顺序：日记按调用结束顺序 append，而 ts 记调用开始时刻，
// 并发场景下追加顺序≠时间顺序，需显式排序。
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

func readFileRecords(path string) ([]Record, bool, error) {
	var recs []Record
	_, _, err := scanFile(path, 0, func(rec Record) { recs = append(recs, rec) })
	if err != nil && err != errScanLimit {
		return recs, false, err
	}
	return recs, err == errScanLimit, nil
}

// ============================================================================
// 功能二：总览与分布
// ============================================================================

// Overview 统计今日 / 本周 / 本月成本与选中区间的分布。
func (r *Recorder) Overview(now time.Time, rangeKey string) (Overview, error) {
	var ov Overview
	today := dayStart(now)
	wStart := weekStart(now)
	mStart := monthStart(now)
	rFrom, rTo, norm := resolveRange(rangeKey, now)
	ov.RangeKey = norm

	scanFrom := mStart
	if wStart.Before(scanFrom) {
		scanFrom = wStart
	}
	if rFrom.IsZero() {
		scanFrom = time.Time{} // rangeKey=all 必须放开下界
	} else if rFrom.Before(scanFrom) {
		scanFrom = rFrom
	}

	files := r.listLogFiles(scanFrom, today)
	byScen := map[string]*Period{}
	byModel := map[string]*Period{}

	addPeriod := func(p *Period, rec Record, at time.Time) {
		p.Calls++
		p.PromptTokens += rec.PromptTokens
		p.CompletionTokens += rec.CompletionTokens
		p.TotalTokens += rec.TotalTokens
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
			if day.Equal(today) {
				addPeriod(&ov.Today, rec, d)
			}
			if !day.Before(wStart) && !day.After(today) {
				addPeriod(&ov.Week, rec, d)
			}
			if !day.Before(mStart) && !day.After(today) {
				addPeriod(&ov.Month, rec, d)
			}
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
	return ov, nil
}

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
// 功能三：导出 CSV（对账用）
// ============================================================================

var csvHeader = []string{
	"时间", "call_id", "尝试", "场景", "会话", "请求模型", "实际模型", "状态",
	"prompt_tokens", "completion_tokens", "total_tokens", "usage_source",
	"缓存命中tokens",
	"成本(元)", "成本口径", "计价档位",
	"输入单价(元/千tok)", "输出单价(元/千tok)", "缓存命中单价(元/千tok)",
	"耗时(ms)",
}

// ExportCSV 把筛选结果写成 CSV（最多 maxExportRows 行，按时间倒序）。
// ★ 写 UTF-8 BOM：Excel（尤其中文 Windows 版）不加 BOM 会把中文表头读成乱码。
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

const maxExportRows = 50_000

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
				rec.Session,
				rec.ModelReq,
				model,
				rec.Status,
				strconv.Itoa(rec.PromptTokens),
				strconv.Itoa(rec.CompletionTokens),
				strconv.Itoa(rec.TotalTokens),
				rec.UsageSource,
				strconv.Itoa(rec.PromptCacheHitTokens),
				strconv.FormatFloat(cost, 'f', 6, 64),
				costSrc,
				costTier,
				strconv.FormatFloat(rec.PriceInPerKTok, 'f', 6, 64),
				strconv.FormatFloat(rec.PriceOutPerKTok, 'f', 6, 64),
				strconv.FormatFloat(rec.PriceCachePerKTok, 'f', 6, 64),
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
