// price.go —— LLM 单价表（模型 → 输入/输出单价，元/千 token）+ 成本折算。
//
// 设计要点：
//
//	① 单价是配置不是代码：内置表只作"开箱可跑"的兜底示例，真实值必须由
//	   JSON 文件提供（厂商控制台口径），改价不用发版。
//	② 落盘时快照单价：Record 里同时存 price_in / price_out 与 cost_yuan。
//	③ 前缀匹配：服务端常回带日期的模型名（qwen3.8-flash-2025-04-28），
//	   配置里写基名即可命中，避免每换一次快照就要补一条配置。
package llmjournal

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// priceTokenUnit 单价计价单位：元 / 千 token（与厂商控制台口径一致）。
const priceTokenUnit = 1000

// microYuan 1 元的微元数（成本内部按整数微元累加，避免 float64 累加漂移）。
const microYuan = 1_000_000

// Rate 某一时段下的三档单价（元/千 token）。
//
// ★ 为什么输入要分「缓存命中 / 未命中」两档：DeepSeek 的缓存命中输入价只有
// 标准价的 1/50。把命中部分按标准价算，金额会大一个量级，看板结论就反了。
type Rate struct {
	// Input 输入（缓存未命中）单价，元/千 token。
	Input float64 `json:"input"`
	// InputCacheHit 输入（缓存命中）单价，元/千 token。
	// ★ 0 = 该模型不区分缓存价（或厂商不报缓存命中）：此时命中部分按 Input 计。
	InputCacheHit float64 `json:"input_cache_hit,omitempty"`
	// Output 输出（completion）单价，元/千 token。
	Output float64 `json:"output"`
}

// Priced 是否已填过（输入/输出都为 0 视为未填，按"缺单价"处理）。
func (r Rate) Priced() bool { return r.Input > 0 || r.Output > 0 }

// costYuan 按单价折算成本（元）。cacheHit 保证 0 ≤ cacheHit ≤ promptTokens。
func (r Rate) costYuan(promptTokens, cacheHitTokens, completionTokens int) float64 {
	hit := cacheHitTokens
	if hit < 0 {
		hit = 0
	}
	if hit > promptTokens {
		hit = promptTokens
	}
	miss := promptTokens - hit
	inRate := r.Input
	cacheRate := r.Input
	if r.InputCacheHit > 0 {
		cacheRate = r.InputCacheHit
	}
	y := float64(miss)*inRate/priceTokenUnit +
		float64(hit)*cacheRate/priceTokenUnit +
		float64(completionTokens)*r.Output/priceTokenUnit
	return roundMicro(y)
}

// roundMicro 四舍五入到微元（1e-6 元），避免浮点尾数污染 JSONL 与对账。
func roundMicro(y float64) float64 {
	if math.IsNaN(y) || math.IsInf(y, 0) {
		return 0
	}
	return math.Round(y*microYuan) / microYuan
}

// ModelPrice 单个模型的单价。结构上直接内嵌 Rate（高峰/标准价），
// offpeak 给出空闲时段价。不分时段的模型只填 Rate 三个字段即可。
type ModelPrice struct {
	Rate
	// Offpeak 空闲时段价（nil = 不分时段，全天按 Rate 计）。
	Offpeak *Rate `json:"offpeak,omitempty"`
	// Schedule 时段表名（引用 PriceTable.Schedules）。空 = 不分时段。
	Schedule string `json:"schedule,omitempty"`
}

// Priced 是否已填过。
func (p ModelPrice) Priced() bool { return p.Rate.Priced() }

// PeakSchedule 分时计价的"高峰时段"定义。
// 命中条件：① 星期 ∈ Weekdays（空 = 每天）② 时刻 ∈ PeakHours 任一区间
// ③ 日期 ∉ Holidays（法定节假日整体按空闲价）。
type PeakSchedule struct {
	Weekdays  []string `json:"weekdays,omitempty"`   // mon/tue/...（空 = 全周）
	PeakHours []string `json:"peak_hours,omitempty"` // "HH:MM-HH:MM"（左闭右开）
	Holidays  []string `json:"holidays,omitempty"`   // YYYY-MM-DD

	weekdaySet map[time.Weekday]bool
	windows    []hourWindow
	holidaySet map[string]bool
}

type hourWindow struct{ start, end int }

var weekdayNames = map[string]time.Weekday{
	"sun": time.Sunday, "mon": time.Monday, "tue": time.Tuesday,
	"wed": time.Wednesday, "thu": time.Thursday, "fri": time.Friday, "sat": time.Saturday,
}

func (s *PeakSchedule) compile() error {
	s.weekdaySet = map[time.Weekday]bool{}
	s.holidaySet = map[string]bool{}
	s.windows = nil

	for _, d := range s.Weekdays {
		key := strings.ToLower(strings.TrimSpace(d))
		wd, ok := weekdayNames[key]
		if !ok {
			return fmt.Errorf("weekdays 取值 %q 非法（要求 mon/tue/wed/thu/fri/sat/sun）", d)
		}
		s.weekdaySet[wd] = true
	}
	for _, h := range s.Holidays {
		v := strings.TrimSpace(h)
		if v == "" {
			continue
		}
		if _, err := time.ParseInLocation("2006-01-02", v, time.Local); err != nil {
			return fmt.Errorf("holidays 取值 %q 不是 YYYY-MM-DD", h)
		}
		s.holidaySet[v] = true
	}
	for _, w := range s.PeakHours {
		a, b, err := parseHourRange(w)
		if err != nil {
			return err
		}
		s.windows = append(s.windows, hourWindow{a, b})
	}
	if len(s.windows) == 0 {
		return fmt.Errorf("peak_hours 不能为空（否则高峰时段无定义）")
	}
	return nil
}

func parseHourRange(v string) (int, int, error) {
	parts := strings.Split(strings.TrimSpace(v), "-")
	if len(parts) != 2 {
		return 0, 0, fmt.Errorf("peak_hours 取值 %q 格式应为 HH:MM-HH:MM", v)
	}
	toMin := func(x string) (int, error) {
		t, err := time.Parse("15:04", strings.TrimSpace(x))
		if err != nil {
			return 0, fmt.Errorf("peak_hours 取值 %q 的时刻 %q 非法（要求 HH:MM）", v, x)
		}
		return t.Hour()*60 + t.Minute(), nil
	}
	a, err := toMin(parts[0])
	if err != nil {
		return 0, 0, err
	}
	b, err := toMin(parts[1])
	if err != nil {
		return 0, 0, err
	}
	if b <= a {
		return 0, 0, fmt.Errorf("peak_hours 取值 %q 结束必须晚于开始", v)
	}
	return a, b, nil
}

// IsPeak 判断某时刻是否处于高峰时段。
func (s *PeakSchedule) IsPeak(t time.Time) bool {
	if s == nil {
		return false
	}
	if s.holidaySet[t.Format("2006-01-02")] {
		return false
	}
	if len(s.weekdaySet) > 0 && !s.weekdaySet[t.Weekday()] {
		return false
	}
	cur := t.Hour()*60 + t.Minute()
	for _, w := range s.windows {
		if cur >= w.start && cur < w.end {
			return true
		}
	}
	return false
}

// 单价档位（写入 Record.price_tier）。
const (
	PriceTierStandard = "standard" // 标准价（不分时段，或处于高峰时段）
	PriceTierOffpeak  = "offpeak"  // 空闲时段价
)

// PriceTable 单价表（落盘格式即 llm-prices.json 的结构）。
type PriceTable struct {
	// Note 说明文案（给人看，不参与计算）。
	Note string `json:"note,omitempty"`
	// Verified 单价是否已与账单核对过。
	// ★ false 时看板显式提示「单价未核对」：内置示例值和真实账单口径长得一模一样，
	// 不标出来就会被当成真账用 —— 这比数字缺失更危险。
	Verified bool `json:"verified"`
	// UpdatedAt 最后修改时间（RFC3339，仅记录用）。
	UpdatedAt string `json:"updated_at,omitempty"`
	// Schedules 分时计价时段表（模型用 schedule 字段引用）。
	Schedules map[string]*PeakSchedule `json:"schedules,omitempty"`
	// Models LLM 模型名 → token 单价。键可写基名（前缀匹配生效）。
	Models map[string]ModelPrice `json:"models"`
}

// DefaultPriceTable 内置兜底单价表（缺 LLM_PRICES_FILE 时使用）。
//
// ★ 默认返回**空表 + Verified=false**：真实价格会随厂商调价过期，内置具体数字
// 会误导人当成真账。请用 llm-prices.json 提供真实单价，格式见本文件与 README。
// 空表下所有调用成本记 0 并标注 unpriced（不静默按 0 元当成"没花钱"）。
func DefaultPriceTable() *PriceTable {
	return &PriceTable{
		Note:     "内置空单价表（Verified=false）：未配置 LLM_PRICES_FILE，所有成本记 0 并标 unpriced",
		Verified: false,
		Models:   map[string]ModelPrice{},
	}
}

// Price 查模型单价。查找顺序：① 精确命中 → ② 忽略大小写 → ③ 最长前缀命中。
//
// ★ 为什么取最长前缀而不是第一个命中：同时配了 qwen3.8-flash 与
// qwen3.8-flash-thinking 时后者更具体；取第一个会把思考版按普通版计价（静默错账）。
func (t *PriceTable) Price(model string) (ModelPrice, bool) {
	if t == nil || len(t.Models) == 0 {
		return ModelPrice{}, false
	}
	m := strings.TrimSpace(model)
	if m == "" {
		return ModelPrice{}, false
	}
	if p, ok := t.Models[m]; ok {
		return p, true
	}
	lower := strings.ToLower(m)
	bestKey, bestLen := "", -1
	for k, p := range t.Models {
		kl := strings.ToLower(strings.TrimSpace(k))
		if kl == "" {
			continue
		}
		if kl == lower {
			return p, true
		}
		if strings.HasPrefix(lower, kl) && len(kl) > bestLen {
			bestKey, bestLen = k, len(kl)
		}
	}
	if bestLen < 0 {
		return ModelPrice{}, false
	}
	return t.Models[bestKey], true
}

// RateFor 取某时刻生效的单价与档位。at 为零值时按标准价（不做时段判断）。
func (t *PriceTable) RateFor(model string, at time.Time) (Rate, string, bool) {
	p, ok := t.Price(model)
	if !ok || !p.Priced() {
		return Rate{}, "", false
	}
	if p.Offpeak == nil || p.Schedule == "" || at.IsZero() {
		return p.Rate, PriceTierStandard, true
	}
	sch := t.Schedules[p.Schedule]
	if sch == nil {
		// 时段表缺失：按标准价（偏高）而不是按空闲价 —— 宁可算贵，也不悄悄打折。
		return p.Rate, PriceTierStandard, true
	}
	if sch.IsPeak(at) {
		return p.Rate, PriceTierStandard, true
	}
	return *p.Offpeak, PriceTierOffpeak, true
}

// Cost 折算成本（元）与是否命中单价，按标准价（不分时段、全部输入按未命中）。
func (t *PriceTable) Cost(model string, promptTokens, completionTokens int) (float64, bool) {
	r, _, ok := t.RateFor(model, time.Time{})
	if !ok {
		return 0, false
	}
	return r.costYuan(promptTokens, 0, completionTokens), true
}

// CostAt 按调用时刻折算成本（元），同时返回效力档位（standard / offpeak）。
func (t *PriceTable) CostAt(model string, promptTokens, cacheHitTokens, completionTokens int, at time.Time) (float64, string, bool) {
	r, tier, ok := t.RateFor(model, at)
	if !ok {
		return 0, "", false
	}
	return r.costYuan(promptTokens, cacheHitTokens, completionTokens), tier, true
}

// PricedModels 已配置单价的模型名（排序后）。
func (t *PriceTable) PricedModels() []string {
	if t == nil {
		return nil
	}
	out := make([]string, 0, len(t.Models))
	for k, v := range t.Models {
		if v.Priced() {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// ============================================================================
// 载入 / 保存
// ============================================================================

// ParsePriceTable 解析并校验单价表 JSON。
// 校验：单价不得为负、不得为 NaN/Inf；models 不得为空。
func ParsePriceTable(b []byte) (*PriceTable, error) {
	var t PriceTable
	if err := json.Unmarshal(b, &t); err != nil {
		return nil, fmt.Errorf("llmjournal: 单价表不是合法 JSON: %w", err)
	}
	if len(t.Models) == 0 {
		return nil, fmt.Errorf("llmjournal: 单价表 models 为空")
	}
	for name, sch := range t.Schedules {
		if strings.TrimSpace(name) == "" {
			return nil, fmt.Errorf("llmjournal: 存在空时段表名")
		}
		if sch == nil {
			return nil, fmt.Errorf("llmjournal: 时段表 %q 为空", name)
		}
		if err := sch.compile(); err != nil {
			return nil, fmt.Errorf("llmjournal: 时段表 %q 非法: %w", name, err)
		}
	}
	for name, p := range t.Models {
		if strings.TrimSpace(name) == "" {
			return nil, fmt.Errorf("llmjournal: 单价表存在空模型名")
		}
		rates := map[string]*Rate{"rate": &p.Rate}
		if p.Offpeak != nil {
			rates["offpeak"] = p.Offpeak
		}
		for rname, r := range rates {
			for field, v := range map[string]float64{
				"input": r.Input, "input_cache_hit": r.InputCacheHit, "output": r.Output,
			} {
				if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
					return nil, fmt.Errorf("llmjournal: 模型 %q 的 %s.%s 单价非法（%v），要求 ≥ 0 的有限数", name, rname, field, v)
				}
			}
		}
		if p.Offpeak != nil && p.Schedule == "" {
			return nil, fmt.Errorf("llmjournal: 模型 %q 配了 offpeak 价但没指定 schedule，空闲价不会生效", name)
		}
		if p.Schedule != "" {
			if _, ok := t.Schedules[p.Schedule]; !ok {
				return nil, fmt.Errorf("llmjournal: 模型 %q 引用了不存在的时段表 %q", name, p.Schedule)
			}
		}
	}
	return &t, nil
}

// LoadPriceFile 从文件载入单价表。
// 文件不存在 → 视为"尚未配置"，返回内置示例表 + 说明（不报错）。
func LoadPriceFile(path string) (*PriceTable, string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return DefaultPriceTable(),
				fmt.Sprintf("单价文件 %s 不存在，已使用内置空单价表（成本记 0，仅供参考）", path), nil
		}
		return DefaultPriceTable(),
			fmt.Sprintf("读取单价文件 %s 失败（%v），已使用内置空单价表", path, err), nil
	}
	t, perr := ParsePriceTable(b)
	if perr != nil {
		return DefaultPriceTable(),
			fmt.Sprintf("单价文件 %s 解析失败（%v），已临时使用内置空单价表", path, perr), perr
	}
	return t, "", nil
}

func marshalPrices(t *PriceTable) ([]byte, error) {
	b, err := json.Marshal(t)
	if err != nil {
		return nil, fmt.Errorf("llmjournal: 序列化单价表失败: %w", err)
	}
	return b, nil
}

// SavePriceFile 把单价表写回文件（先写临时文件再改名，避免写坏原文件）。
func SavePriceFile(path string, t *PriceTable) error {
	if t == nil {
		return fmt.Errorf("llmjournal: 单价表为空")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("llmjournal: 创建单价文件目录失败: %w", err)
	}
	b, err := json.MarshalIndent(t, "", "  ")
	if err != nil {
		return fmt.Errorf("llmjournal: 序列化单价表失败: %w", err)
	}
	b = append(b, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return fmt.Errorf("llmjournal: 写临时单价文件失败: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("llmjournal: 替换单价文件失败: %w", err)
	}
	return nil
}
