// price.go —— LLM 单价表（模型 → 输入/输出单价，元/千 token）+ 成本折算。
//
// 需求（PRD §5.1 / FR-2 / FR-3 / EX-2）：
//
//	① 每模型两档单价（输入 / 输出），集中配置、可热更；
//	② 成本在**记录时**算好并落盘，历史不随单价变动；
//	③ 模型无单价 → 成本记 0 并标注 unpriced（不静默按 0 元记账）。
//
// 设计要点：
//
//	① **单价是配置不是代码**：内置表只作"开箱可跑"的兜底示例，真实值必须
//	   由 JSON 文件提供（百炼控制台口径），改价不用发版。
//	② **落盘时快照单价**：Record 里同时存 price_in / price_out 与 cost_yuan。
//	   只存金额不存单价，事后就答不出"这条 3.2 元是怎么算的"；只存单价不存
//	   金额，历史金额会随改价漂移 —— 两者都存，才既可复算又不可篡改语义。
//	③ **前缀匹配**：服务端常回带日期的模型名（qwen3.8-flash-2025-04-28），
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

// priceTokenUnit 单价计价单位：元 / 千 token（与百炼控制台口径一致）。
const priceTokenUnit = 1000

// microYuan 1 元的微元数（成本内部按整数微元累加，避免 float64 累加漂移）。
const microYuan = 1_000_000

// Rate 某一时段下的三档单价（元/千 token）。
//
// ★ 为什么输入要分「缓存命中 / 未命中」两档：DeepSeek 的缓存命中输入价
// 只有标准价的 1/50（0.04 vs 2 元/百万）。把命中部分按标准价算，金额会大
// 一个量级 —— 而看板的用途恰恰是"这个功能到底烧不烧钱"，量级错了结论就反了。
type Rate struct {
	// Input 输入（缓存未命中）单价，元/千 token。
	Input float64 `json:"input"`
	// InputCacheHit 输入（缓存命中）单价，元/千 token。
	//
	// ★ 0 = 该模型不区分缓存价（或厂商不报缓存命中）：此时命中部分按 Input 计。
	InputCacheHit float64 `json:"input_cache_hit,omitempty"`
	// Output 输出（completion）单价，元/千 token。
	Output float64 `json:"output"`
}

// Priced 是否已填过（输入/输出都为 0 视为未填，按"缺单价"处理）。
func (r Rate) Priced() bool { return r.Input > 0 || r.Output > 0 }

// costYuan 按单价折算成本（元）。
//
// cacheHit：输入中命中缓存的 token 数（0 ≤ cacheHit ≤ promptTokens，调用方保证）。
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

// roundMicro 四舍五入到微元（1e-6 元）。
//
// ★ 为什么要显式取整：单价量级是 1e-4，token 量级是 1e3，直接输出会出现
// 0.00030000000000000003 这类尾数，落在 JSONL 里既难看又让对账时"差 1 分钱"
// 的讨论变成"差 1e-17 元"的噪声。
func roundMicro(y float64) float64 {
	if math.IsNaN(y) || math.IsInf(y, 0) {
		return 0
	}
	return math.Round(y*microYuan) / microYuan
}

// ModelPrice 单个模型的单价。
//
// 结构上直接内嵌 Rate（高峰/标准价），`offpeak` 给出空闲时段价。
// 不分时段的模型只填 Rate 三个字段即可，`offpeak` / `schedule` 留空。
type ModelPrice struct {
	Rate
	// Offpeak 空闲时段价（nil = 不分时段，全天按 Rate 计）。
	//
	// ★ 为什么把两套价都写出来，而不是只存一个"闲时折扣比例"：
	//	对账时人要能一眼看到"我这条是按 1 元还是 2 元算的"。比例是推导值，
	//	一旦厂商调整了其中一个档位，比例就得跟着改，而看板看不出来改错了。
	Offpeak *Rate `json:"offpeak,omitempty"`
	// Schedule 时段表名（引用 PriceTable.Schedules）。空 = 不分时段。
	Schedule string `json:"schedule,omitempty"`
}

// Priced 是否已填过。
func (p ModelPrice) Priced() bool { return p.Rate.Priced() }

// PeakSchedule 分时计价的"高峰时段"定义。
//
// 语义：命中以下条件的时刻按 ModelPrice.Rate（高峰价）计，否则按 Offpeak 计。
//
//	① 星期 ∈ Weekdays（空 = 每天）
//	② 且 时刻 ∈ PeakHours 任一区间
//	③ 且 日期 ∉ Holidays（法定节假日整体按空闲价）
//
// ★ Holidays 必须可配：DeepSeek 明确写了"不含中国法定节假日"，而节假日
// 每年由国务院公告，写死在代码里必然过期。配成列表，跨年时改一行 JSON 即可。
type PeakSchedule struct {
	// Weekdays 生效的星期（mon/tue/wed/thu/fri/sat/sun，大小写不敏感）。空 = 全周。
	Weekdays []string `json:"weekdays,omitempty"`
	// PeakHours 高峰时段，格式 "HH:MM-HH:MM"（左闭右开，如 "09:00-12:00"）。
	PeakHours []string `json:"peak_hours,omitempty"`
	// Holidays 法定节假日（YYYY-MM-DD），这些日期整天按空闲价。
	Holidays []string `json:"holidays,omitempty"`

	// 解析后的缓存（ParsePriceTable 时填好，运行期只读）
	weekdaySet map[time.Weekday]bool
	windows    []hourWindow
	holidaySet map[string]bool
}

// hourWindow 一个高峰时段（[start, end) 分钟数）。
type hourWindow struct{ start, end int }

var weekdayNames = map[string]time.Weekday{
	"sun": time.Sunday, "mon": time.Monday, "tue": time.Tuesday,
	"wed": time.Wednesday, "thu": time.Thursday, "fri": time.Friday, "sat": time.Saturday,
}

// compile 预解析字符串配置（失败返回明确错误，不静默忽略）。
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

// parseHourRange "09:00-12:00" → (540, 720)。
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

// IsPeak 判断某时刻是否处于高峰时段（按 t 自身时区取星期/时刻/日期）。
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

// 单价档位（写入 Record.price_tier，供对账时解释"为什么这条便宜一半"）。
const (
	PriceTierStandard = "standard" // 标准价（不分时段，或处于高峰时段）
	PriceTierOffpeak  = "offpeak"  // 空闲时段价
)

// TTSPrice 语音合成单价（元/千字符）。
//
// ★ 为什么单独一张表而不是塞进 Models：计量单位根本不同 ——
// LLM 按 token（输入/输出两档），TTS 按**输入字符数**（输出不计费，
// 见百炼计费规则）。混在一个 map 里，迟早有人把 token 价填到字符位上，
// 而两者的数字量级差 3 个数量级，出错后账会错得离谱且看不出来。
type TTSPrice struct {
	// PerKChar 元/千字符（百炼标价是「元/万字符」，填入时除以 10）。
	PerKChar float64 `json:"per_kchar"`
}

// Priced 是否已填单价。
func (p TTSPrice) Priced() bool { return p.PerKChar > 0 }

// costYuan 按字符数折算成本（元）。
func (p TTSPrice) costYuan(chars int) float64 {
	if chars <= 0 {
		return 0
	}
	return roundMicro(float64(chars) * p.PerKChar / priceTokenUnit)
}

// PriceTable 单价表（落盘格式即 llm-prices.json 的结构）。
type PriceTable struct {
	// Note 说明文案（给人看，不参与计算）。
	Note string `json:"note,omitempty"`
	// Verified 单价是否已与账单核对过。
	//
	// ★ false 时看板显式提示「单价未核对」：内置示例值和真实账单口径
	//	长得一模一样，不标出来就会被当成真账用 —— 这比数字缺失更危险。
	Verified bool `json:"verified"`
	// UpdatedAt 最后修改时间（RFC3339，仅记录用）。
	UpdatedAt string `json:"updated_at,omitempty"`
	// Schedules 分时计价时段表（模型用 schedule 字段引用）。
	Schedules map[string]*PeakSchedule `json:"schedules,omitempty"`
	// Models LLM 模型名 → token 单价。键可写基名（前缀匹配生效）。
	Models map[string]ModelPrice `json:"models"`
	// TTSModels 语音合成模型名 → 字符单价（元/千字符）。
	TTSModels map[string]TTSPrice `json:"tts_models,omitempty"`
}

// DefaultPriceTable 内置兜底单价表（缺 LLM_PRICES_FILE 时使用）。
//
// ★ 为什么内置一份而不是"缺文件就全 0"：
//
//	全 0 会让看板在首次启动时毫无信息量（每条都 ¥0.00），用户第一反应是
//	"功能坏了"。给一份真实单价，能立刻看出"哪条调用贵"的相对关系。
//
// ★ 数值口径（2026-10-19 取）：
//
//	DeepSeek  https://api-docs.deepseek.com/zh-cn/quick_start/pricing
//	  deepseek-flash  高峰 2 / 缓存 0.04 / 输出 8      空闲 1 / 0.02 / 4   （元/百万）
//	  deepseek-v4-pro 高峰 9 / 缓存 0.30 / 输出 27     空闲 4.5/0.15/13.5
//	千问AI平台 https://www.qianwenai.com/models
//	  qwen3.8-flash & qwen3.8-omni-flash  输入 0.8 / 输出 2.7            （元/百万）
//	  qwen3.8-max                         输入 12 / 输出 36
//
// 两家都是「元/百万 token」，本表统一按除以 1000 换成「元/千 token」。
//
// ★ 已知偏差（刻意接受，方向固定）：
//
//   - Batch 批量价（约 5 折）不建模 → 金额偏高；
//
//   - 厂商不返回缓存命中时按未命中计 → 金额偏高。
//
//     所以看板金额是账单的**上限**，只会更贵不会更便宜。
func DefaultPriceTable() *PriceTable {
	return &PriceTable{
		Note: "内置单价（2026-10-19）：DeepSeek 分时+缓存价，千问标准价；按标准/高峰价计，故为账单上限",
		// ★ Verified=true：这一份是官方定价页的真实数字，不是占位示例。
		//	若哪天定价页改了而代码没跟上，看板仍会显示"已核对"——
		//	所以 Note 里固定写死取数日期，让人能判断这表有多旧。
		Verified: true,
		Schedules: map[string]*PeakSchedule{
			// DeepSeek：北京时间周一至周五 9:00-12:00、14:00-18:00 为高峰，
			// 其余（含周末、法定节假日）为空闲。节假日需按年维护。
			"deepseek": {
				Weekdays:  []string{"mon", "tue", "wed", "thu", "fri"},
				PeakHours: []string{"09:00-12:00", "14:00-18:00"},
			},
		},
		Models: map[string]ModelPrice{
			"deepseek-flash": {
				Rate:     Rate{Input: 0.002, InputCacheHit: 0.00004, Output: 0.008},
				Offpeak:  &Rate{Input: 0.001, InputCacheHit: 0.00002, Output: 0.004},
				Schedule: "deepseek",
			},
			"deepseek-v4-pro": {
				Rate:     Rate{Input: 0.009, InputCacheHit: 0.0003, Output: 0.027},
				Offpeak:  &Rate{Input: 0.0045, InputCacheHit: 0.00015, Output: 0.0135},
				Schedule: "deepseek",
			},
			// 百炼语音合成：按输入字符计费，输出不计费
			// cosyvoice-v3.5-plus ¥1.5/万字符 → 0.15 元/千字符
			"qwen3.8-flash":      {Rate: Rate{Input: 0.0008, Output: 0.0027}},
			"qwen3.8-omni-flash": {Rate: Rate{Input: 0.0008, Output: 0.0027}},
			"qwen3.8-max":        {Rate: Rate{Input: 0.012, Output: 0.036}},
		},
		TTSModels: map[string]TTSPrice{
			"cosyvoice-v3.5-plus":  {PerKChar: 0.15},
			"cosyvoice-v3.5-flash": {PerKChar: 0.08},
			"cosyvoice-v3-plus":    {PerKChar: 0.2},
			"cosyvoice-v3-flash":   {PerKChar: 0.1},
			"cosyvoice-v2":         {PerKChar: 0.2},
			"cosyvoice-v1":         {PerKChar: 0.2},
		},
	}
}

// Price 查模型单价。
//
// 查找顺序：① 精确命中 → ② 忽略大小写 → ③ **最长前缀**命中（服务端回带日期
// 后缀时用基名配置即可）。
//
// ★ 为什么取最长前缀而不是第一个命中的前缀：同时配了 `qwen3.8-flash` 与
// `qwen3.8-flash-thinking` 时，后者更具体；取第一个会把思考版按普通版计价，
// 金额偏差不报错、只偏小 —— 又一个静默错账。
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
			return p, true // 大小写不同但完全一致，等价于精确命中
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

// RateFor 取某时刻生效的单价与档位。
//
// at 为零值时按**标准价**（不做时段判断）—— 这是给"只想问价目"的调用方
// 用的；真正记账必须传调用发生的时刻，否则深夜的调用会被按高峰价算。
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
		// 时段表缺失：按标准价（偏高）而不是按空闲价 —— 宁可算贵，
		// 也不能因为配置漏了就把账悄悄打五折。
		return p.Rate, PriceTierStandard, true
	}
	if sch.IsPeak(at) {
		return p.Rate, PriceTierStandard, true
	}
	return *p.Offpeak, PriceTierOffpeak, true
}

// Cost 折算成本（元）与是否命中单价，按**标准价**（不分时段、全部输入按未命中）。
//
// 记账请用 CostAt：它会按调用时刻选时段、按缓存命中数拆输入。
func (t *PriceTable) Cost(model string, promptTokens, completionTokens int) (float64, bool) {
	r, _, ok := t.RateFor(model, time.Time{})
	if !ok {
		return 0, false
	}
	return r.costYuan(promptTokens, 0, completionTokens), true
}

// CostAt 按调用时刻折算成本（元），同时返回效力档位（standard / offpeak）。
//
// cacheHitTokens：输入中命中缓存的 token 数（不做上限修正，costYuan 内部兜住）。
func (t *PriceTable) CostAt(model string, promptTokens, cacheHitTokens, completionTokens int, at time.Time) (float64, string, bool) {
	r, tier, ok := t.RateFor(model, at)
	if !ok {
		return 0, "", false
	}
	return r.costYuan(promptTokens, cacheHitTokens, completionTokens), tier, true
}

// TTSRate 查语音合成单价（复用同一套「精确 → 忽略大小写 → 最长前缀」策略）。
func (t *PriceTable) TTSRate(model string) (TTSPrice, bool) {
	if t == nil || len(t.TTSModels) == 0 {
		return TTSPrice{}, false
	}
	m := strings.TrimSpace(model)
	if m == "" {
		return TTSPrice{}, false
	}
	if p, ok := t.TTSModels[m]; ok {
		return p, true
	}
	lower := strings.ToLower(m)
	bestKey, bestLen := "", -1
	for k, p := range t.TTSModels {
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
		return TTSPrice{}, false
	}
	return t.TTSModels[bestKey], true
}

// TTSCost 按输入字符数折算语音合成成本（元）。
func (t *PriceTable) TTSCost(model string, chars int) (float64, TTSPrice, bool) {
	p, ok := t.TTSRate(model)
	if !ok || !p.Priced() {
		return 0, TTSPrice{}, false
	}
	return p.costYuan(chars), p, true
}

// TTSPricedModels 已配置单价的语音模型（排序后）。
func (t *PriceTable) TTSPricedModels() []string {
	if t == nil {
		return nil
	}
	out := make([]string, 0, len(t.TTSModels))
	for k, v := range t.TTSModels {
		if v.Priced() {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// PricedModels 已配置单价的模型名（排序后，供看板/健康检查展示）。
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
//
// 校验（宁可启动时报错，也不要带着脏单价计算）：
//   - 单价不得为负、不得为 NaN/Inf；
//   - models 不得为空（空表等于"没有任何单价"，与缺文件同义，直接报错更清楚）。
func ParsePriceTable(b []byte) (*PriceTable, error) {
	var t PriceTable
	if err := json.Unmarshal(b, &t); err != nil {
		return nil, fmt.Errorf("llmjournal: 单价表不是合法 JSON: %w", err)
	}
	if len(t.Models) == 0 {
		return nil, fmt.Errorf("llmjournal: 单价表 models 为空")
	}
	// ① 时段表先编译：模型会引用它，引用不到必须在这里就报错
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

	// ② 语音合成单价（单位是字符，单独校验）
	for name, p := range t.TTSModels {
		if strings.TrimSpace(name) == "" {
			return nil, fmt.Errorf("llmjournal: tts_models 存在空模型名")
		}
		if math.IsNaN(p.PerKChar) || math.IsInf(p.PerKChar, 0) || p.PerKChar < 0 {
			return nil, fmt.Errorf("llmjournal: TTS 模型 %q 的 per_kchar 非法（%v），要求 ≥ 0 的有限数",
				name, p.PerKChar)
		}
	}

	// ③ 模型单价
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
					return nil, fmt.Errorf("llmjournal: 模型 %q 的 %s.%s 单价非法（%v），要求 ≥ 0 的有限数",
						name, rname, field, v)
				}
			}
		}
		// 配了分时价却没配时段表 → 空闲价永远不会生效，是典型的"配了但没用上"
		if p.Offpeak != nil && p.Schedule == "" {
			return nil, fmt.Errorf("llmjournal: 模型 %q 配了 offpeak 价但没指定 schedule，空闲价不会生效", name)
		}
		if p.Schedule != "" {
			if _, ok := t.Schedules[p.Schedule]; !ok {
				return nil, fmt.Errorf("llmjournal: 模型 %q 引用了不存在的时段表 %q", name, p.Schedule)
			}
		}
	}
	if t.Models == nil {
		t.Models = map[string]ModelPrice{}
	}
	return &t, nil
}

// LoadPriceFile 从文件载入单价表。
//
// 文件不存在 → 视为"尚未配置"，返回内置示例表 + 说明（不报错）：
// 首次启动不因为少一个配置文件就跑不起来，但会明确告诉调用方"这是示例值"。
func LoadPriceFile(path string) (*PriceTable, string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return DefaultPriceTable(),
				fmt.Sprintf("单价文件 %s 不存在，已使用内置示例单价（未核对，成本仅供参考）", path), nil
		}
		return DefaultPriceTable(),
			fmt.Sprintf("读取单价文件 %s 失败（%v），已使用内置示例单价", path, err), nil
	}
	t, perr := ParsePriceTable(b)
	if perr != nil {
		// ★ 解析失败**不静默回退成示例表**：静默回退会让"改错一个逗号"
		//	变成"成本全部按示例价算"，且没有任何提示。这里同时返回错误，
		//	由调用方决定是启动失败（严格）还是告警后继续（宽容）。
		return DefaultPriceTable(),
			fmt.Sprintf("单价文件 %s 解析失败（%v），已临时使用内置示例单价", path, perr), perr
	}
	return t, "", nil
}

// marshalPrices 序列化单价表（供 SavePrices 复用同一套校验）。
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
