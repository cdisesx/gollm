// llmjournal_mainflow_test.go —— llmjournal 的**主流程 test**（AGENTS.md 硬性要求 1）。
//
//	零业务耦合：只组装 llmjournal 本体（Recorder + 装饰器 + 桩 Completer + 临时目录/桩 writer），
//	不引入 timedub / voices / directing 等任何业务模块。
//	直接执行：go test ./internal/llmjournal/ -run TestMainFlow -v
//	全离线：不连真模型、不写真实文档、不需要 .env。
//
// 覆盖范围（PRD FR-1~FR-7 的可执行版本）：
//
//	日记：落盘逐字还原 / 关日志仍计数 / 三类失败 / 队列满不阻塞 / 写失败不影响调用 /
//	      跨天轮转 / 保留期清理 / 初始化降级 / 开关语义 / token 估算
//	成本：单价折算 / 实付与估算口径区分 / 缺单价记 0 / 单价快照 / 前缀匹配 / 热更
//	看板：筛选 / 分页倒序 / 今日本周本月聚合 / 按场景按模型分布 / CSV 导出
package llmjournal

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/cdisesx/gollm/llm"
)

// ============================================================================
// 测试桩
// ============================================================================

// stubCompleter 按配置返回一次结果，并记录收到的请求。
type stubCompleter struct {
	mu    sync.Mutex
	resp  llm.Response
	err   error
	reqs  []llm.Request
	delay time.Duration
}

func (s *stubCompleter) Complete(ctx context.Context, req llm.Request) (llm.Response, error) {
	s.mu.Lock()
	s.reqs = append(s.reqs, req)
	resp, err, delay := s.resp, s.err, s.delay
	s.mu.Unlock()

	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return llm.Response{}, ctx.Err()
		}
	}
	return resp, err
}

func (s *stubCompleter) callCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.reqs)
}

func (s *stubCompleter) set(resp llm.Response, err error) {
	s.mu.Lock()
	s.resp, s.err = resp, err
	s.mu.Unlock()
}

// okStub 成功桩：带服务端 usage（812 / 143 token）。
func okStub() *stubCompleter {
	return &stubCompleter{resp: llm.Response{
		Content: `{"segments":[]}`, Model: "stub-model",
		PromptTokens: 812, CompletionTokens: 143,
	}}
}

// slowWriter 慢写桩（验证"队列满不阻塞调用"）。
//
// ★ 无状态：写协程会并发调用它，桩里带可变字段就得自己做同步
// （否则测试自己引入 data race）。
type slowWriter struct{ delay time.Duration }

func (w *slowWriter) write(Record) error { time.Sleep(w.delay); return nil }
func (w *slowWriter) close() error       { return nil }

// errWriter 必败写桩（验证"写失败不影响调用"）。同样无状态。
type errWriter struct{}

func (w *errWriter) write(Record) error { return errors.New("磁盘满（桩）") }
func (w *errWriter) close() error       { return nil }

// ============================================================================
// 辅助
// ============================================================================

// testPrices 测试单价表：输入 2 元/千 token、输出 4 元/千 token（便于手算）。
func testPrices() *PriceTable {
	return &PriceTable{
		Verified: true,
		Models: map[string]ModelPrice{
			"stub-model": {Rate: Rate{Input: 2, Output: 4}},
			"omni-model": {Rate: Rate{Input: 10, Output: 20}},
		},
	}
}

// newTestRecorder 建一个"落盘开启 + 有单价"的记账器（默认参数）。
func newTestRecorder(t *testing.T, dir string) *Recorder {
	t.Helper()
	r := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	if w := r.SetupWarning(); w != "" {
		t.Fatalf("日记初始化降级（本用例要求落盘可用）: %s", w)
	}
	t.Cleanup(r.Close)
	return r
}

// mustWrap 包装客户端（model 决定 Record.ModelReq 与计价模型）。
func mustWrap(t *testing.T, r *Recorder, model string, inner llm.Completer) *Journal {
	t.Helper()
	j, err := r.Wrap(model, inner)
	if err != nil {
		t.Fatalf("包装客户端失败: %v", err)
	}
	return j
}

// newTestJournal 常用组合：单模型 + 落盘 + 单价。
func newTestJournal(t *testing.T, inner llm.Completer, dir string) (*Journal, *Recorder) {
	t.Helper()
	r := newTestRecorder(t, dir)
	return mustWrap(t, r, "stub-model", inner), r
}

// simpleReq 一条最小请求（两条消息，便于逐字校验）。
func simpleReq() llm.Request {
	return llm.Request{
		Messages: []llm.Message{
			llm.Text(llm.RoleSystem, "你是分镜解析器"),
			llm.Text(llm.RoleUser, "帮我解析这段短剧分镜"),
		},
		JSONMode: true,
	}
}

// readRecords 读目录下**所有**日记文件的记录（按文件名排序，跨天用例也适用）。
func readRecords(t *testing.T, dir string) []Record {
	t.Helper()
	ents, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		t.Fatalf("读日记目录失败: %v", err)
	}
	// os.ReadDir 已按文件名排序，llm-YYYYMMDD 的字典序即时间序
	var out []Record
	for _, e := range ents {
		if e.IsDir() || !strings.HasSuffix(e.Name(), fileNameSuffix) {
			continue
		}
		out = append(out, readDayFile(t, filepath.Join(dir, e.Name()))...)
	}
	return out
}

// readDayFile 读单个日记文件的记录（空行忽略）。
func readDayFile(t *testing.T, path string) []Record {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("读日记文件失败（%s）: %v", path, err)
	}
	var out []Record
	for _, line := range strings.Split(string(b), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var rec Record
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("日记行不是合法 JSON（%s）: %v\n行内容: %s", path, err, line)
		}
		out = append(out, rec)
	}
	return out
}

// ============================================================================
// 主流程
// ============================================================================

// TestMainFlow 主流程：装饰后的 Complete → 计数 → 计费 → 落盘 → 指标投影 走通一遍。
func TestMainFlow(t *testing.T) {
	dir := t.TempDir()
	stub := okStub()
	j, rec := newTestJournal(t, stub, dir)

	ctx := WithMeta(context.Background(), Meta{Scenario: ScenarioStoryboardParse, SessionID: "proj-1"})
	resp, err := j.Complete(ctx, simpleReq())
	if err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if resp.Content == "" || resp.PromptTokens != 812 {
		t.Fatalf("装饰器不应改变返回结果: %+v", resp)
	}
	if stub.callCount() != 1 {
		t.Fatalf("内层应被调用 1 次，实际 %d", stub.callCount())
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应在 3 秒内落盘")
	}

	// ---- ① 落盘内容逐字校验 ----
	recs := readRecords(t, dir)
	if len(recs) != 1 {
		t.Fatalf("应恰好 1 条记录，实际 %d", len(recs))
	}
	r := recs[0]
	if r.Status != StatusOK || r.UsageSource != UsageServer {
		t.Fatalf("状态/来源异常: status=%s source=%s", r.Status, r.UsageSource)
	}
	if r.CallID != 1 || r.Attempt != 1 {
		t.Fatalf("调用身份异常: call_id=%d attempt=%d", r.CallID, r.Attempt)
	}
	if r.Scenario != ScenarioStoryboardParse || r.Session != "proj-1" {
		t.Fatalf("标注未落盘: scenario=%s session=%s", r.Scenario, r.Session)
	}
	if r.ModelReq != "stub-model" || r.ModelResp != "stub-model" {
		t.Fatalf("模型名异常: req=%s resp=%s", r.ModelReq, r.ModelResp)
	}
	if r.PromptTokens != 812 || r.CompletionTokens != 143 || r.TotalTokens != 955 {
		t.Fatalf("token 异常: %d/%d/%d", r.PromptTokens, r.CompletionTokens, r.TotalTokens)
	}
	// ★ 输入输出必须**逐字**还原（这是日记存在的意义：事后能回看模型到底收到/吐出了什么）
	if len(r.Messages) != 2 || r.Messages[0].Content != "你是分镜解析器" || r.Messages[1].Content != "帮我解析这段短剧分镜" {
		t.Fatalf("输入未逐字落盘: %+v", r.Messages)
	}
	if r.Output != `{"segments":[]}` {
		t.Fatalf("输出未逐字落盘: %q", r.Output)
	}
	if r.PromptBytes == 0 || r.OutputBytes == 0 {
		t.Fatalf("字节数应非零: %d / %d", r.PromptBytes, r.OutputBytes)
	}
	if r.TS == "" || len(r.TS) < len(isoDateLayout) {
		t.Fatalf("ts 格式异常: %q", r.TS)
	}

	// ---- ② 成本（PRD FR-3）：812×2/1000 + 143×4/1000 = 1.624 + 0.572 = 2.196 ----
	if r.CostSource != CostSourceBilled {
		t.Fatalf("服务端 usage 应记 billed，实际 %s", r.CostSource)
	}
	if diff := r.CostYuan - 2.196; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("成本折算错误：期望 2.196，实际 %v", r.CostYuan)
	}
	if r.PriceInPerKTok != 2 || r.PriceOutPerKTok != 4 {
		t.Fatalf("单价快照缺失：in=%v out=%v", r.PriceInPerKTok, r.PriceOutPerKTok)
	}
	if r.PricedModel != "stub-model" {
		t.Fatalf("应记录命中的单价键，实际 %q", r.PricedModel)
	}

	// ---- ③ 指标计数：Stats 一致性 ----
	st := rec.Stats()
	if st.Calls != 1 || st.TotalTokens != 955 {
		t.Fatalf("Stats 计数异常: calls=%d total=%d", st.Calls, st.TotalTokens)
	}
	if st.PromptTokens != 812 || st.CompletionTokens != 143 {
		t.Fatalf("token 异常: %d/%d", st.PromptTokens, st.CompletionTokens)
	}
	if !st.JournalEnabled || st.JournalWritten != 1 {
		t.Fatalf("落盘计数异常: enabled=%v written=%d", st.JournalEnabled, st.JournalWritten)
	}
	if got := st.TokensByScenario[ScenarioStoryboardParse]; got != 955 {
		t.Fatalf("分场景 token 应记到 storyboard_parse：%d", got)
	}
	if diff := st.CostYuan - 2.196; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("Stats 成本应为 2.196，实际 %v", st.CostYuan)
	}
	if diff := st.CostByScenario[ScenarioStoryboardParse] - 2.196; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("分场景成本应为 2.196，实际 %v", st.CostByScenario[ScenarioStoryboardParse])
	}
}

// TestMainFlow_LogOffStillCounts ★ 本需求的核心契约：
//
//	LLM_LOG=off ⇒ 文件不新增，但 token 与成本计数**与开启时完全一致**。
func TestMainFlow_LogOffStillCounts(t *testing.T) {
	ctx := WithMeta(context.Background(), Meta{Scenario: ScenarioTimedubExtract})

	// 两组用**完全相同**的桩序列：一次成功（服务端 usage）+ 一次失败（走估算）。
	run := func(j *Journal, stub *stubCompleter) error {
		if _, err := j.Complete(ctx, simpleReq()); err != nil {
			t.Fatalf("成功用例不该报错: %v", err)
		}
		stub.set(llm.Response{}, &llm.CallError{Kind: llm.KindServiceFault, Detail: "http 502（桩）"})
		_, err := j.Complete(ctx, simpleReq())
		return err
	}

	// ① 落盘开
	onDir := t.TempDir()
	onStub := okStub()
	jOn, recOn := newTestJournal(t, onStub, onDir)
	if err := run(jOn, onStub); err == nil {
		t.Fatal("失败用例应返回错误")
	}
	if !recOn.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}

	// ② 落盘关（LLM_LOG=off）
	offDir := t.TempDir()
	offStub := okStub()
	recOff := NewRecorder(Config{Enabled: false, Dir: offDir, Prices: testPrices()})
	t.Cleanup(recOff.Close)
	jOff := mustWrap(t, recOff, "stub-model", offStub)
	if err := run(jOff, offStub); err == nil {
		t.Fatal("失败用例应返回错误")
	}

	// ★ 核心断言：文件没有，计数一样
	if recs := readRecords(t, offDir); len(recs) != 0 {
		t.Fatalf("LLM_LOG=off 不应落盘，实际 %d 条", len(recs))
	}
	if n := len(readRecords(t, onDir)); n != 2 {
		t.Fatalf("落盘开应有 2 条记录，实际 %d", n)
	}
	a, b := recOn.Stats(), recOff.Stats()
	if a.Calls != b.Calls || a.PromptTokens != b.PromptTokens ||
		a.CompletionTokens != b.CompletionTokens || a.TotalTokens != b.TotalTokens ||
		a.EstimatedCalls != b.EstimatedCalls || a.CostYuan != b.CostYuan ||
		a.EstimatedCostYuan != b.EstimatedCostYuan {
		t.Fatalf("★★ 关日志后计数必须继续且一致：\n 开=%+v\n 关=%+v", a, b)
	}
	if b.TotalTokens == 0 || b.EstimatedCalls != 1 {
		t.Fatalf("关日志时 token 仍应累计（含估算调用）：%+v", b)
	}
	if b.CostYuan == 0 || b.EstimatedCostYuan == 0 {
		t.Fatalf("关日志时成本仍应累计（且估算部分单独可辨）：%+v", b)
	}
	// 关闭档：不得建目录、不得起 sink（零开销路径）
	if b.JournalEnabled {
		t.Fatal("LLM_LOG=off 时 JournalEnabled 必须为 false（回答「为什么没有日志」）")
	}
	if recOff.LogTarget() != "" {
		t.Fatalf("关闭时不应有落盘目录，实际 %q", recOff.LogTarget())
	}
}

// TestMainFlow_FailureRecords 三类失败各落一条，且状态可区分、调用不被中断。
func TestMainFlow_FailureRecords(t *testing.T) {
	dir := t.TempDir()
	stub := &stubCompleter{}
	j, rec := newTestJournal(t, stub, dir)

	type c struct {
		name string
		err  error
		want string
	}
	cases := []c{
		{"契约不符", &llm.CallError{Kind: llm.KindBadContract, Detail: "结构校验未通过"}, StatusBadContract},
		{"空内容", &llm.CallError{Kind: llm.KindEmptyOutput, Detail: "empty content"}, StatusEmptyOutput},
		{"服务故障", &llm.CallError{Kind: llm.KindServiceFault, HTTPStatus: 502, Detail: "http 502"}, StatusServiceFault},
		{"非分类错误", errors.New("裸错误（桩）"), StatusServiceFault},
	}

	ctx := WithMeta(context.Background(), Meta{Scenario: ScenarioTimedubVerify})
	for _, tc := range cases {
		stub.set(llm.Response{}, tc.err)
		if _, err := j.Complete(ctx, simpleReq()); err == nil {
			t.Fatalf("%s：错误应被原样透出（不吞）", tc.name)
		}
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}

	rs := readRecords(t, dir)
	if len(rs) != len(cases) {
		t.Fatalf("每次调用各一条，应 %d 条，实际 %d", len(cases), len(rs))
	}
	for i, tc := range cases {
		if rs[i].Status != tc.want {
			t.Fatalf("%s：status 应为 %s，实际 %s", tc.name, tc.want, rs[i].Status)
		}
		if rs[i].Error == "" {
			t.Fatalf("%s：失败摘要不能为空（分类可以粗，证据不能丢）", tc.name)
		}
		// 失败调用拿不到 usage ⇒ 走估算（prompt 仍可估）
		if rs[i].UsageSource != UsageEstimated {
			t.Fatalf("%s：应为 estimated，实际 %s", tc.name, rs[i].UsageSource)
		}
		if rs[i].PromptTokens == 0 {
			t.Fatalf("%s：尝试发出去的输入也应计入 token（%+v）", tc.name, rs[i])
		}
		// ★ 估算 token 的成本必须标 estimated（PRD FR-4）：不能混进"实付"里对账
		if rs[i].CostSource != CostSourceEstimated {
			t.Fatalf("%s：估算成本应标 estimated，实际 %s", tc.name, rs[i].CostSource)
		}
		if rs[i].CostYuan <= 0 {
			t.Fatalf("%s：估算 token 也应折算成本（趋势完整性）: %+v", tc.name, rs[i])
		}
	}
	// 原始错误文本必须留住（不能只剩分类）
	if !strings.Contains(rs[3].Error, "裸错误") {
		t.Fatalf("非分类错误的原文应保留: %q", rs[3].Error)
	}
}

// TestMainFlow_QueueFullDoesNotBlock 队列满时丢弃并计数，**绝不阻塞调用**。
func TestMainFlow_QueueFullDoesNotBlock(t *testing.T) {
	const writerDelay = 200 * time.Millisecond
	slow := &slowWriter{delay: writerDelay}
	stub := okStub()

	rec := NewRecorder(Config{Enabled: false, Prices: testPrices()})
	// 换成"队列容量 1 + 慢写者"的 sink（生产里这是 LLM_LOG_QUEUE=1 的极端情形）
	rec.sink = newAsyncSink(slow, 1)
	t.Cleanup(rec.Close)
	j := mustWrap(t, rec, "stub-model", stub)

	ctx := context.Background()
	start := time.Now()
	for i := 0; i < 5; i++ {
		if _, err := j.Complete(ctx, simpleReq()); err != nil {
			t.Fatalf("调用失败: %v", err)
		}
	}
	// ★ 关键断言：5 次调用**不等**写盘（单条写盘就要 200ms，而调用侧只做投递）。
	if elapsed := time.Since(start); elapsed > writerDelay/2 {
		t.Fatalf("★ 调用被写盘阻塞了：5 次调用耗时 %v（单条写盘就 %v）", elapsed, writerDelay)
	}

	rec.Close() // 等写协程收尾
	st := rec.Stats()
	if st.JournalDropped == 0 {
		t.Fatalf("队列容量 1 + 慢写者，应有丢弃（stats=%+v）", st)
	}
	if st.Calls != 5 {
		t.Fatalf("★ 丢弃的是**日志**，不是计数：calls 应仍为 5，实际 %d", st.Calls)
	}
	if st.JournalWritten+st.JournalDropped != 5 {
		t.Fatalf("落盘 + 丢弃应等于投递总数：written=%d dropped=%d", st.JournalWritten, st.JournalDropped)
	}
}

// TestMainFlow_WriteFailDoesNotAffectCall 写盘失败不影响调用结果，但计数可见。
func TestMainFlow_WriteFailDoesNotAffectCall(t *testing.T) {
	fail := &errWriter{}
	stub := okStub()

	rec := NewRecorder(Config{Enabled: false, Prices: testPrices()})
	rec.sink = newAsyncSink(fail, 8)
	t.Cleanup(rec.Close)
	j := mustWrap(t, rec, "stub-model", stub)

	resp, err := j.Complete(context.Background(), simpleReq())
	if err != nil {
		t.Fatalf("★ 写盘失败不得影响调用结果，实际报错: %v", err)
	}
	if resp.PromptTokens != 812 {
		t.Fatalf("返回结果应完整透出: %+v", resp)
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("写失败也应被处理完（processed 递增），否则 flush 永远等不到同步点")
	}
	st := rec.Stats()
	if st.JournalWriteFail == 0 {
		t.Fatalf("写失败必须计数（否则日记静默停更没人知道）: %+v", st)
	}
	if st.JournalWritten != 0 {
		t.Fatalf("写失败时不应计入 written: %d", st.JournalWritten)
	}
	if st.TotalTokens == 0 || st.CostYuan == 0 {
		t.Fatal("写盘失败不得影响 token / 成本计数")
	}
}

// TestMainFlow_DailyRotation 跨天写出两个文件（按记录自身的日期，不是"当前时间"）。
func TestMainFlow_DailyRotation(t *testing.T) {
	dir := t.TempDir()
	stub := okStub()
	j, rec := newTestJournal(t, stub, dir)

	day1 := time.Date(2026, 9, 23, 23, 59, 59, 0, time.Local)
	rec.now = func() time.Time { return day1 }
	if _, err := j.Complete(context.Background(), simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}

	day2 := day1.Add(2 * time.Second) // 跨过零点
	rec.now = func() time.Time { return day2 }
	if _, err := j.Complete(context.Background(), simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	rec.Close() // 收尾（含 flush）

	f23 := filepath.Join(dir, "llm-20260923.jsonl")
	f24 := filepath.Join(dir, "llm-20260924.jsonl")
	if n := len(readDayFile(t, f23)); n != 1 {
		t.Fatalf("9/23 文件应恰好 1 条，实际 %d", n)
	}
	if n := len(readDayFile(t, f24)); n != 1 {
		t.Fatalf("9/24 文件应恰好 1 条，实际 %d", n)
	}
}

// TestMainFlow_KeepDays 保留期清理：只删过期日记，不碰其它文件。
func TestMainFlow_KeepDays(t *testing.T) {
	dir := t.TempDir()
	// 预置：过期 2 个、在保留期内 1 个，外加一个"不该被碰"的其它文件
	for _, name := range []string{"llm-20260919.jsonl", "llm-20260920.jsonl", "llm-20260922.jsonl"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("{}\n"), 0o644); err != nil {
			t.Fatalf("预置文件失败: %v", err)
		}
	}
	other := filepath.Join(dir, "keepme.txt")
	if err := os.WriteFile(other, []byte("x"), 0o644); err != nil {
		t.Fatalf("预置文件失败: %v", err)
	}

	rec := NewRecorder(Config{Enabled: true, Dir: dir, KeepDays: 3, Prices: testPrices()})
	if w := rec.SetupWarning(); w != "" {
		t.Fatalf("日记初始化降级: %s", w)
	}
	t.Cleanup(rec.Close)
	j := mustWrap(t, rec, "stub-model", okStub())

	// 以 9/23 为"今天"，保留 3 天 ⇒ 保留 9/21~9/23，删 9/19、9/20
	rec.now = func() time.Time { return time.Date(2026, 9, 23, 10, 0, 0, 0, time.Local) }
	if _, err := j.Complete(context.Background(), simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	rec.Close()

	for _, gone := range []string{"llm-20260919.jsonl", "llm-20260920.jsonl"} {
		if _, err := os.Stat(filepath.Join(dir, gone)); !os.IsNotExist(err) {
			t.Fatalf("过期日记应被清理: %s", gone)
		}
	}
	for _, kept := range []string{"llm-20260922.jsonl", "llm-20260923.jsonl"} {
		if _, err := os.Stat(filepath.Join(dir, kept)); err != nil {
			t.Fatalf("保留期内文件不该被删: %s（%v）", kept, err)
		}
	}
	if _, err := os.Stat(other); err != nil {
		t.Fatalf("★ 清理只认 llm-YYYYMMDD.jsonl 命名，不得碰其它文件: %v", err)
	}
}

// TestMainFlow_SetupDegrade 落盘初始化失败 → 降级为不落盘，但计数照常、原因可见。
func TestMainFlow_SetupDegrade(t *testing.T) {
	stub := okStub()
	// 目录位置被一个**普通文件**占住 ⇒ MkdirAll 必失败
	blocker := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatalf("预置失败: %v", err)
	}

	rec := NewRecorder(Config{Enabled: true, Dir: blocker, Prices: testPrices()})
	t.Cleanup(rec.Close)
	if rec.SetupWarning() == "" {
		t.Fatal("降级原因必须可见（否则运维不知道日志为什么没有）")
	}
	if rec.Stats().JournalEnabled {
		t.Fatal("降级后 JournalEnabled 必须为 false")
	}
	j := mustWrap(t, rec, "stub-model", stub)
	if _, err := j.Complete(context.Background(), simpleReq()); err != nil {
		t.Fatalf("降级后调用仍须正常: %v", err)
	}
	if rec.Stats().TotalTokens != 955 || rec.Stats().CostYuan == 0 {
		t.Fatalf("降级不得影响 token / 成本计数: %+v", rec.Stats())
	}

	// 未指定目录（Enabled 但 Dir 空）同样降级而非报错
	rec2 := NewRecorder(Config{Enabled: true, Dir: "  ", Prices: testPrices()})
	t.Cleanup(rec2.Close)
	if rec2.SetupWarning() == "" || rec2.Stats().JournalEnabled {
		t.Fatal("空目录应降级并给出原因")
	}

	// inner 为 nil 是**编程错误** → 必须报错（不能静默降级）
	if _, err := rec.Wrap("stub-model", nil); err == nil {
		t.Fatal("inner 为 nil 应返回错误")
	}
}

// TestMainFlow_ParseSwitch LLM_LOG 取值语义：**常见关闭写法都必须是"关"**。
//
// ★ 这里断言的重点不是"能解析"，而是"不会把用户以为的关判成开"——
// 陷阱式默认值（以为关了其实还开着）比噪声危险得多。
func TestMainFlow_ParseSwitch(t *testing.T) {
	on := []string{"", "on", "ON", "true", "TRUE", "yes", "y", "1", " on "}
	for _, v := range on {
		got, warn := ParseSwitch(v)
		if !got || warn != "" {
			t.Fatalf("LLM_LOG=%q 应解析为「落盘开启」且无告警，实际 enabled=%v warn=%q", v, got, warn)
		}
	}
	off := []string{"off", "OFF", "false", "False", "no", "n", "0", " off "}
	for _, v := range off {
		got, warn := ParseSwitch(v)
		if got || warn != "" {
			t.Fatalf("LLM_LOG=%q 应解析为「停落盘」且无告警，实际 enabled=%v warn=%q", v, got, warn)
		}
	}
	// 真正无法识别的取值 → 按默认（开）处理，但**必须**给出告警（不静默）
	if got, warn := ParseSwitch("yep"); !got || warn == "" {
		t.Fatalf("无法识别的取值应按默认开启并告警，实际 enabled=%v warn=%q", got, warn)
	}
}

// TestMainFlow_EstimateTokens 估算器：单调 + 量级符合"4 字符/1 token、CJK 1 字符/1 token"。
func TestMainFlow_EstimateTokens(t *testing.T) {
	cases := []struct {
		in   string
		want int
	}{
		{"", 0},
		{"abcd", 1},
		{"abcde", 2},
		{"番茄炒蛋", 4},
		{"abc番茄", 3}, // 3/4→1 + 2
	}
	for _, tc := range cases {
		if got := EstimateTokens(tc.in); got != tc.want {
			t.Fatalf("EstimateTokens(%q) = %d，期望 %d", tc.in, got, tc.want)
		}
	}
	// 单调性：逐字符增长，估算值不得下降（这是"看趋势"能成立的前提）
	s := "番茄炒蛋 abcd 1234 红烧狮子头"
	prev := 0
	for i := 1; i <= len(s); i++ {
		got := EstimateTokens(s[:i])
		if got < prev {
			t.Fatalf("估算非单调：%q 处 %d < 前值 %d", s[:i], got, prev)
		}
		prev = got
	}
}

// ============================================================================
// 成本层
// ============================================================================

// TestMainFlow_CostPricing 三种口径各归其位：billed / estimated / unpriced（PRD FR-2/4 + EX-2）。
func TestMainFlow_CostPricing(t *testing.T) {
	dir := t.TempDir()
	stub := okStub()
	j, rec := newTestJournal(t, stub, dir)
	ctx := WithMeta(context.Background(), Meta{Scenario: ScenarioDirecting})

	// ① 服务端 usage → billed
	if _, err := j.Complete(ctx, simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	// ② 无 usage 的成功调用 → estimated（服务端返了内容但没给 usage）
	stub.set(llm.Response{Content: "纯文本输出", Model: "stub-model"}, nil)
	if _, err := j.Complete(ctx, simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}

	rs := readRecords(t, dir)
	if len(rs) != 2 {
		t.Fatalf("应有 2 条记录，实际 %d", len(rs))
	}
	if rs[0].CostSource != CostSourceBilled || rs[1].CostSource != CostSourceEstimated {
		t.Fatalf("口径错误: %s / %s", rs[0].CostSource, rs[1].CostSource)
	}
	if rs[1].CostYuan <= 0 {
		t.Fatalf("估算口径也应折出金额（否则趋势图画不出来）: %+v", rs[1])
	}

	// ③ 模型无单价 → 成本 0 + unpriced（EX-2），且计入告警指标
	noPrice := NewRecorder(Config{Enabled: true, Dir: t.TempDir(),
		Prices: &PriceTable{Models: map[string]ModelPrice{"other-model": {Rate: Rate{Input: 1, Output: 1}}}}})
	t.Cleanup(noPrice.Close)
	jn := mustWrap(t, noPrice, "stub-model", okStub())
	if _, err := jn.Complete(ctx, simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if !noPrice.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}
	rn := readRecords(t, noPrice.dir)
	if len(rn) != 1 || rn[0].CostSource != CostSourceUnpriced || rn[0].CostYuan != 0 {
		t.Fatalf("缺单价应记 0 + unpriced，实际 %+v", rn)
	}
	if noPrice.Stats().UnpricedCalls != 1 {
		t.Fatalf("缺单价调用数应可观测（EX-2 告警依据）: %+v", noPrice.Stats())
	}
	// ★ token 仍然要记全：价格缺失不该让 token 账也一起消失
	if rn[0].TotalTokens != 955 {
		t.Fatalf("缺单价时 token 仍须完整记录: %+v", rn[0])
	}
}

// TestMainFlow_PriceLookup 单价查找：精确 / 忽略大小写 / **最长前缀**。
func TestMainFlow_PriceLookup(t *testing.T) {
	tbl := &PriceTable{Models: map[string]ModelPrice{
		"qwen3.8-flash":          {Rate: Rate{Input: 1, Output: 2}},
		"qwen3.8-flash-thinking": {Rate: Rate{Input: 3, Output: 6}},
	}}
	// 服务端常回带日期快照名 → 基名前缀应命中
	cases := []struct {
		model string
		want  float64
	}{
		{"qwen3.8-flash", 1},
		{"QWEN3.8-FLASH", 1},
		{"qwen3.8-flash-2025-04-28", 1},
		{"qwen3.8-flash-thinking", 3},            // 精确命中更具体的
		{"qwen3.8-flash-thinking-2025-04-28", 3}, // ★ 最长前缀：不能落回普通 flash
		{"qwen3.8-omni-flash", 0},                // 未配置
	}
	for _, tc := range cases {
		p, ok := tbl.Price(tc.model)
		if tc.want == 0 {
			if ok {
				t.Fatalf("%s 不该命中任何单价", tc.model)
			}
			continue
		}
		if !ok || p.Input != tc.want {
			t.Fatalf("%s 应命中 input=%v，实际 ok=%v p=%+v", tc.model, tc.want, ok, p)
		}
	}
	// 空表 / nil 表不得 panic
	if _, ok := (*PriceTable)(nil).Price("x"); ok {
		t.Fatal("nil 表应返回未命中")
	}
	if _, ok := (&PriceTable{}).Price("x"); ok {
		t.Fatal("空表应返回未命中")
	}
}

// TestMainFlow_PricePersist 单价热更：文件载入 → 落盘 → 重新载入，历史成本不受影响。
func TestMainFlow_PricePersist(t *testing.T) {
	dir := t.TempDir()
	pricePath := filepath.Join(dir, "llm-prices.json")

	rec := NewRecorder(Config{Enabled: false, PriceFile: pricePath})
	t.Cleanup(rec.Close)
	if rec.PriceWarning() == "" {
		t.Fatal("文件不存在时应明确告警「用的是内置示例单价」")
	}
	if rec.Prices() == nil || len(rec.Prices().PricedModels()) == 0 {
		t.Fatal("缺文件时应回退到内置示例表（否则看板全是 0）")
	}

	// 保存一份真实单价
	want := &PriceTable{Verified: true, Models: map[string]ModelPrice{
		"qwen3.8-flash": {Rate: Rate{Input: 0.5, Output: 1.5}},
	}}
	if err := rec.SavePrices(want); err != nil {
		t.Fatalf("保存单价失败: %v", err)
	}
	if _, err := os.Stat(pricePath); err != nil {
		t.Fatalf("单价文件应已写出: %v", err)
	}
	if rec.PriceWarning() != "" {
		t.Fatalf("保存成功后不该再有告警: %s", rec.PriceWarning())
	}
	if p, ok := rec.Prices().Price("qwen3.8-flash"); !ok || p.Input != 0.5 {
		t.Fatalf("内存表应已生效: %+v", p)
	}
	if !rec.Prices().Verified || rec.Prices().UpdatedAt == "" {
		t.Fatalf("应记录核对状态与更新时间: %+v", rec.Prices())
	}

	// 另一个进程视角重新载入 → 读到同一份
	rec2 := NewRecorder(Config{Enabled: false, PriceFile: pricePath})
	t.Cleanup(rec2.Close)
	if rec2.PriceWarning() != "" {
		t.Fatalf("合法单价文件不该告警: %s", rec2.PriceWarning())
	}
	if p, ok := rec2.Prices().Price("qwen3.8-flash"); !ok || p.Output != 1.5 {
		t.Fatalf("重新载入应读到落盘值: %+v", p)
	}

	// 非法单价（负价）必须被拒，且不覆盖已生效的表
	bad := &PriceTable{Models: map[string]ModelPrice{"x": {Rate: Rate{Input: -1}}}}
	if err := rec.SavePrices(bad); err == nil {
		t.Fatal("负单价应被拒绝")
	}
	if p, ok := rec.Prices().Price("qwen3.8-flash"); !ok || p.Input != 0.5 {
		t.Fatalf("★ 非法保存不得污染当前生效表: %+v", p)
	}

	// ★ 历史成本不随改价变动（PRD §七 数据）
	jrec := NewRecorder(Config{Enabled: true, Dir: t.TempDir(), Prices: &PriceTable{
		Verified: true, Models: map[string]ModelPrice{"stub-model": {Rate: Rate{Input: 2, Output: 4}}}}})
	t.Cleanup(jrec.Close)
	j := mustWrap(t, jrec, "stub-model", okStub())
	if _, err := j.Complete(context.Background(), simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	jrec.Close()
	before := readRecords(t, jrec.dir)
	if len(before) != 1 || before[0].CostYuan != 2.196 {
		t.Fatalf("首次记账异常: %+v", before)
	}
	// 改价（内存表整体替换）→ 已落盘记录的金额与单价快照不变
	jrec.SetPrices(&PriceTable{Verified: true, Models: map[string]ModelPrice{"stub-model": {Rate: Rate{Input: 99, Output: 99}}}})
	after := readRecords(t, jrec.dir)
	if after[0].CostYuan != 2.196 || after[0].PriceInPerKTok != 2 {
		t.Fatalf("★ 改价不得改写历史成本: %+v", after[0])
	}
}

// ============================================================================
// 看板数据层
// ============================================================================

// seedRecords 往指定日期文件追加记录（模拟"历史数据"，避免依赖真实调用）。
func seedRecords(t *testing.T, dir string, recs []Record) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("建目录失败: %v", err)
	}
	byDay := map[string][][]byte{}
	for _, r := range recs {
		if len(r.TS) < 10 {
			t.Fatalf("预置记录缺 ts: %+v", r)
		}
		b, err := json.Marshal(r)
		if err != nil {
			t.Fatalf("序列化预置记录失败: %v", err)
		}
		byDay[r.TS[:10]] = append(byDay[r.TS[:10]], b)
	}
	for day, lines := range byDay {
		path := filepath.Join(dir, "llm-"+strings.ReplaceAll(day, "-", "")+".jsonl")
		f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatalf("打开预置文件失败: %v", err)
		}
		for _, b := range lines {
			if _, err := f.Write(append(b, '\n')); err != nil {
				f.Close()
				t.Fatalf("写预置记录失败: %v", err)
			}
		}
		f.Close()
	}
}

// mkRec 造一条记录（成本按 2/4 元/千 token 手算，便于断言）。
func mkRec(day string, hour int, scenario, model string, prompt, comp int) Record {
	cost := roundMicro(float64(prompt)*2/1000 + float64(comp)*4/1000)
	return Record{
		TS:               fmt.Sprintf("%sT%02d:00:00.000+08:00", day, hour),
		Scenario:         scenario,
		ModelReq:         model,
		ModelResp:        model,
		Status:           StatusOK,
		UsageSource:      UsageServer,
		PromptTokens:     prompt,
		CompletionTokens: comp,
		TotalTokens:      prompt + comp,
		CostYuan:         cost,
		CostSource:       CostSourceBilled,
		PriceInPerKTok:   2,
		PriceOutPerKTok:  4,
		Messages:         []Message{llm.Text(llm.RoleUser, "x")},
		Output:           "y",
	}
}

// TestMainFlow_QueryFilterPaging 历史列表：筛选 + 时间倒序 + 分页（PRD FR-6）。
func TestMainFlow_QueryFilterPaging(t *testing.T) {
	dir := t.TempDir()
	seedRecords(t, dir, []Record{
		mkRec("2026-10-19", 9, ScenarioTimedubExtract, "qwen3.8-flash", 1000, 100),
		mkRec("2026-10-19", 10, ScenarioTimedubMix, "qwen3.8-flash", 500, 50),
		mkRec("2026-10-19", 11, ScenarioDirecting, "qwen3.8-omni-flash", 4000, 800),
		mkRec("2026-10-20", 9, ScenarioTimedubExtract, "qwen3.8-flash", 1000, 100),
	})

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)

	// ① 全量 + 分页：时间倒序（10-20 在 10-19 前面）
	all, err := rec.List(Filter{PageSize: 2})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if all.Total != 4 || len(all.Items) != 2 {
		t.Fatalf("分页异常: total=%d items=%d", all.Total, len(all.Items))
	}
	if !strings.HasPrefix(all.Items[0].TS, "2026-10-20") {
		t.Fatalf("应按时间倒序（最新在前），实际首条 %s", all.Items[0].TS)
	}
	page2, err := rec.List(Filter{PageSize: 2, Page: 2})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if len(page2.Items) != 2 || !strings.HasPrefix(page2.Items[0].TS, "2026-10-19") {
		t.Fatalf("第 2 页应从 10-19 开始: %+v", page2.Items)
	}

	// ② 按场景筛选
	byScen, err := rec.List(Filter{Scenario: ScenarioTimedubExtract})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if byScen.Total != 2 {
		t.Fatalf("按场景筛选应为 2 条，实际 %d", byScen.Total)
	}
	for _, it := range byScen.Items {
		if it.Scenario != ScenarioTimedubExtract {
			t.Fatalf("筛选漏了别的场景: %+v", it)
		}
	}

	// ③ 按模型筛选（resp 或 req 命中都算）
	byModel, err := rec.List(Filter{Model: "qwen3.8-omni-flash"})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if byModel.Total != 1 || byModel.Items[0].CostYuan != 11.2 {
		t.Fatalf("按模型筛选异常: %+v", byModel.Items)
	}

	// ④ 按日期区间筛选（含首含尾）
	from := time.Date(2026, 10, 20, 0, 0, 0, 0, time.Local)
	filtered, err := rec.List(Filter{From: from})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if filtered.Total != 1 {
		t.Fatalf("按日期筛选应为 1 条，实际 %d", filtered.Total)
	}

	// ⑤ 列表项**不得**带输入输出全文（否则一页就能推几百 KB）
	raw, err := json.Marshal(all.Items[0])
	if err != nil {
		t.Fatalf("序列化失败: %v", err)
	}
	if bytes.Contains(raw, []byte("messages")) || bytes.Contains(raw, []byte("\"output\"")) {
		t.Fatalf("列表摘要不该包含全文: %s", raw)
	}

	// ⑥ 分页参数收敛：页大小超上限截到 100
	if got := (Filter{PageSize: 9999}).normalize().PageSize; got != MaxPageSize {
		t.Fatalf("页大小应截到 %d，实际 %d", MaxPageSize, got)
	}
}

// TestMainFlow_Overview 总览：今日 / 本周 / 本月 + 按场景 / 按模型分布（PRD FR-5）。
func TestMainFlow_Overview(t *testing.T) {
	dir := t.TempDir()
	// 以 2026-10-22（周四）为"今天" ⇒ 本周 = 10-19 ~ 10-22，本月 = 10-01 起
	seedRecords(t, dir, []Record{
		mkRec("2026-09-30", 9, ScenarioTimedubExtract, "qwen3.8-flash", 1000, 0),  // 上个月
		mkRec("2026-10-01", 9, ScenarioTimedubExtract, "qwen3.8-flash", 500, 0),   // 本月、非本周
		mkRec("2026-10-19", 9, ScenarioTimedubMix, "qwen3.8-flash", 800, 0),       // 本月、本周
		mkRec("2026-10-22", 9, ScenarioDirecting, "qwen3.8-omni-flash", 1000, 0),  // 今天
		mkRec("2026-10-22", 10, ScenarioDirecting, "qwen3.8-omni-flash", 1000, 0), // 今天
	})

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)
	now := time.Date(2026, 10, 22, 15, 0, 0, 0, time.Local)

	ov, err := rec.Overview(now, "month")
	if err != nil {
		t.Fatalf("总览失败: %v", err)
	}
	if ov.Today.Calls != 2 {
		t.Fatalf("今日应 2 次调用，实际 %d", ov.Today.Calls)
	}
	if ov.Week.Calls != 3 {
		t.Fatalf("本周（10-19 起）应 3 次，实际 %d", ov.Week.Calls)
	}
	if ov.Month.Calls != 4 {
		t.Fatalf("本月应 4 次（9/30 不算），实际 %d", ov.Month.Calls)
	}
	// 成本（2 元/千 token 输入）：
	//   今日 = 2×1000×2/1000 = 4.0；本周 = 1.6+4.0 = 5.6；本月 = 1.0+1.6+4.0 = 6.6
	if diff := ov.Today.CostYuan - 4.0; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("今日成本应为 4.0，实际 %v", ov.Today.CostYuan)
	}
	if diff := ov.Week.CostYuan - 5.6; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("本周成本应为 5.6，实际 %v", ov.Week.CostYuan)
	}
	if diff := ov.Month.CostYuan - 6.6; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("本月成本应为 6.6，实际 %v", ov.Month.CostYuan)
	}
	if ov.RangeKey != "month" || ov.From != "2026-10-01" || ov.To != "2026-10-22" {
		t.Fatalf("区间口径异常: %s %s~%s", ov.RangeKey, ov.From, ov.To)
	}
	// 分布：directing 最烧钱，必须排第一
	if len(ov.ByScenario) != 3 {
		t.Fatalf("本月应 3 个场景桶（不含 9 月），实际 %d: %+v", len(ov.ByScenario), ov.ByScenario)
	}
	if ov.ByScenario[0].Key != ScenarioDirecting || ov.ByScenario[0].Calls != 2 {
		t.Fatalf("按场景降序异常: %+v", ov.ByScenario[0])
	}
	if len(ov.ByModel) != 2 {
		t.Fatalf("应 2 个模型桶，实际 %+v", ov.ByModel)
	}

	// "all" 口径应把 9 月也纳进来
	ovAll, err := rec.Overview(now, "all")
	if err != nil {
		t.Fatalf("总览失败: %v", err)
	}
	if ovAll.Range.Calls != 5 || ovAll.From != "" {
		t.Fatalf("all 口径应含全部 5 条且无下界: calls=%d from=%q", ovAll.Range.Calls, ovAll.From)
	}

	// 无法识别的 range → 按月度口径（不静默变全量）
	ovBad, err := rec.Overview(now, "垃圾值")
	if err != nil {
		t.Fatalf("总览失败: %v", err)
	}
	if ovBad.RangeKey != "month" || ovBad.Range.Calls != 4 {
		t.Fatalf("非法 range 应按月度处理: key=%s calls=%d", ovBad.RangeKey, ovBad.Range.Calls)
	}

	// 空目录：不得报错，全部 0
	emptyRec := NewRecorder(Config{Enabled: true, Dir: filepath.Join(t.TempDir(), "nope"), Prices: testPrices()})
	t.Cleanup(emptyRec.Close)
	ovEmpty, err := emptyRec.Overview(now, "month")
	if err != nil {
		t.Fatalf("空目录总览不该报错: %v", err)
	}
	if ovEmpty.Month.Calls != 0 || len(ovEmpty.ByScenario) != 0 {
		t.Fatalf("空目录应全 0: %+v", ovEmpty)
	}
}

// TestMainFlow_DailyTrend 逐日趋势：一次扫描按自然日分桶 + 日期升序 + 区间裁剪。
func TestMainFlow_DailyTrend(t *testing.T) {
	dir := t.TempDir()
	// 三天数据，其中 10-21 两条（验证同日累加）
	withPrompt := func(r Record, p string) Record {
		r.Prompt = p
		return r
	}
	seedRecords(t, dir, []Record{
		withPrompt(mkRec("2026-10-19", 9, ScenarioTimedubExtract, "stub-model", 1000, 0), "pA"),
		withPrompt(mkRec("2026-10-20", 9, ScenarioTimedubMix, "stub-model", 500, 0), "pA"),
		withPrompt(mkRec("2026-10-21", 9, ScenarioDirecting, "omni-model", 1000, 0), "pB"),
		withPrompt(mkRec("2026-10-21", 10, ScenarioDirecting, "omni-model", 1000, 0), "pB"),
	})

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)

	from := time.Date(2026, 10, 19, 0, 0, 0, 0, time.Local)
	to := time.Date(2026, 10, 21, 0, 0, 0, 0, time.Local)
	days, truncated, err := rec.Daily(from, to)
	if err != nil {
		t.Fatalf("逐日聚合失败: %v", err)
	}
	if truncated {
		t.Fatalf("数据量很小，不该触顶")
	}
	if len(days) != 3 {
		t.Fatalf("应 3 天，实际 %d: %+v", len(days), days)
	}
	// 日期必须升序（趋势图的横轴）
	if days[0].Key != "2026-10-19" || days[2].Key != "2026-10-21" {
		t.Fatalf("应日期升序: %+v", days)
	}
	// 10-19：1000 tok × 2 / 1000 = 2.0；10-21 两条：2.0 × 2 = 4.0
	//（mkRec 按 2/4 元每千 token 记账，与模型名无关，故不能按 omni 的 10 元算）
	if diff := days[0].CostYuan - 2.0; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("10-19 成本应为 2.0，实际 %v", days[0].CostYuan)
	}
	if diff := days[2].CostYuan - 4.0; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("10-21 成本应为 4.0，实际 %v", days[2].CostYuan)
	}
	if days[2].Calls != 2 {
		t.Fatalf("10-21 应 2 次调用，实际 %d", days[2].Calls)
	}

	// 区间裁剪：只取 10-20 ~ 10-21，19 号不得出现
	days2, _, err := rec.Daily(
		time.Date(2026, 10, 20, 0, 0, 0, 0, time.Local),
		time.Date(2026, 10, 21, 0, 0, 0, 0, time.Local),
	)
	if err != nil {
		t.Fatalf("逐日聚合失败: %v", err)
	}
	if len(days2) != 2 || days2[0].Key != "2026-10-20" {
		t.Fatalf("区间裁剪异常: %+v", days2)
	}

	// 空目录：返回空切片而不是报错
	emptyRec := NewRecorder(Config{Enabled: true, Dir: filepath.Join(t.TempDir(), "nope"), Prices: testPrices()})
	t.Cleanup(emptyRec.Close)
	empty, _, err := emptyRec.Daily(from, to)
	if err != nil {
		t.Fatalf("空目录不该报错: %v", err)
	}
	if len(empty) != 0 {
		t.Fatalf("空目录应为空: %+v", empty)
	}
}

// TestMainFlow_OverviewByPrompt 提示词版本分布：只统计带指纹的，且按成本降序。
func TestMainFlow_OverviewByPrompt(t *testing.T) {
	dir := t.TempDir()
	withPrompt := func(r Record, p string) Record {
		r.Prompt = p
		return r
	}
	seedRecords(t, dir, []Record{
		withPrompt(mkRec("2026-10-22", 9, ScenarioDirecting, "stub-model", 1000, 0), "fp-aaa"),
		withPrompt(mkRec("2026-10-22", 10, ScenarioDirecting, "stub-model", 100, 0), "fp-bbb"),
		mkRec("2026-10-22", 11, ScenarioDirecting, "stub-model", 1000, 0), // 无指纹
	})

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)
	now := time.Date(2026, 10, 22, 15, 0, 0, 0, time.Local)

	ov, err := rec.Overview(now, "today")
	if err != nil {
		t.Fatalf("总览失败: %v", err)
	}
	if ov.Range.Calls != 3 {
		t.Fatalf("今日应 3 次调用，实际 %d", ov.Range.Calls)
	}
	if len(ov.ByPrompt) != 2 {
		t.Fatalf("应 2 个提示词桶（无指纹的不计入），实际 %+v", ov.ByPrompt)
	}
	// 降序：fp-aaa（1000 tok）在 fp-bbb（100 tok）前面
	if ov.ByPrompt[0].Key != "fp-aaa" || ov.ByPrompt[0].CostYuan != 2.0 {
		t.Fatalf("提示词桶异常: %+v", ov.ByPrompt)
	}

	// 列表摘要也要带上指纹（否则点进去只能看到「场景=directing」）
	res, err := rec.List(Filter{From: now, To: now})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	found := false
	for _, it := range res.Items {
		if it.Prompt == "fp-aaa" {
			found = true
		}
	}
	if !found {
		t.Fatalf("列表摘要缺 prompt 字段: %+v", res.Items)
	}
}

// TestMainFlow_ExportCSV 导出：BOM + 表头 + 行数 + 筛选生效（PRD FR-7）。
func TestMainFlow_ExportCSV(t *testing.T) {
	dir := t.TempDir()
	seedRecords(t, dir, []Record{
		mkRec("2026-10-21", 9, ScenarioTimedubExtract, "qwen3.8-flash", 1000, 100),
		mkRec("2026-10-22", 9, ScenarioDirecting, "qwen3.8-omni-flash", 2000, 200),
	})
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)

	var buf bytes.Buffer
	n, err := rec.ExportCSV(&buf, Filter{})
	if err != nil {
		t.Fatalf("导出失败: %v", err)
	}
	if n != 2 {
		t.Fatalf("应导出 2 行，实际 %d", n)
	}
	out := buf.String()
	if !strings.HasPrefix(out, "\ufeff") {
		t.Fatal("CSV 必须带 UTF-8 BOM（否则 Excel 打开中文乱码，对账等于没导出）")
	}
	rd := csv.NewReader(strings.NewReader(strings.TrimPrefix(out, "\ufeff")))
	rows, err := rd.ReadAll()
	if err != nil {
		t.Fatalf("CSV 解析失败: %v", err)
	}
	if len(rows) != 3 {
		t.Fatalf("应为 表头+2 行，实际 %d 行", len(rows))
	}
	if len(rows[0]) != len(csvHeader) {
		t.Fatalf("表头列数应为 %d，实际 %d", len(csvHeader), len(rows[0]))
	}
	// 倒序：最新的 directing 在前
	if rows[1][3] != ScenarioDirecting {
		t.Fatalf("导出应按时间倒序，实际首行场景 %s", rows[1][3])
	}
	// 成本列可复算：2000×2/1000 + 200×4/1000 = 4.8
	if rows[1][15] != "4.800000" {
		t.Fatalf("成本列应可复算，实际 %s", rows[1][15])
	}

	// 筛选后导出
	var buf2 bytes.Buffer
	n2, err := rec.ExportCSV(&buf2, Filter{Scenario: ScenarioTimedubExtract})
	if err != nil {
		t.Fatalf("导出失败: %v", err)
	}
	if n2 != 1 || !strings.Contains(buf2.String(), ScenarioTimedubExtract) ||
		strings.Contains(buf2.String(), ScenarioDirecting) {
		t.Fatalf("筛选导出异常: n=%d\n%s", n2, buf2.String())
	}
}

// TestMainFlow_UnknownScenario 未标注调用落 unknown 桶（PRD EX-3：可观测性缺口）。
func TestMainFlow_UnknownScenario(t *testing.T) {
	dir := t.TempDir()
	stub := okStub()
	j, rec := newTestJournal(t, stub, dir)

	// 不打标注
	if _, err := j.Complete(context.Background(), simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}
	rs := readRecords(t, dir)
	if len(rs) != 1 || rs[0].Scenario != ScenarioUnknown {
		t.Fatalf("未标注应落 unknown（不能落空串，否则聚合漏桶）: %+v", rs)
	}
	if rec.Stats().CallsByScenario[ScenarioUnknown] != 1 {
		t.Fatalf("unknown 应可观测: %+v", rec.Stats().CallsByScenario)
	}
	// 枚举完整性：PRD §4.3 的 7 个场景必须都在表里
	want := []string{
		ScenarioStoryboardParse, ScenarioDirecting, ScenarioCharacterPrompt,
		ScenarioTimedubExtract, ScenarioTimedubPrompt, ScenarioTimedubMix, ScenarioTimedubVerify,
	}
	for _, w := range want {
		if !IsKnownScenario(w) {
			t.Fatalf("场景枚举缺 %s", w)
		}
	}
	if !IsKnownScenario(ScenarioUnknown) {
		t.Fatal("unknown 也应在枚举内（它是合法兜底值）")
	}
	if IsKnownScenario("timedub-extract") {
		t.Fatal("同义变体不得被当作合法场景（否则聚合会裂桶）")
	}
}

// TestMainFlow_ShippedPriceFile 仓库里的 config/llm-prices.json 必须**永远可解析**、
// 且覆盖项目实际在用的模型。
//
// ★ 为什么值得一条常驻测试：单价文件是手写 JSON，一旦写坏一个逗号，
//
//	运行期只是"告警 + 回退内置表"，服务照跑 —— 于是没人会发现线上一直在按
//	另一套价格记账。把这件事挡在测试里，比事后对账查三天便宜得多。
func TestMainFlow_ShippedPriceFile(t *testing.T) {
	path := filepath.Join("..", "..", "config", "llm-prices.json")
	if _, err := os.Stat(path); err != nil {
		t.Skip("仓库未提供 config/llm-prices.json，跳过（单包测试仍可独立运行）")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("读取单价文件失败: %v", err)
	}
	tbl, err := ParsePriceTable(b)
	if err != nil {
		t.Fatalf("★ 仓库内单价文件不可解析（线上会静默回退内置表）: %v", err)
	}

	// 项目两个客户端实际在用的模型（装配时传入）
	for _, m := range []string{"deepseek-flash", "qwen3.8-flash", "qwen3.8-omni-flash"} {
		p, ok := tbl.Price(m)
		if !ok || !p.Priced() {
			t.Fatalf("★ 在用模型 %s 缺单价（成本会被记成 0）", m)
		}
	}
	// 服务端常回带日期后缀的快照名，配置写基名即可命中
	if p, ok := tbl.Price("qwen3.8-flash-2026-09-02"); !ok || !p.Priced() {
		t.Fatalf("带日期后缀的模型名应前缀命中: ok=%v p=%+v", ok, p)
	}
	// 语音合成模型（BAILIAN_MODEL 默认值）也必须配单价，否则 TTS 成本全 0
	for _, m := range []string{"cosyvoice-v3.5-plus"} {
		p, ok := tbl.TTSRate(m)
		if !ok || !p.Priced() {
			t.Fatalf("★ 在用语音模型 %s 缺单价（TTS 成本会被记成 0）", m)
		}
	}

	// 单价量级合理性：元/千 token 落到「0.0001 ~ 1」之外基本是单位填错了
	// （最常见的错法：把定价页的「元/百万」直接抄进来，会大 1000 倍）
	for _, m := range tbl.PricedModels() {
		p, _ := tbl.Price(m)
		for name, v := range map[string]float64{"input": p.Input, "output": p.Output} {
			if v <= 0 {
				continue
			}
			// 下界取 1e-5：缓存命中价可以低到 0.02 元/百万 = 0.00002 元/千
			if v < 1e-5 {
				t.Fatalf("模型 %s 的 %s 单价 %v 过小，检查单位（元/千 token）", m, name, v)
			}
			if v > 1 {
				t.Fatalf("模型 %s 的 %s 单价 %v 过大，疑似把「元/百万 token」直接抄了进来", m, name, v)
			}
		}
	}
}

// ============================================================================
// 分时计价 + 缓存命中计价（DeepSeek 口径）
// ============================================================================

// deepseekPriceJSON 真实的 DeepSeek 计价结构（元/千 token）。
const deepseekPriceJSON = `{
  "verified": true,
  "schedules": {
    "deepseek": {
      "weekdays": ["mon","tue","wed","thu","fri"],
      "peak_hours": ["09:00-12:00","14:00-18:00"],
      "holidays": ["2026-10-01"]
    }
  },
  "models": {
    "deepseek-flash": {
      "input": 0.002,
      "input_cache_hit": 0.00004,
      "output": 0.008,
      "offpeak": { "input": 0.001, "input_cache_hit": 0.00002, "output": 0.004 },
      "schedule": "deepseek"
    }
  }
}`

func mustParsePrices(t *testing.T, raw string) *PriceTable {
	t.Helper()
	tbl, err := ParsePriceTable([]byte(raw))
	if err != nil {
		t.Fatalf("解析单价表失败: %v", err)
	}
	return tbl
}

// TestMainFlow_PeakOffpeak 分时计价：高峰/午休/收盘后/周末/节假日 各归其档。
//
// ★ 这条测试的价值在于"边界"：18:00 整是空闲（左闭右开），
//
//	节假日整天空闲（DeepSeek 明确排除法定节假日）。边界写错不会报错，
//	只会让某些时段的账悄悄多一倍。
func TestMainFlow_PeakOffpeak(t *testing.T) {
	tbl := mustParsePrices(t, deepseekPriceJSON)

	// 2026-10-21 是周三；10-19 是周一，故 10-21 为周三
	at := func(day, hour, min int) time.Time {
		return time.Date(2026, 10, day, hour, min, 0, 0, time.Local)
	}
	cases := []struct {
		name string
		ts   time.Time
		want string
	}{
		{"周三 10:00 高峰", at(21, 10, 0), PriceTierStandard},
		{"周三 08:59 空闲", at(21, 8, 59), PriceTierOffpeak},
		{"周三 12:00 午休空闲", at(21, 12, 0), PriceTierOffpeak},
		{"周三 13:59 午休空闲", at(21, 13, 59), PriceTierOffpeak},
		{"周三 14:00 高峰", at(21, 14, 0), PriceTierStandard},
		{"周三 17:59 高峰", at(21, 17, 59), PriceTierStandard},
		{"周三 18:00 收盘空闲（右开区间）", at(21, 18, 0), PriceTierOffpeak},
		{"周六 10:00 空闲", at(24, 10, 0), PriceTierOffpeak},
		{"周四 10-01 节假日空闲", at(1, 10, 0), PriceTierOffpeak},
	}
	for _, tc := range cases {
		_, tier, ok := tbl.CostAt("deepseek-flash", 1000, 400, 100, tc.ts)
		if !ok {
			t.Fatalf("%s：应命中单价", tc.name)
		}
		if tier != tc.want {
			t.Fatalf("%s：档位应为 %s，实际 %s", tc.name, tc.want, tier)
		}
	}

	// 成本手算（高峰）：未命中 600×0.002/1000 + 命中 400×0.00004/1000 + 输出 100×0.008/1000
	//                     = 0.0012 + 0.000016 + 0.0008 = 0.002016
	peak, _, _ := tbl.CostAt("deepseek-flash", 1000, 400, 100, at(21, 10, 0))
	if diff := peak - 0.002016; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("高峰成本应为 0.002016，实际 %v", peak)
	}
	// 空闲价恰好是高峰的一半（厂商口径：空闲=高峰的一半）
	off, _, _ := tbl.CostAt("deepseek-flash", 1000, 400, 100, at(21, 20, 0))
	if diff := off - 0.001008; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("空闲成本应为 0.001008，实际 %v", off)
	}

	// 零值时刻 = 按标准价（给"只想问价目"的调用方）
	if _, tier, _ := tbl.RateFor("deepseek-flash", time.Time{}); tier != PriceTierStandard {
		t.Fatalf("零值时刻应按标准价，实际 %s", tier)
	}
}

// TestMainFlow_CacheHitPricing 缓存命中单独计价；未配置缓存价时按标准输入价（上界）。
func TestMainFlow_CacheHitPricing(t *testing.T) {
	// ① 配了缓存价：1000 输入全部命中
	tbl := mustParsePrices(t, deepseekPriceJSON)
	allHit, _, _ := tbl.CostAt("deepseek-flash", 1000, 1000, 0, time.Date(2026, 10, 21, 10, 0, 0, 0, time.Local))
	if diff := allHit - 0.00004; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("全命中应为 1000×0.00004/1000=0.00004，实际 %v", allHit)
	}
	// 与全未命中对比：差 50 倍（0.002 vs 0.00004），说明命中列不是装饰
	allMiss, _, _ := tbl.CostAt("deepseek-flash", 1000, 0, 0, time.Date(2026, 10, 21, 10, 0, 0, 0, time.Local))
	if diff := allMiss - 0.002; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("全未命中应为 0.002，实际 %v", allMiss)
	}

	// ② 没配缓存价（如千问）→ 命中部分按标准输入价，即偏高的上界
	plain := mustParsePrices(t, `{"models":{"m":{"input":2,"output":4}}}`)
	c1, _, _ := plain.CostAt("m", 1000, 500, 0, time.Time{})
	c2, _, _ := plain.CostAt("m", 1000, 0, 0, time.Time{})
	if c1 != c2 || c1 != 2 {
		t.Fatalf("未配缓存价时命中/未命中应同价（上界口径）: hit=%v miss=%v", c1, c2)
	}

	// ③ 命中数超过输入总数时不得算出负数（厂商口径异常兜底）
	c3, _, _ := plain.CostAt("m", 1000, 5000, 0, time.Time{})
	if c3 < 0 || c3 != 2 {
		t.Fatalf("命中数越界应按输入上限截断，实际 %v", c3)
	}
}

// TestMainFlow_PriceTableValidation 单价表校验：宁可启动报错，也不要带着脏配置算账。
func TestMainFlow_PriceTableValidation(t *testing.T) {
	bad := []struct {
		name string
		raw  string
	}{
		{"offpeak 无 schedule（空闲价永不生效）", `{"models":{"m":{"input":1,"output":2,"offpeak":{"input":0.5,"output":1}}}}`},
		{"引用不存在的时段表", `{"models":{"m":{"input":1,"output":2,"offpeak":{"input":0.5,"output":1},"schedule":"nope"}}}`},
		{"peak_hours 格式错", `{"schedules":{"s":{"peak_hours":["9-12"]}},"models":{"m":{"input":1,"output":2,"offpeak":{"input":0.5,"output":1},"schedule":"s"}}}`},
		{"peak_hours 倒序", `{"schedules":{"s":{"peak_hours":["12:00-09:00"]}},"models":{"m":{"input":1,"output":2,"offpeak":{"input":0.5,"output":1},"schedule":"s"}}}`},
		{"weekday 非法", `{"schedules":{"s":{"weekdays":["monday"],"peak_hours":["09:00-12:00"]}},"models":{"m":{"input":1,"output":2,"offpeak":{"input":0.5,"output":1},"schedule":"s"}}}`},
		{"holiday 格式错", `{"schedules":{"s":{"holidays":["2026/10/01"],"peak_hours":["09:00-12:00"]}},"models":{"m":{"input":1,"output":2,"offpeak":{"input":0.5,"output":1},"schedule":"s"}}}`},
		{"缓存价负数", `{"models":{"m":{"input":1,"input_cache_hit":-1,"output":2}}}`},
		{"models 为空", `{"models":{}}`},
	}
	for _, tc := range bad {
		if _, err := ParsePriceTable([]byte(tc.raw)); err == nil {
			t.Fatalf("%s：应报错", tc.name)
		}
	}
}

// TestMainFlow_JournalRecordsTierAndCache 记账时把档位与缓存命中数一起落盘。
func TestMainFlow_JournalRecordsTierAndCache(t *testing.T) {
	dir := t.TempDir()
	stub := &stubCompleter{resp: llm.Response{
		Content: "ok", Model: "deepseek-flash",
		PromptTokens: 1000, CompletionTokens: 100, CacheHitTokens: 400,
	}}
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, deepseekPriceJSON)})
	t.Cleanup(rec.Close)
	j := mustWrap(t, rec, "deepseek-flash", stub)
	ctx := WithMeta(context.Background(), Meta{Scenario: ScenarioTimedubExtract})

	// 周三 10:00 → 高峰
	rec.now = func() time.Time { return time.Date(2026, 10, 21, 10, 0, 0, 0, time.Local) }
	if _, err := j.Complete(ctx, simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	// 同日晚 20:00 → 空闲
	rec.now = func() time.Time { return time.Date(2026, 10, 21, 20, 0, 0, 0, time.Local) }
	if _, err := j.Complete(ctx, simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}

	rs := readRecords(t, dir)
	if len(rs) != 2 {
		t.Fatalf("应有 2 条记录，实际 %d", len(rs))
	}
	peak, off := rs[0], rs[1]
	if peak.PriceTier != PriceTierStandard || off.PriceTier != PriceTierOffpeak {
		t.Fatalf("档位未落盘: %q / %q", peak.PriceTier, off.PriceTier)
	}
	// 缓存命中数必须落盘（否则事后无法解释金额）
	if peak.PromptCacheHitTokens != 400 {
		t.Fatalf("缓存命中数未落盘: %d", peak.PromptCacheHitTokens)
	}
	if peak.PriceCachePerKTok != 0.00004 || off.PriceCachePerKTok != 0.00002 {
		t.Fatalf("缓存单价快照异常: %v / %v", peak.PriceCachePerKTok, off.PriceCachePerKTok)
	}
	if peak.CostYuan != 0.002016 || off.CostYuan != 0.001008 {
		t.Fatalf("成本异常: peak=%v off=%v", peak.CostYuan, off.CostYuan)
	}
	// 单价快照取当档：高峰 0.002 / 空闲 0.001
	if peak.PriceInPerKTok != 0.002 || off.PriceInPerKTok != 0.001 {
		t.Fatalf("输入单价快照未按档位记录: %v / %v", peak.PriceInPerKTok, off.PriceInPerKTok)
	}
}

// TestMainFlow_PriceFallbackToReq 回包模型名对不上配置时，回退用请求模型名计价。
//
// ★ 真实场景：DeepSeek 回包 model 可能是版本号（DeepSeek-V4.1-Flash-1017），
//
//	千问会回带日期快照。若只认回包名，这些调用会被判"缺单价"记 0，
//	看板上表现为"某个功能突然不花钱了"—— 比报错更难发现。
func TestMainFlow_PriceFallbackToReq(t *testing.T) {
	dir := t.TempDir()
	stub := &stubCompleter{resp: llm.Response{
		Content: "ok", Model: "DeepSeek-V4.1-Flash-1017", // 版本号，不是配置里的键
		PromptTokens: 1000, CompletionTokens: 100, CacheHitTokens: 400,
	}}
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, deepseekPriceJSON)})
	t.Cleanup(rec.Close)
	j := mustWrap(t, rec, "deepseek-flash", stub) // 请求模型名 = 配置键

	rec.now = func() time.Time { return time.Date(2026, 10, 21, 20, 0, 0, 0, time.Local) } // 空闲
	ctx := WithMeta(context.Background(), Meta{Scenario: ScenarioStoryboardParse})
	if _, err := j.Complete(ctx, simpleReq()); err != nil {
		t.Fatalf("调用失败: %v", err)
	}
	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}

	r := readRecords(t, dir)[0]
	if r.CostSource != CostSourceBilled {
		t.Fatalf("应回退到请求模型名完成计价，实际口径 %s（成本 %v）", r.CostSource, r.CostYuan)
	}
	if r.PricedModel != "deepseek-flash" {
		t.Fatalf("应记录实际命中的配置键，实际 %q", r.PricedModel)
	}
	if r.CostYuan != 0.001008 {
		t.Fatalf("空闲档成本应为 0.001008，实际 %v", r.CostYuan)
	}
	// 回包模型名原样保留（排查"服务端到底用了哪个版本"要靠它）
	if r.ModelResp != "DeepSeek-V4.1-Flash-1017" {
		t.Fatalf("回包模型名应原样记录: %q", r.ModelResp)
	}
}

// TestMainFlow_ListOrderByStartTime 列表按**调用开始时刻**倒序，而不是按文件追加顺序。
//
// ★ 真实并发场景：10:00 发起的调用跑了 30 分钟，10:05 发起的 1 分钟就回来了。
//
//	日记是"结束即 append"，于是文件里 10:05 在 10:00 前面。若按文件倒读，
//	页面会把更早的调用排在更晚的调用之上 —— 而且没有任何报错。
func TestMainFlow_ListOrderByStartTime(t *testing.T) {
	dir := t.TempDir()
	// 故意让"早开始、晚结束"的记录**后写**（模拟并发完成的顺序）
	late := mkRec("2026-10-20", 10, ScenarioDirecting, "deepseek-flash", 9000, 4000) // 10:00 发起
	early := mkRec("2026-10-20", 10, ScenarioTimedubVerify, "deepseek-flash", 500, 50)
	early.TS = "2026-10-20T10:05:00.000+08:00"
	seedRecords(t, dir, []Record{early, late}) // 文件顺序：10:05 在前，10:00 在后

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)

	res, err := rec.List(Filter{PageSize: 10})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if len(res.Items) != 2 {
		t.Fatalf("应有 2 条，实际 %d", len(res.Items))
	}
	if !strings.HasPrefix(res.Items[0].TS, "2026-10-20T10:05") {
		t.Fatalf("★ 应按开始时刻倒序（10:05 在前），实际首条 %s", res.Items[0].TS)
	}
	if !strings.HasPrefix(res.Items[1].TS, "2026-10-20T10:00") {
		t.Fatalf("次条应为 10:00，实际 %s", res.Items[1].TS)
	}

	// CSV 导出同口径
	var buf bytes.Buffer
	if _, err := rec.ExportCSV(&buf, Filter{}); err != nil {
		t.Fatalf("导出失败: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
	if !strings.Contains(lines[1], "2026-10-20T10:05") {
		t.Fatalf("CSV 也应时间倒序，实际首行 %s", lines[1])
	}
}

// ============================================================================
// 语音合成（TTS）记账
// ============================================================================

// ttsPriceJSON 语音合成单价（元/千字符）。
const ttsPriceJSON = `{
  "verified": true,
  "models": { "deepseek-flash": { "input": 0.002, "output": 0.008 } },
  "tts_models": {
    "cosyvoice-v3.5-plus":  { "per_kchar": 0.15 },
    "cosyvoice-v3.5-flash": { "per_kchar": 0.08 }
  }
}`

// TestMainFlow_TTSCost 语音合成按**字符**计费（元/千字符）。
func TestMainFlow_TTSCost(t *testing.T) {
	dir := t.TempDir()
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, ttsPriceJSON)})
	t.Cleanup(rec.Close)
	rec.now = func() time.Time { return time.Date(2026, 10, 21, 20, 0, 0, 0, time.Local) }

	// 200 字符 × 0.15 元/千字符 = 0.03 元
	got := rec.AddTTS(TTSInput{Model: "cosyvoice-v3.5-plus", Chars: 200, Voice: "longxiaochun"})
	if got.Kind != KindTTS {
		t.Fatalf("类型应为 tts: %q", got.Kind)
	}
	if got.Scenario != ScenarioTTSSynth {
		t.Fatalf("默认场景应为 tts_synth: %q", got.Scenario)
	}
	if diff := got.CostYuan - 0.03; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("200 字符 × 0.15/千字符 应为 0.03，实际 %v", got.CostYuan)
	}
	if got.CostSource != CostSourceCounted {
		t.Fatalf("TTS 成本应为 counted（字符数确定，可对账），实际 %s", got.CostSource)
	}
	if got.PriceCharPerK != 0.15 || got.PricedModel != "cosyvoice-v3.5-plus" {
		t.Fatalf("单价快照异常: %v / %q", got.PriceCharPerK, got.PricedModel)
	}
	// 前缀匹配：带日期后缀的语音模型名
	if c := rec.AddTTS(TTSInput{Model: "cosyvoice-v3.5-plus-2026-01-22", Chars: 1000}); c.CostSource != CostSourceCounted {
		t.Fatalf("带后缀的语音模型名应前缀命中，实际 %s", c.CostSource)
	}

	// 缺单价 → 0 + unpriced（不静默当成"免费"）
	np := rec.AddTTS(TTSInput{Model: "unknown-tts", Chars: 500})
	if np.CostSource != CostSourceUnpriced || np.CostYuan != 0 {
		t.Fatalf("缺单价应记 0 + unpriced: %+v", np)
	}
	// 空文本（chars=0）→ none，不算"缺配置"
	if z := rec.AddTTS(TTSInput{Model: "cosyvoice-v3.5-plus", Chars: 0}); z.CostSource != CostSourceNone {
		t.Fatalf("零字符应为 none: %q", z.CostSource)
	}

	if !rec.flush(3 * time.Second) {
		t.Fatal("记录应落盘")
	}
	rs := readRecords(t, dir)
	if len(rs) != 4 {
		t.Fatalf("应有 4 条记录，实际 %d", len(rs))
	}
	if rs[0].Kind != "tts" || rs[0].Chars != 200 || rs[0].Voice != "longxiaochun" {
		t.Fatalf("TTS 记录未正确落盘: %+v", rs[0])
	}
	st := rec.Stats()
	if st.TTSChars != 1700 {
		t.Fatalf("累计字符应为 200+1000+500=1700，实际 %d", st.TTSChars)
	}
	if diff := st.CostByScenario[ScenarioTTSSynth] - 0.18; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("TTS 场景成本应为 0.03+0.15=0.18，实际 %v", st.CostByScenario[ScenarioTTSSynth])
	}
}

// TestMainFlow_OverviewWithTTS 总览把 LLM 与 TTS 的成本合到一处，token 与字符分开计数。
//
// ★ "这个月一共花了多少"必须是一个数：拆两个账本，用户就得自己加，
//
//	而漏加一半的后果是低估成本 —— 这正是这个看板要解决的问题本身。
func TestMainFlow_OverviewWithTTS(t *testing.T) {
	dir := t.TempDir()
	seedRecords(t, dir, []Record{
		mkRec("2026-10-22", 9, ScenarioTimedubExtract, "deepseek-flash", 1000, 100), // ¥2.4? 见 mkRec 注释
		{
			TS: "2026-10-22T09:05:00.000+08:00", Kind: "tts", Scenario: ScenarioTTSSynth,
			ModelReq: "cosyvoice-v3.5-plus", Status: StatusOK, Chars: 2000,
			CostYuan: 0.3, CostSource: CostSourceCounted, PriceCharPerK: 0.15,
		},
	})
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, ttsPriceJSON)})
	t.Cleanup(rec.Close)

	ov, err := rec.Overview(time.Date(2026, 10, 22, 15, 0, 0, 0, time.Local), "month")
	if err != nil {
		t.Fatalf("总览失败: %v", err)
	}
	if ov.Month.Calls != 2 {
		t.Fatalf("应 2 次调用（1 LLM + 1 TTS），实际 %d", ov.Month.Calls)
	}
	if ov.Month.Chars != 2000 {
		t.Fatalf("字符数应单列 2000，实际 %d", ov.Month.Chars)
	}
	// LLM: 1000×2/1000 + 100×4/1000 = 2.4（mkRec 用 2/4 元每千 token 手算）
	if diff := ov.Month.CostYuan - 2.7; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("本月总成本应为 2.4+0.3=2.7，实际 %v", ov.Month.CostYuan)
	}
	// 分布里 TTS 必须自成一桶
	found := false
	for _, b := range ov.ByScenario {
		if b.Key == ScenarioTTSSynth {
			found = true
			if b.Chars != 2000 || b.CostYuan != 0.3 {
				t.Fatalf("TTS 桶数据异常: %+v", b)
			}
		}
	}
	if !found {
		t.Fatalf("按场景分布应有 tts_synth 桶: %+v", ov.ByScenario)
	}
}

// ============================================================================
// 读时补算（拿既有日志"补出"费用）
// ============================================================================

// TestMainFlow_RecomputeLegacyCost 旧日志（没有 cost 字段）在读取时按当前单价补算。
//
// ★ 场景：这些记录写盘时单价表还没填，cost_yuan 落成 0。
//
//	若读取时照抄 0，历史月份的成本会永久少一块 —— 而用户明明补好了单价。
func TestMainFlow_RecomputeLegacyCost(t *testing.T) {
	dir := t.TempDir()
	// 两条都是"上线早期"的记录：cost 字段全空
	legacy := Record{
		TS: "2026-10-21T10:05:00.000+08:00", CallID: 1, Attempt: 1,
		Scenario: ScenarioTimedubExtract, ModelReq: "deepseek-flash", ModelResp: "deepseek-flash",
		Status: StatusOK, UsageSource: UsageServer,
		PromptTokens: 1000, CompletionTokens: 100, TotalTokens: 1100,
		// CostYuan=0, CostSource="" —— 就是"当年没算"的样子
	}
	ttsLegacy := Record{
		TS: "2026-10-21T20:05:00.000+08:00", CallID: 2, Attempt: 1, Kind: "tts",
		Scenario: ScenarioTTSSynth, ModelReq: "cosyvoice-v3.5-plus", Status: StatusOK, Chars: 2000,
	}
	seedRecords(t, dir, []Record{legacy, ttsLegacy})

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, ttsPriceJSON)})
	t.Cleanup(rec.Close)

	res, err := rec.List(Filter{PageSize: 10})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if len(res.Items) != 2 {
		t.Fatalf("应 2 条，实际 %d", len(res.Items))
	}
	// 倒序：TTS(20:05) 在前
	tts, llm := res.Items[0], res.Items[1]

	if llm.CostSource != CostSourceRecomputed {
		t.Fatalf("旧 LLM 记录应标 recomputed，实际 %q（金额 %v）", llm.CostSource, llm.CostYuan)
	}
	// 高峰 10:05：1000×0.002/1000 + 100×0.008/1000 = 0.0028
	if diff := llm.CostYuan - 0.0028; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("补算金额应为 0.0028，实际 %v", llm.CostYuan)
	}
	if tts.CostSource != CostSourceRecomputed || tts.CostYuan != 0.3 {
		t.Fatalf("旧 TTS 记录应按字符补算 2000×0.15/1000=0.3，实际 %v / %s", tts.CostYuan, tts.CostSource)
	}

	// 总览同样计入，并单独计数
	ov, err := rec.Overview(time.Date(2026, 10, 22, 15, 0, 0, 0, time.Local), "month")
	if err != nil {
		t.Fatalf("总览失败: %v", err)
	}
	if ov.Month.RecomputedCalls != 2 {
		t.Fatalf("应统计 2 条补算记录，实际 %d", ov.Month.RecomputedCalls)
	}
	if diff := ov.Month.CostYuan - 0.3028; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("本月成本应为 0.0028+0.3=0.3028，实际 %v", ov.Month.CostYuan)
	}
}

// TestMainFlow_RecomputeDoesNotTouchBilled ★ 「改价不改历史」的边界：
// 已经算出过金额的记录，即使单价改了也绝不被补算覆盖。
func TestMainFlow_RecomputeDoesNotTouchBilled(t *testing.T) {
	dir := t.TempDir()
	// 一条按"旧单价"算出 9.99 的记录（口径 billed，带单价快照）
	rec0 := mkRec("2026-10-21", 10, ScenarioTimedubExtract, "deepseek-flash", 1000, 100)
	rec0.CostYuan = 9.99
	rec0.CostSource = CostSourceBilled
	rec0.PriceInPerKTok = 2
	seedRecords(t, dir, []Record{rec0})

	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, ttsPriceJSON)})
	t.Cleanup(rec.Close)

	res, err := rec.List(Filter{PageSize: 10})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if res.Items[0].CostYuan != 9.99 || res.Items[0].CostSource != CostSourceBilled {
		t.Fatalf("★ 已算出金额的记录不得被补算覆盖: %+v", res.Items[0])
	}
	ov, _ := rec.Overview(time.Date(2026, 10, 22, 15, 0, 0, 0, time.Local), "month")
	if ov.Month.RecomputedCalls != 0 {
		t.Fatalf("不应有补算记录，实际 %d", ov.Month.RecomputedCalls)
	}
	if ov.Month.CostYuan != 9.99 {
		t.Fatalf("总览应保持落盘金额 9.99，实际 %v", ov.Month.CostYuan)
	}

	// 改价后再查，仍然是 9.99（历史不随单价变动）
	rec.SetPrices(&PriceTable{
		Verified:  true,
		Models:    map[string]ModelPrice{"deepseek-flash": {Rate: Rate{Input: 99, Output: 99}}},
		TTSModels: map[string]TTSPrice{"cosyvoice-v3.5-plus": {PerKChar: 9}},
	})
	res2, _ := rec.List(Filter{PageSize: 10})
	if res2.Items[0].CostYuan != 9.99 {
		t.Fatalf("改价不得影响已算出金额: %v", res2.Items[0].CostYuan)
	}
}

// TestMainFlow_RecomputeFallbackWhenStillUnpriced 补算也查不到单价时，仍标缺单价（不假装算出来）。
func TestMainFlow_RecomputeFallbackWhenStillUnpriced(t *testing.T) {
	dir := t.TempDir()
	seedRecords(t, dir, []Record{{
		TS: "2026-10-21T10:05:00.000+08:00", CallID: 1, Attempt: 1,
		Scenario: ScenarioTimedubExtract, ModelReq: "some-unknown-model",
		Status: StatusOK, PromptTokens: 500, CompletionTokens: 50, TotalTokens: 550,
	}})
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, ttsPriceJSON)})
	t.Cleanup(rec.Close)

	res, err := rec.List(Filter{PageSize: 10})
	if err != nil {
		t.Fatalf("查询失败: %v", err)
	}
	if res.Items[0].CostSource != CostSourceUnpriced || res.Items[0].CostYuan != 0 {
		t.Fatalf("查不到单价时应仍标 unpriced/0，实际 %+v", res.Items[0])
	}
	ov, _ := rec.Overview(time.Date(2026, 10, 22, 15, 0, 0, 0, time.Local), "month")
	if ov.Month.UnpricedCalls != 1 || ov.Month.RecomputedCalls != 0 {
		t.Fatalf("应计入缺单价而不是补算: %+v", ov.Month)
	}
}

// TestMainFlow_RecomputeZeroTokenNotCounted 无 token 无字符的记录不参与补算（不是"缺配置"）。
func TestMainFlow_RecomputeZeroTokenNotCounted(t *testing.T) {
	dir := t.TempDir()
	seedRecords(t, dir, []Record{{
		TS: "2026-10-21T10:05:00.000+08:00", CallID: 1, Attempt: 1,
		Scenario: ScenarioUnknown, ModelReq: "deepseek-flash",
		Status: StatusServiceFault, Error: "http 502", // 传输层就失败，无任何 token
	}})
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: mustParsePrices(t, ttsPriceJSON)})
	t.Cleanup(rec.Close)

	res, _ := rec.List(Filter{PageSize: 10})
	if res.Items[0].CostSource != CostSourceNone || res.Items[0].CostYuan != 0 {
		t.Fatalf("零 token 应为 none，实际 %+v", res.Items[0])
	}
}

// TestMediaCostMainflow 图/视频生成记账：数量/单价/金额/口径落盘，且进同一本账。
//
// 运行：go test ./internal/llmjournal/ -run TestMediaCostMainflow -v
func TestMediaCostMainflow(t *testing.T) {
	dir := t.TempDir()
	rec := newTestRecorder(t, dir)

	// ① 分镜图：1 张 × 0.10 元
	img := rec.AddMedia(MediaInput{
		Kind: KindImage, Model: "qwen-image-2.1-turbo",
		Units: 1, Unit: "张", PricePerUnit: 0.10, CostYuan: 0.10,
		BizID: "c_img_1", Session: "p_1",
	})
	if img.Kind != KindImage || img.Units != 1 || img.CostSource != CostSourceCounted {
		t.Fatalf("图记录 = %+v", img)
	}
	if img.Scenario != ScenarioImageGen {
		t.Errorf("默认场景 = %q，期望 image_gen", img.Scenario)
	}
	if img.CostYuan != 0.10 || img.PricePerUnit != 0.10 {
		t.Errorf("金额/单价 = %v/%v", img.CostYuan, img.PricePerUnit)
	}

	// ② 视频：15 秒 × 0.30 元 = 4.50 元
	vid := rec.AddMedia(MediaInput{
		Kind: KindVideo, Model: "wan3.0-video",
		Units: 15, Unit: "秒", PricePerUnit: 0.30, CostYuan: 4.50,
		Resolution: "480P", BizID: "sc_01:c_vid_1", Session: "p_1",
	})
	if vid.Scenario != ScenarioVideoGen || vid.Resolution != "480P" {
		t.Errorf("视频记录 = %+v", vid)
	}

	// ③ 同一本账：列表里能同时看到图与视频，且金额合计正确
	rec.FlushForTest(2 * time.Second)
	res, err := rec.List(Filter{Page: 1, PageSize: 10})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if res.Total != 2 {
		t.Fatalf("记录数 = %d，期望 2", res.Total)
	}
	var sum float64
	var sawImage, sawVideo bool
	for _, it := range res.Items {
		sum += it.CostYuan
		if it.Kind == KindImage && it.Units == 1 && it.Unit == "张" {
			sawImage = true
		}
		if it.Kind == KindVideo && it.Units == 15 && it.Unit == "秒" {
			sawVideo = true
		}
	}
	if !sawImage || !sawVideo {
		t.Errorf("列表缺图/视频记录: %+v", res.Items)
	}
	if sum < 4.59 || sum > 4.61 {
		t.Errorf("合计 = %.2f，期望 4.60", sum)
	}

	// ④ 总览按场景分桶（看板「分镜图生成 / 视频生成」两行）
	ov, err := rec.Overview(time.Now(), "today")
	if err != nil {
		t.Fatalf("Overview: %v", err)
	}
	found := map[string]bool{}
	for _, b := range ov.ByScenario {
		found[b.Key] = true
	}
	if !found[ScenarioImageGen] || !found[ScenarioVideoGen] {
		t.Errorf("场景分布缺 image_gen/video_gen: %+v", ov.ByScenario)
	}
}

// TestRecentFromDisk 观测列表必须来自日志：新开一个 Recorder（模拟重启）仍能看到旧记录。
func TestRecentFromDisk(t *testing.T) {
	dir := t.TempDir()
	rec1 := newTestRecorder(t, dir)
	rec1.AddMedia(MediaInput{
		Kind: KindImage, Model: "qwen-image-2.1-turbo", Units: 1, Unit: "张",
		CostYuan: 0.10, PricePerUnit: 0.10, Prompt: "重启后仍能看到我", BizID: "c1",
	})
	rec1.FlushForTest(2 * time.Second)

	// 模拟进程重启：新 Recorder 的内存环是空的，只能靠日志装载
	rec2 := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec2.Close)
	got := rec2.Recent(10)
	if len(got) != 1 {
		t.Fatalf("重启后 Recent = %d 条，期望 1（应从日志装载）", len(got))
	}
	if got[0].RequestPrompt != "重启后仍能看到我" {
		t.Errorf("提示词丢失: %q", got[0].RequestPrompt)
	}
}

// TestOmitDetails 关闭详情后：正文/提示词不落盘，但计量与成本照记。
func TestOmitDetails(t *testing.T) {
	dir := t.TempDir()
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices(), OmitDetails: true})
	t.Cleanup(rec.Close)

	img := rec.AddMedia(MediaInput{
		Kind: KindImage, Model: "m", Units: 1, Unit: "张", CostYuan: 0.10,
		Prompt: "不该被保存的提示词", Params: map[string]any{"size": "1*1"},
	})
	if img.RequestPrompt != "" || img.RequestParams != nil || !img.DetailsOmitted {
		t.Fatalf("详情未被裁剪: %+v", img)
	}
	if img.CostYuan != 0.10 || img.Units != 1 {
		t.Errorf("计量/成本被误伤: %+v", img)
	}

	// LLM：正文裁剪，但 token 与成本仍在
	j := mustWrap(t, rec, "stub-model", &stubCompleter{resp: llm.Response{
		Content: "答案", Model: "stub-model", PromptTokens: 100, CompletionTokens: 20,
	}})
	if _, err := j.Complete(context.Background(), llm.Request{
		Messages: []llm.Message{llm.Text(llm.RoleUser, "机密提问")},
	}); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	got := rec.Recent(5)
	if len(got) != 2 {
		t.Fatalf("记录数 = %d", len(got))
	}
	llmRec := got[0]
	if llmRec.Messages != nil || llmRec.Output != "" || !llmRec.DetailsOmitted {
		t.Errorf("LLM 详情未裁剪: %+v", llmRec)
	}
	if llmRec.TotalTokens == 0 || llmRec.CostYuan <= 0 {
		t.Errorf("计量/成本被误伤: tokens=%d cost=%v", llmRec.TotalTokens, llmRec.CostYuan)
	}
}

// TestObservationDetails 观测页所需「人类可读内容」必须真的落在账上。
//
//	三件事：TTS 的待合成文本与参数、媒体记录的参考图/参数、列表摘要与图片数。
//	这些字段的用途不是计价，而是回答「这一次到底发了什么」—— 缺了它们，
//	观测页就退化成「时间 + 模型 + 金额」的账单，排障等于重新猜一遍。
func TestObservationDetails(t *testing.T) {
	dir := t.TempDir()
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)
	rec.now = func() time.Time { return time.Date(2026, 10, 21, 20, 0, 0, 0, time.Local) }

	tts := rec.AddTTS(TTSInput{
		Model: "cosyvoice-v3.5-plus", Voice: "longxiaochun", Chars: 12,
		Text: "雨夜城门，一盏灯笼。", Instruction: "压低声音，念得慢一点",
		Params: map[string]any{"format": "wav", "rate": 0.9},
	})
	if tts.RequestText != "雨夜城门，一盏灯笼。" {
		t.Fatalf("TTS 待合成文本未记录: %q", tts.RequestText)
	}
	if tts.RequestParams["instruction"] != "压低声音，念得慢一点" ||
		tts.RequestParams["format"] != "wav" || tts.RequestParams["rate"] != 0.9 {
		t.Fatalf("TTS 参数未记录: %+v", tts.RequestParams)
	}

	media := rec.AddMedia(MediaInput{
		Kind: KindVideo, Model: "wan3.0-video", Units: 5, Unit: "秒",
		PricePerUnit: 0.3, CostYuan: 1.5, TaskType: "image2video",
		Resolution: "720P", Prompt: "推镜，雨夜城门",
		Refs:   []string{"assets/a/c1.png", "inline:image/png 32KB"},
		Params: map[string]any{"duration": 5},
	})
	if media.RequestPrompt == "" || len(media.RequestRefs) != 2 || media.RequestParams["duration"] != 5 {
		t.Fatalf("媒体请求内容未记录: %+v", media)
	}
	if media.TaskType != "image2video" || media.Resolution != "720P" {
		t.Fatalf("视频任务信息未记录: %+v", media)
	}

	// 列表摘要：TTS 取待合成文本、图/视频取提示词；参考图计入图片数。
	if !rec.FlushForTest(2 * time.Second) {
		t.Fatal("记录应落盘")
	}
	res, err := rec.List(Filter{Page: 1, PageSize: 10})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	var sawTTS, sawVideo bool
	for _, it := range res.Items {
		switch it.Kind {
		case KindTTS:
			sawTTS = true
			if !strings.Contains(it.Preview, "雨夜城门") {
				t.Errorf("TTS 摘要 = %q", it.Preview)
			}
		case KindVideo:
			sawVideo = true
			if it.Preview != "推镜，雨夜城门" {
				t.Errorf("视频摘要 = %q", it.Preview)
			}
			if it.Images != 2 {
				t.Errorf("参考图数量 = %d，期望 2", it.Images)
			}
		}
	}
	if !sawTTS || !sawVideo {
		t.Fatalf("列表缺记录: %+v", res.Items)
	}
}

// TestObservationLLMPreview 列表摘要取**最后一条**用户输入，并把多模态图片计数。
//
//	★ 取第一条会把 few-shot 示例里那句重复的开场白显示几十遍；
//	  而带图调用如果连"带了几张图"都看不出来，观测页就等于没记。
func TestObservationLLMPreview(t *testing.T) {
	dir := t.TempDir()
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)

	j := mustWrap(t, rec, "stub-vl", &stubCompleter{resp: llm.Response{
		Content: "图里是一把剑", Model: "stub-vl", PromptTokens: 50, CompletionTokens: 8,
	}})
	if _, err := j.Complete(context.Background(), llm.Request{Messages: []llm.Message{
		llm.Text(llm.RoleSystem, "你是审片助手"),
		llm.Text(llm.RoleUser, "示例问题：这张图怎么样"),
		llm.Text(llm.RoleAssistant, "示例回答：很好"),
		{Role: llm.RoleUser, Parts: []llm.ContentPart{
			llm.ImageURLPart("data:image/png;base64,iVBORw0KGgo="),
			llm.TextPart("用一句话描述这把剑"),
		}},
	}}); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	rec.FlushForTest(2 * time.Second)

	res, err := rec.List(Filter{Page: 1, PageSize: 5})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(res.Items) != 1 {
		t.Fatalf("列表 = %d 条，期望 1", len(res.Items))
	}
	it := res.Items[0]
	if it.Preview != "用一句话描述这把剑" {
		t.Errorf("摘要应取最后一条用户输入，实际 %q", it.Preview)
	}
	if it.Images != 1 {
		t.Errorf("图片数 = %d，期望 1", it.Images)
	}

	// Find 必须能把带图记录原样读回（含图片块）—— 否则详情页看不到原图。
	got, ok := rec.Find(it.CallID, it.TS)
	if !ok {
		t.Fatal("Find 未命中")
	}
	if len(got.Messages) != 4 || len(got.Messages[3].Parts) != 2 {
		t.Fatalf("多模态消息未原样读回: %+v", got.Messages)
	}
	if got.Messages[3].Parts[0].ImageURL == nil ||
		got.Messages[3].Parts[0].ImageURL.URL == "" {
		t.Fatalf("图片块丢失: %+v", got.Messages[3].Parts[0])
	}
}

// TestFilterByKind 按类型筛选：llm 必须把"无 kind 字段的历史记录"也算进来。
//
//	★ 直接比字符串会让"只看 LLM"漏掉全部旧日志，而且不报错 ——
//	  用户只会觉得"这个月怎么少了一半调用"。
func TestFilterByKind(t *testing.T) {
	dir := t.TempDir()
	d1 := time.Now().Format("2006-01-02")
	seedRecords(t, dir, []Record{
		{TS: d1 + "T09:00:00.000+08:00", CallID: 1, Scenario: "intent_route", ModelReq: "m", Status: StatusOK},
		{TS: d1 + "T09:01:00.000+08:00", CallID: 2, Kind: KindLLM, Scenario: "intent_route", ModelReq: "m", Status: StatusOK},
		{TS: d1 + "T09:02:00.000+08:00", CallID: 3, Kind: KindTTS, Scenario: ScenarioTTSSynth, ModelReq: "m", Status: StatusOK, Chars: 10},
		{TS: d1 + "T09:03:00.000+08:00", CallID: 4, Kind: KindVideo, Scenario: ScenarioVideoGen, ModelReq: "m", Status: StatusOK, Units: 5, Unit: "秒"},
	})
	rec := NewRecorder(Config{Enabled: true, Dir: dir, Prices: testPrices()})
	t.Cleanup(rec.Close)

	res, err := rec.List(Filter{Kind: KindLLM, Page: 1, PageSize: 10})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if res.Total != 2 {
		t.Fatalf("LLM 应含「无 kind 的历史记录」共 2 条，实际 %d", res.Total)
	}
	for _, it := range res.Items {
		if it.Kind != KindLLM {
			t.Fatalf("筛出的记录类型不对: %+v", it)
		}
	}
	if tts, _ := rec.List(Filter{Kind: KindTTS}); tts.Total != 1 {
		t.Fatalf("TTS 应 1 条，实际 %d", tts.Total)
	}
	if vid, _ := rec.List(Filter{Kind: KindVideo}); vid.Total != 1 {
		t.Fatalf("视频应 1 条，实际 %d", vid.Total)
	}
}
