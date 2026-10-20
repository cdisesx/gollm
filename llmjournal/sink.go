package llmjournal

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ============================================================================
// 落盘：有界队列 + 单写协程（旁路，绝不阻塞调用方）
// ============================================================================

const (
	// closeWait Close 等待写协程收尾的上限。
	closeWait = 5 * time.Second
	// writeErrLogEvery 写盘失败日志的限频：第 1 次必打，之后每 N 次打一行。
	//
	// ★ 为什么要限频：写盘失败通常是**持续性的**（目录被删、磁盘满），
	//	每条约一行会把日志刷爆，反而把真信号埋掉。计数（指标）不丢弃，
	//	日志只做"提醒你去看指标"。
	writeErrLogEvery = 100
	// fileNamePrefix / fileNameSuffix 日记文件命名：llm-YYYYMMDD.jsonl
	fileNamePrefix = "llm-"
	fileNameSuffix = ".jsonl"
	// dateLayout 文件名里的紧凑日期 / ts 字段里的日期
	compactDateLayout = "20060102"
	isoDateLayout     = "2006-01-02"
)

// writer 实际写入目标。
//
// ★ 抽成接口有两个理由：
//   - 生产实现（fileWriter）只管"按天轮转 + 追加写"，
//     队列/协程/丢弃计数这些旁路机制与它无关；
//   - 测试可以注入慢写桩（验证"队列满不阻塞"）与必败桩（验证"写失败不影响调用"），
//     这两条是契约，必须能被断言，而不是"看代码觉得对"。
type writer interface {
	write(rec Record) error
	close() error
}

// asyncSink 有界队列 + 单写协程。
//
// ★★ 为什么必须是"单写者"而不是"每个调用自己写 / 多写者加锁"：
//
//	dispatcher 是 **per-user 分片并行**的 —— 同一时刻可能有多个 goroutine
//	在调模型。多个写者直接写同一个文件会交错写坏行（JSONL 一行被劈成两半，
//	整行报废）；加锁串行化则会让**持锁写磁盘**拖慢业务调用。
//	单写协程同时解决两者：写者唯一（不会交错），业务方只做一次非阻塞投递。
type asyncSink struct {
	ch chan Record
	w  writer
	// 计数（原子量，供 /metrics 与测试读取）
	emitted   atomic.Uint64 // 成功投递进队列的条数
	processed atomic.Uint64 // 已处理完（含成功与失败）的条数 —— flush 的同步依据
	written   atomic.Uint64 // 成功落盘条数
	writeFail atomic.Uint64 // 写盘失败次数
	dropped   atomic.Uint64 // 队列满丢弃条数
	// writeErrSeen 已打过日志的失败次数（限频用）。
	writeErrSeen atomic.Uint64

	done      chan struct{}
	closeOnce sync.Once
}

// newAsyncSink 起一个落盘协程。queueSize ≤ 0 用 DefaultQueueSize。
func newAsyncSink(w writer, queueSize int) *asyncSink {
	if queueSize <= 0 {
		queueSize = DefaultQueueSize
	}
	s := &asyncSink{ch: make(chan Record, queueSize), w: w, done: make(chan struct{})}
	go s.loop()
	return s
}

// loop 单写协程：串行消费队列 → 写盘 → 收尾关文件。
func (s *asyncSink) loop() {
	defer close(s.done)
	for rec := range s.ch {
		if err := s.w.write(rec); err != nil {
			n := s.writeFail.Add(1)
			if seen := s.writeErrSeen.Add(1); seen == 1 || seen%writeErrLogEvery == 0 {
				// ★ 写失败**不 panic、不退出、不影响已返回的调用**：
				//	日志是旁路，它的故障不该升级成服务故障。
				log.Printf("⚠️ LLM 日记写盘失败（累计 %d 次，详细计数见 /metrics 的 llm_journal_write_fail）: %v", n, err)
			}
		} else {
			s.written.Add(1)
		}
		s.processed.Add(1)
	}
	if err := s.w.close(); err != nil {
		log.Printf("⚠️ LLM 日记文件关闭失败: %v", err)
	}
}

// Emit 投递一条记录。**非阻塞**：队列满即丢弃并计数。
//
// ★ 这里刻意不做"满了就等一会儿"或"满了退化成同步写"：
//
//	两种做法都会把"日志系统的压力"传导成"用户回复的延迟"。
//	取舍很明确 —— 丢日志 + 告警（人去补） 优于 拖慢对话。
func (s *asyncSink) Emit(rec Record) {
	select {
	case s.ch <- rec:
		s.emitted.Add(1)
	default:
		s.dropped.Add(1)
	}
}

// flush 等待本次调用前已投递的记录全部处理完（测试同步点）。
func (s *asyncSink) flush(timeout time.Duration) bool {
	want := s.emitted.Load()
	deadline := time.Now().Add(timeout)
	for {
		if s.processed.Load() >= want {
			return true
		}
		if time.Now().After(deadline) {
			return false
		}
		time.Sleep(time.Millisecond)
	}
}

// Close 关闭队列并等待写协程把已排队的记录写完（幂等）。
func (s *asyncSink) Close() {
	s.closeOnce.Do(func() { close(s.ch) })
	select {
	case <-s.done:
	case <-time.After(closeWait):
		log.Printf("⚠️ LLM 日记收尾超时（%s），最后一批记录可能未落盘", closeWait)
	}
}

// ============================================================================
// fileWriter：按天轮转的 JSONL 追加写
// ============================================================================

// fileWriter 写 `<dir>/llm-YYYYMMDD.jsonl`，按记录自身的日期轮转。
//
// ★ 为什么按「记录里的 ts」而不是"当前时间"决定文件：
//
//	记录可能在队列里滞留（写慢 / 队列积压）而跨越零点。用当前时间会让
//	**昨天发生的一次调用被写进今天的文件**，于是"按文件看某天的调用"
//	就不再可信 —— 而按天分文件的全部意义就在于这种可信。
//
// ⚠️ 只在单写协程内被调用，故无锁。
type fileWriter struct {
	dir      string
	keepDays int

	date string
	f    *os.File
	w    *bufio.Writer
}

// write 追加一行 JSON（逐条 flush：`tail -f` 能实时看到，这是日记的意义）。
func (fw *fileWriter) write(rec Record) error {
	date := dateOfRecord(rec)
	if fw.f == nil || date != fw.date {
		if err := fw.rotate(date); err != nil {
			return err
		}
	}
	b, err := json.Marshal(rec)
	if err != nil {
		// 理论上不可达（Record 全是可序列化字段）；真出现说明结构被改坏了。
		return fmt.Errorf("序列化日记失败: %w", err)
	}
	if _, err := fw.w.Write(b); err != nil {
		return err
	}
	if err := fw.w.WriteByte('\n'); err != nil {
		return err
	}
	return fw.w.Flush()
}

// rotate 切到 date 对应的文件（同时执行可选的过期清理）。
func (fw *fileWriter) rotate(date string) error {
	// 先妥善收掉旧文件（失败也不拦新文件：宁可少几行，也不要整个日记停摆）。
	if fw.w != nil {
		_ = fw.w.Flush()
	}
	if fw.f != nil {
		_ = fw.f.Close()
		fw.f, fw.w = nil, nil
	}

	path := filepath.Join(fw.dir, fileNameFor(date))
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return fmt.Errorf("打开日记文件失败（%s）: %w", path, err)
	}
	fw.f, fw.w, fw.date = f, bufio.NewWriter(f), date

	if fw.keepDays > 0 {
		fw.cleanup(date)
	}
	return nil
}

// close 收尾。
func (fw *fileWriter) close() error {
	var err error
	if fw.w != nil {
		err = fw.w.Flush()
		fw.w = nil
	}
	if fw.f != nil {
		if cerr := fw.f.Close(); err == nil {
			err = cerr
		}
		fw.f = nil
	}
	return err
}

// cleanup 删除超过保留期的日记文件（**仅当 KeepDays > 0**）。
//
// ★ 默认不清理（KeepDays = 0）：先观察增长速率再定阈值，而不是先定一个
//
//	拍脑袋的天数去删数据。清理只认 `llm-YYYYMMDD.jsonl` 这个严格命名，
//	且只在日记自己的目录里操作 —— 不碰任何其它文件。
func (fw *fileWriter) cleanup(today string) {
	base, err := time.Parse(isoDateLayout, today)
	if err != nil {
		return
	}
	// 保留"最近 keepDays 天（含今天）"：keepDays=1 → 只留今天。
	cutoff := base.AddDate(0, 0, -(fw.keepDays - 1)).Format(isoDateLayout)

	ents, err := os.ReadDir(fw.dir)
	if err != nil {
		return
	}
	for _, e := range ents {
		name := e.Name()
		if e.IsDir() || !strings.HasPrefix(name, fileNamePrefix) || !strings.HasSuffix(name, fileNameSuffix) {
			continue
		}
		d, err := time.Parse(compactDateLayout, strings.TrimSuffix(strings.TrimPrefix(name, fileNamePrefix), fileNameSuffix))
		if err != nil {
			continue // 不是我们的命名规则 → 不碰
		}
		if d.Format(isoDateLayout) < cutoff {
			if rmErr := os.Remove(filepath.Join(fw.dir, name)); rmErr != nil {
				log.Printf("⚠️ 清理过期 LLM 日记失败（%s）: %v", name, rmErr)
			}
		}
	}
}

// fileNameFor "2026-09-23" → "llm-20260923.jsonl"。
func fileNameFor(isoDate string) string {
	return fileNamePrefix + strings.ReplaceAll(isoDate, "-", "") + fileNameSuffix
}

// dateOfRecord 取记录日期（ts 形如 2026-09-23T14:48:23.412+08:00，取前 10 字符）。
func dateOfRecord(rec Record) string {
	if len(rec.TS) >= len(isoDateLayout) {
		return rec.TS[:len(isoDateLayout)]
	}
	return time.Now().Format(isoDateLayout)
}
