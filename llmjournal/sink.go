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
	closeWait         = 5 * time.Second
	writeErrLogEvery  = 100 // 写盘失败日志限频：第 1 次必打，之后每 N 次打一行
	fileNamePrefix    = "llm-"
	fileNameSuffix    = ".jsonl"
	compactDateLayout = "20060102"
	isoDateLayout     = "2006-01-02"
)

// writer 实际写入目标。抽成接口：生产实现只管"按天轮转 + 追加写"，
// 测试可注入慢写桩（验证"队列满不阻塞"）与必败桩（验证"写失败不影响调用"）。
type writer interface {
	write(rec Record) error
	close() error
}

// asyncSink 有界队列 + 单写协程。
//
// ★★ 为什么必须是"单写者"：多个 goroutine 并发调模型时，多个写者直接写同一个
// 文件会交错写坏行（JSONL 一行被劈成两半，整行报废）；加锁串行化则会让持锁写
// 磁盘拖慢业务调用。单写协程同时解决两者：写者唯一 + 业务方只做一次非阻塞投递。
type asyncSink struct {
	ch chan Record
	w  writer

	emitted      atomic.Uint64 // 成功投递进队列的条数
	processed    atomic.Uint64 // 已处理完（含成功与失败）的条数 —— flush 的同步依据
	written      atomic.Uint64 // 成功落盘条数
	writeFail    atomic.Uint64 // 写盘失败次数
	dropped      atomic.Uint64 // 队列满丢弃条数
	writeErrSeen atomic.Uint64

	done      chan struct{}
	closeOnce sync.Once
}

func newAsyncSink(w writer, queueSize int) *asyncSink {
	if queueSize <= 0 {
		queueSize = DefaultQueueSize
	}
	s := &asyncSink{ch: make(chan Record, queueSize), w: w, done: make(chan struct{})}
	go s.loop()
	return s
}

func (s *asyncSink) loop() {
	defer close(s.done)
	for rec := range s.ch {
		if err := s.w.write(rec); err != nil {
			n := s.writeFail.Add(1)
			if seen := s.writeErrSeen.Add(1); seen == 1 || seen%writeErrLogEvery == 0 {
				// ★ 写失败不 panic、不退出、不影响已返回的调用：日志是旁路。
				log.Printf("⚠️ LLM 日记写盘失败（累计 %d 次）: %v", n, err)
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
// ★ 刻意不做"满了就等"或"满了退化成同步写"：两种都会把日志系统的压力传导成
// 用户回复的延迟。取舍很明确 —— 丢日志 + 告警 优于 拖慢对话。
func (s *asyncSink) Emit(rec Record) {
	select {
	case s.ch <- rec:
		s.emitted.Add(1)
	default:
		s.dropped.Add(1)
	}
}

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
// ★ 为什么按「记录里的 ts」而不是"当前时间"决定文件：记录可能在队列里滞留
// 跨越零点，用当前时间会让昨天发生的调用被写进今天的文件，按天分文件就不可信了。
//
// ⚠️ 只在单写协程内被调用，故无锁。
type fileWriter struct {
	dir      string
	keepDays int

	date string
	f    *os.File
	w    *bufio.Writer
}

// write 追加一行 JSON（逐条 flush：tail -f 能实时看到，这是日记的意义）。
func (fw *fileWriter) write(rec Record) error {
	date := dateOfRecord(rec)
	if fw.f == nil || date != fw.date {
		if err := fw.rotate(date); err != nil {
			return err
		}
	}
	b, err := json.Marshal(rec)
	if err != nil {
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

// cleanup 删除超过保留期的日记文件（仅当 KeepDays > 0）。
// ★ 只认 `llm-YYYYMMDD.jsonl` 这个严格命名，且只在日记自己的目录里操作。
func (fw *fileWriter) cleanup(today string) {
	base, err := time.Parse(isoDateLayout, today)
	if err != nil {
		return
	}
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
			continue
		}
		if d.Format(isoDateLayout) < cutoff {
			if rmErr := os.Remove(filepath.Join(fw.dir, name)); rmErr != nil {
				log.Printf("⚠️ 清理过期 LLM 日记失败（%s）: %v", name, rmErr)
			}
		}
	}
}

func fileNameFor(isoDate string) string {
	return fileNamePrefix + strings.ReplaceAll(isoDate, "-", "") + fileNameSuffix
}

func dateOfRecord(rec Record) string {
	if len(rec.TS) >= len(isoDateLayout) {
		return rec.TS[:len(isoDateLayout)]
	}
	return time.Now().Format(isoDateLayout)
}
