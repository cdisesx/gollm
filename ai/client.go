package ai

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// Bundle 一个模型可提供的能力实现（可为 nil，表示该协议不实现某能力）。
type Bundle struct {
	Text   Text
	Image  Image
	Video  Video
	Speech Speech
	// Upload 可选：把字节上传到供应商临时存储换一个可读 URL。
	// 只有需要「供应商来取文件」的能力（如音色复刻）才实现它。
	Upload FileUploader
}

// Factory 协议适配器工厂：由宿主导入具体协议包后注册。
//
// ★ 为什么用工厂而不是让 ai 直接 import 协议包：
// 协议包要 import ai 的类型，ai 再 import 协议就会成环。
// 工厂把「装配」交给上层（aikit / 宿主），依赖方向保持单向。
type Factory func(p Provider, m Model, apiKey string) (Bundle, error)

// Recorder 记账回调（图像/语音）。文本走 llmjournal 的 Journal 包装，不重复记。
//
// ★ 为什么文本不在这里记：llmjournal 已有成熟的 token/缓存/分时计价实现，
// 再包一层就会出现「两本账」；图像/语音则在 llmjournal 里是 AddMedia/AddTTS，
// 由宿主适配成 Recorder 即可。
type Recorder interface {
	RecordMedia(MediaEntry)
	RecordSpeech(SpeechEntry)
}

// MediaEntry 一次图像/视频生成的记账入参（金额已按注册表单价算好）。
type MediaEntry struct {
	Kind         string // image | video
	Model        string // 注册表 key
	Scenario     string
	Session      string
	BizID        string
	Units        int // 张 / 秒
	Unit         string
	PricePerUnit float64
	CostYuan     float64
	Prompt       string
	Status       string // ok | error
	Error        string
	ElapsedMs    int64

	// Refs 参考图描述（**不是**图片字节：账本不做图片仓库）。
	//
	// ★ 为什么在 ai 这一层就转成"人话"：调用方的参考图可能是 URL、本地路径、
	// 也可能是内存里的字节；观测页要回答"到底喂了哪几张图"，把字节丢掉、
	// 把前三者拼成可读描述，是唯一不把日志撑爆又能对得上号的做法。
	Refs []string
	// Params 生成参数快照（size / n / duration / resolution …）。
	// ★ 用 map：不同供应商/模型的参数一直在变，账本按"原样留痕"存，
	// 免得每接一家都要改一次契约。
	Params map[string]any
	// TaskType 视频任务类型：text2video / image2video / first_last_frame / reference。
	TaskType string
	// ProviderTaskID 供应商任务 ID（异步视频任务排查/对账的锚点）。
	ProviderTaskID string
	// Resolution 视频分辨率档位（480P/720P/1080P）。
	Resolution string
}

// SpeechEntry 一次语音合成的记账入参（按字符计费）。
type SpeechEntry struct {
	Model     string
	Voice     string
	Scenario  string
	Session   string
	Chars     int
	Status    string
	Error     string
	ElapsedMs int64

	// Text 待合成全文：观测页要看"念的到底是什么"。
	// ★ 体积可接受（一句台词几十字节），但缺失会让页面回到"只有字符数"。
	Text string
	// Instruction 自然语言语气指令（优先于固定情绪枚举）。
	Instruction string
	// Format 输出容器格式（mp3 / wav / pcm / opus）。
	Format string
	// Rate 语速（0 = 未指定）。
	Rate float64
}

// ModelInfo 供 CLI/文档展示的模型摘要（不含密钥）。
type ModelInfo struct {
	Key          string   `json:"key"`
	Provider     string   `json:"provider"`
	Model        string   `json:"model"`
	Capabilities []string `json:"capabilities"`
	Features     []string `json:"features"`
	Unit         string   `json:"unit,omitempty"`
	PricePerUnit float64  `json:"price_per_unit,omitempty"`
}

// Client 能力门面：按「模型别名 + 能力」拿到具体实现。
type Client struct {
	cfg       *Config
	factories map[string]Factory
	keys      map[string]string
	rec       Recorder

	mu    sync.Mutex
	cache map[string]Bundle
}

// Option 装配选项。
type Option func(*Client)

// WithFactory 注册某协议的适配器工厂。
func WithFactory(protocol string, f Factory) Option {
	return func(c *Client) { c.factories[protocol] = f }
}

// WithKeys 覆盖密钥（key 为 provider.api_key_env 或 protocol；测试用）。
func WithKeys(keys map[string]string) Option {
	return func(c *Client) { c.keys = keys }
}

// WithRecorder 注入记账回调。
func WithRecorder(r Recorder) Option {
	return func(c *Client) { c.rec = r }
}

// New 创建门面。cfg 必须已通过 Validate（ParseConfig/LoadConfig 已校验）。
func New(cfg *Config, opts ...Option) *Client {
	c := &Client{
		cfg:       cfg,
		factories: map[string]Factory{},
		keys:      map[string]string{},
		cache:     map[string]Bundle{},
	}
	for _, o := range opts {
		o(c)
	}
	return c
}

// Config 返回注册表（只读用途）。
func (c *Client) Config() *Config { return c.cfg }

// Models 列出全部模型摘要（CLI `vv ai models` 用）。
func (c *Client) Models() []ModelInfo {
	keys := c.cfg.ModelKeys()
	out := make([]ModelInfo, 0, len(keys))
	for _, k := range keys {
		m := c.cfg.Models[k]
		out = append(out, ModelInfo{
			Key:          k,
			Provider:     m.Provider,
			Model:        m.Model,
			Capabilities: c.cfg.CapabilityList(m),
			Features:     append([]string(nil), m.Features...),
			Unit:         m.Unit,
			PricePerUnit: m.PricePerUnit,
		})
	}
	return out
}

// Text 取文本能力实现。
func (c *Client) Text(model string) (Text, error) {
	b, _, _, err := c.bundle(model, CapText)
	if err != nil {
		return nil, err
	}
	if b.Text == nil {
		return nil, Unsupported("", model, "协议适配器未实现 Text")
	}
	return b.Text, nil
}

// Image 取图像能力实现（自动挂记账装饰器）。
func (c *Client) Image(model string) (Image, error) {
	b, m, key, err := c.bundle(model, CapImage)
	if err != nil {
		return nil, err
	}
	if b.Image == nil {
		return nil, Unsupported("", model, "协议适配器未实现 Image")
	}
	if c.rec == nil {
		return b.Image, nil
	}
	return &recordingImage{inner: b.Image, rec: c.rec, model: m, key: key}, nil
}

// Video 取视频能力实现（异步：Submit → Poll）。
func (c *Client) Video(model string) (Video, error) {
	b, _, _, err := c.bundle(model, CapVideo)
	if err != nil {
		return nil, err
	}
	if b.Video == nil {
		return nil, Unsupported("", model, "协议适配器未实现 Video")
	}
	return b.Video, nil
}

// TextStreamer 取流式文本能力（适配器未实现时返回 Unsupported，调用方回退到 Generate）。
func (c *Client) TextStreamer(model string) (TextStreamer, error) {
	b, _, _, err := c.bundle(model, CapText)
	if err != nil {
		return nil, err
	}
	ts, ok := b.Text.(TextStreamer)
	if !ok {
		return nil, Unsupported("", model, "协议适配器未实现流式输出")
	}
	return ts, nil
}

// Speech 取语音能力实现（Synth 自动挂记账装饰器）。
func (c *Client) Speech(model string) (Speech, error) {
	b, m, key, err := c.bundle(model, CapSpeech)
	if err != nil {
		return nil, err
	}
	if b.Speech == nil {
		return nil, Unsupported("", model, "协议适配器未实现 Speech")
	}
	if c.rec == nil {
		return b.Speech, nil
	}
	return &recordingSpeech{inner: b.Speech, rec: c.rec, model: m, key: key}, nil
}

// Resolve 暴露解析结果（宿主做预检/展示用）。
func (c *Client) Resolve(model string, cap Capability) (Model, Provider, string, error) {
	return c.cfg.Resolve(model, cap)
}

// bundle 取（并缓存）某模型的协议实现。
func (c *Client) bundle(model string, cap Capability) (Bundle, Model, string, error) {
	m, p, key, err := c.cfg.Resolve(model, cap)
	if err != nil {
		return Bundle{}, Model{}, "", err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if b, ok := c.cache[key]; ok {
		return b, m, key, nil
	}
	f, ok := c.factories[p.Protocol]
	if !ok {
		return Bundle{}, m, key, Unsupported(p.Protocol, key, "未注册协议适配器（宿主需 ai.WithFactory）")
	}
	apiKey := c.cfg.APIKey(p, c.keys)
	b, err := f(p, m, apiKey)
	if err != nil {
		return Bundle{}, m, key, err
	}
	c.cache[key] = b
	return b, m, key, nil
}

// ============================================================================
// 记账装饰器
// ============================================================================

type recordingImage struct {
	inner Image
	rec   Recorder
	model Model
	key   string
}

func (r *recordingImage) Generate(ctx context.Context, req ImageRequest) (ImageResponse, error) {
	start := time.Now()
	resp, err := r.inner.Generate(ctx, req)
	meta := CallMetaFrom(ctx)
	units := len(resp.Items)
	if err == nil && units == 0 {
		units = req.N
		if units <= 0 {
			units = 1
		}
	}
	unit := r.model.Unit
	if unit == "" {
		unit = "张"
	}
	entry := MediaEntry{
		Kind:         "image",
		Model:        r.key,
		Scenario:     meta.Scenario,
		Session:      meta.Session,
		BizID:        meta.BizID,
		Units:        units,
		Unit:         unit,
		PricePerUnit: r.model.PricePerUnit,
		CostYuan:     float64(units) * r.model.PricePerUnit,
		Prompt:       req.Prompt,
		Status:       "ok",
		ElapsedMs:    time.Since(start).Milliseconds(),
		Refs:         imageRefDescs(req.Refs),
		Params:       imageParams(req),
	}
	if err != nil {
		entry.Status = "error"
		entry.Error = truncate(err.Error(), 300)
		entry.Units = 0
		entry.CostYuan = 0
	}
	r.rec.RecordMedia(entry)
	return resp, err
}

// imageRefDescs 参考图 → 可读描述（绝不写字节）。
//
// ★ 三种形态都要能看出来：直链（供应商自己取）、本地路径（宿主读的）、
// 内联字节（宿主读成 []byte 直接发）。只记"有 3 张参考图"没法排查
// "为什么生成的图和参考图不像" —— 得知道喂的是哪几张。
func imageRefDescs(refs []ImageRef) []string {
	if len(refs) == 0 {
		return nil
	}
	out := make([]string, 0, len(refs))
	for _, r := range refs {
		switch {
		// Label 优先：宿主读成本地字节时只留得下它（URL/Path 都是空的）。
		// ★ 只回纯路径，不拼尺寸：观测页要靠这个路径去取缩略图，
		//   拼上"（32KB）"之类后缀就再也当不了路径用了。
		case r.Label != "":
			out = append(out, r.Label)
		case r.URL != "":
			out = append(out, truncateURL(r.URL))
		case r.Path != "":
			out = append(out, r.Path)
		case len(r.Data) > 0:
			mime := r.MIME
			if mime == "" {
				mime = "image/unknown"
			}
			out = append(out, fmt.Sprintf("inline:%s %dKB", mime, len(r.Data)/1024))
		default:
			out = append(out, "（空参考图）")
		}
	}
	return out
}

// imageParams 图像生成参数快照（空值不入库，避免一堆无意义的 ""）。
func imageParams(req ImageRequest) map[string]any {
	p := map[string]any{}
	if strings.TrimSpace(req.Size) != "" {
		p["size"] = req.Size
	}
	if req.N > 0 {
		p["n"] = req.N
	}
	if len(p) == 0 {
		return nil
	}
	return p
}

// truncateURL 直链过长时截断（data URI 可能有几百 KB，日志/页面都吃不下）。
func truncateURL(u string) string {
	const max = 200
	if len(u) <= max {
		return u
	}
	return u[:max] + fmt.Sprintf("…（共 %dKB）", len(u)/1024)
}

type recordingSpeech struct {
	inner Speech
	rec   Recorder
	model Model
	key   string
}

func (r *recordingSpeech) Synth(ctx context.Context, req SpeechRequest) (SpeechResponse, error) {
	start := time.Now()
	resp, err := r.inner.Synth(ctx, req)
	meta := CallMetaFrom(ctx)
	entry := SpeechEntry{
		Model:       r.key,
		Voice:       req.Voice,
		Scenario:    meta.Scenario,
		Session:     meta.Session,
		Chars:       utf8.RuneCountInString(req.Text),
		Status:      "ok",
		ElapsedMs:   time.Since(start).Milliseconds(),
		Text:        req.Text,
		Instruction: req.Instruction,
		Format:      req.Format,
		Rate:        req.Rate,
	}
	if err != nil {
		entry.Status = "error"
		entry.Error = truncate(err.Error(), 300)
	}
	r.rec.RecordSpeech(entry)
	return resp, err
}

func (r *recordingSpeech) Design(ctx context.Context, req VoiceDesignRequest) (VoiceRef, error) {
	return r.inner.Design(ctx, req)
}

func (r *recordingSpeech) Clone(ctx context.Context, req VoiceCloneRequest) (VoiceRef, error) {
	return r.inner.Clone(ctx, req)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "...(truncated)"
}

// Upload 取得某模型关联的上传能力。
//
// 归属在语音 bundle 上：目前只有音色复刻需要「供应商来取文件」。
// 找不到时返回 Unsupported 而不是空指针——让调用方拿到能读的错误。
func (c *Client) Upload(model string) (FileUploader, error) {
	b, _, _, err := c.bundle(model, CapSpeech)
	if err != nil {
		return nil, err
	}
	if b.Upload == nil {
		return nil, Unsupported("", model, "该模型未实现文件上传（只有语音能力需要）")
	}
	return b.Upload, nil
}

// DescribeModel 生成一行人类可读描述（日志/CLI 用）。
func DescribeModel(key string, m Model) string {
	return fmt.Sprintf("%s → %s/%s（能力 %s）", key, m.Provider, m.Model, strings.Join(m.Capabilities, ","))
}
