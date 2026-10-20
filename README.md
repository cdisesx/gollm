# gollm

一个**零第三方依赖**的 Go LLM 客户端库，包含两大能力：

1. **`llm`** —— OpenAI 兼容协议的最小客户端抽象 + **统一化配置**（一份 JSON 管理多个模型客户端）。
2. **`llmjournal`** —— **用量监控插件**：token / 字符 / 张数 / 秒数四类计量，成本账（单价表 / 分时计价 / 缓存命中）+ 落盘日记 + 看板查询/导出 + 最近调用观测。

从多个真实生产项目（企业微信机器人、音频生成 MCP、素材库管理）的 LLM 客户端中提炼，是三代演进的合并最优版。

## 特性

- **零第三方依赖**：`llm` 只用 `net/http + encoding/json`，`llmjournal` 只用标准库，开箱即用、可审计。
- **错误分类**：`service_fault` / `bad_contract` / `empty_output` 三分类，上层按类别决定重试，禁止盲目重试。
- **多模态**：`Message.Parts` 支持 `image_url` 块，纯文本报文字节级不变。
- **统一配置**：`Config` + `Registry` + `ParseRegistry`，一份 JSON 管理文本/视觉等多个模型，支持思考开关、默认参数。
- **用量监控**：装饰器包装 `Completer`，业务代码零改动；token 计数与落盘解耦（关了日志仍能看成本）。
- **成本账**：单价表支持缓存命中价、分时计价、前缀匹配；成本在记录时算死，改价不改历史。
- **四类计量**：LLM（token）、TTS（字符）、文生图（张）、视频（秒）记在同一本账，`cost_source=counted` 可直接对账。
- **调用观测**：`Recent(limit)` 取内存环最近调用（图片自动截断），`Find(callID)` 回读落盘原记录（含原始 base64）。
- **旁路不阻塞**：落盘走单写协程 + 有界队列，队列满即丢弃并计数，绝不影响业务响应。

## 快速开始

```go
import (
	"context"
	"time"

	"github.com/cdisesx/gollm/llm"
	"github.com/cdisesx/gollm/llmjournal"
)

// 1. 统一配置（或 llm.LoadRegistry("llm.json") 从文件加载）
reg, _ := llm.ParseRegistry([]byte(`{
  "default": "text",
  "models": {
    "text": { "base_url": "https://api.example.com/v1", "api_key": "sk-xxx", "model": "gpt-4o-mini" }
  }
}`))
client, _ := reg.Client("text")

// 2. 用量监控：包装客户端
rec := llmjournal.NewRecorder(llmjournal.Config{
	Enabled:   true,
	Dir:       "./data/llm",
	PriceFile: "./config/llm-prices.json",
})
defer rec.Close()
journal, _ := rec.Wrap("gpt-4o-mini", client)

// 3. 调用（打场景标注，走 ctx）
ctx := llmjournal.WithMeta(context.Background(), llmjournal.Meta{Scenario: "summarize"})
resp, err := journal.Complete(ctx, llm.Request{
	Messages: []llm.Message{llm.Text(llm.RoleUser, "你好")},
})

// 4. 查统计 / 总览 / 导出 CSV
stats := rec.Stats()                 // 进程内累计
ov, _ := rec.Overview(time.Now(), "today") // 今日总览
_ = rec.ExportCSV(w, llmjournal.Filter{})  // 导出对账
```

图 / 视频 / TTS 记账（数量自数，可直接对账）：

```go
// 文生图：1 张 × 0.10 元
rec.AddMedia(llmjournal.MediaInput{
	Kind: llmjournal.KindImage, Model: "qwen-image-2.1-turbo",
	Units: 1, Unit: "张", PricePerUnit: 0.10, CostYuan: 0.10,
	Prompt: "…实际提交的提示词…", BizID: "shot_01",
})

// 视频：15 秒 × 0.30 元
rec.AddMedia(llmjournal.MediaInput{
	Kind: llmjournal.KindVideo, Model: "wan3.0-video",
	Units: 15, Unit: "秒", PricePerUnit: 0.30, CostYuan: 4.50,
	Resolution: "480P", BizID: "scene_01:c_123",
})

// TTS：按输入字符计费
rec.AddTTS(llmjournal.TTSInput{Model: "cosyvoice-v3.5-plus", Chars: 120, Voice: "v_xxx"})

// 观测：最近调用（倒序）/ 按 call_id 取完整记录
for _, r := range rec.Recent(20) { _ = r }
full, ok := rec.Find(callID)
```

完整示例见 [`examples/basic/main.go`](examples/basic/main.go)，voicevault 的接入说明见 [`docs/voicevault-integration.md`](docs/voicevault-integration.md)。

## 统一化配置

一份 JSON 管理一个进程里的多个模型客户端（文本 / 视觉 / 推理等），字段与 `llm.Config` 一一对应：

```jsonc
{
  "default": "text",
  "models": {
    "text": {
      "base_url": "https://api.deepseek.com/v1",
      "api_key": "sk-xxx",
      "model": "deepseek-chat",
      "timeout": "30s",
      "disable_thinking": true,      // deepseek：关闭思考（结构化 JSON 必开）
      "max_tokens": 4096
    },
    "vision": {
      "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
      "api_key": "sk-yyy",
      "model": "qwen-vl-plus",
      "enable_thinking": false        // qwen：显式关思考
    }
  }
}
```

- `llm.LoadRegistry(path)` 从文件加载；`llm.ParseRegistry([]byte)` 从字节解析。
- `reg.Client(name)` 取命名客户端；`reg.Client("")` 取默认。
- `DisableThinking`（deepseek 的 `thinking={"type":"disabled"}`）与 `EnableThinking`（qwen 的 `enable_thinking`）同时支持，覆盖两大主流厂商。

## 用量监控（llmjournal）

### 环境变量

| 变量 | 含义 | 默认 |
|------|------|------|
| `LLM_LOG` | 落盘开关（on/off，也接受 true/false/1/0/yes/no） | on（空值取开启） |
| `LLM_LOG_DIR` | 日记目录（自动创建） | 无（空则降级为只计数不落盘） |
| `LLM_LOG_QUEUE` | 落盘缓冲条数 | 1024 |
| `LLM_LOG_KEEP_DAYS` | 日记保留天数 | 0（不清理） |
| `LLM_PRICES_FILE` | 单价表文件路径 | 无（用内置空表，成本记 0 并标 unpriced） |

### 单价表（llm-prices.json）

```jsonc
{
  "verified": true,
  "schedules": {
    "deepseek": {
      "weekdays": ["mon", "tue", "wed", "thu", "fri"],
      "peak_hours": ["09:00-12:00", "14:00-18:00"],
      "holidays": []
    }
  },
  "models": {
    "deepseek-chat": {
      "input": 0.002,            // 元/千 token
      "input_cache_hit": 0.00004,
      "output": 0.008,
      "offpeak": { "input": 0.001, "input_cache_hit": 0.00002, "output": 0.004 },
      "schedule": "deepseek"
    },
    "qwen-vl-plus": { "input": 0.0008, "output": 0.0027 }
  }
}
```

- 单价单位统一为「**元/千 token**」（厂商控制台常标「元/百万」，需除以 1000）。
- 键可写模型**基名**，服务端回带日期后缀（如 `qwen-xxx-2025-04-28`）也能前缀命中。
- 成本口径分 `billed`（服务端 usage，可对账）/ `estimated`（本地估算，仅看趋势）/ `unpriced`（缺单价）/ `recomputed`（读取时补算）。

### 场景标注

场景是**调用方自定义**的（每个项目功能维度不同），建议用常量管理，避免同一调用点在不同版本写出不同词导致聚合裂开：

```go
const ScenarioSummarize = "summarize"
ctx = llmjournal.WithMeta(ctx, llmjournal.Meta{Scenario: ScenarioSummarize})
```

未标注的调用会落入 `unknown` 场景（可在指标里观察到，不静默吞掉）。

## 设计理念（为什么这么写）

| 要点 | 说明 |
|------|------|
| 装饰器落点 | 包装 `Completer`（唯一依赖点），业务代码零改动 |
| 计数与落盘解耦 | 计数恒执行、无分支；落盘只受开关控制 |
| 旁路绝不阻塞 | 单写协程 + 有界队列，满即丢弃并计数 |
| 成本记录时算死 | 金额 + 单价快照一起落盘，改价不改历史 |
| 不碰业务契约 | 场景/会话走 ctx，`llm.Request` 保持纯协议 |
| 错误分类可重试 | 三分类决定重试策略，`empty_output` 不重试 |
| 不静默 | 配置非法告警、缺单价标 unpriced、扫描截断显式提示 |

## 开源与引入

这是一个可独立开源的 Go module。用法：

1. 推送到 GitHub 并打 tag（如 `v1.0.0`）。
2. 各项目通过 `go get` 引入，后续迭代用 `go get -u` 升级即可：

```bash
# 在业务项目里
go get github.com/cdisesx/gollm@v1.0.0
go get -u github.com/cdisesx/gollm   # 后续迭代升级
```

引入后，业务项目只需保留「从配置读 key → 构造 Registry → Wrap 成 Journal」这几行接线，
`llm` 与 `llmjournal` 的演进（如新增厂商参数、计价优化）通过 `go mod` 升级即可同步。

## 目录结构

```
gollm/
├── llm/
│   ├── llm.go          # 客户端核心：错误分类 / 多模态 / Completer / HTTP 实现
│   └── config.go       # 统一配置：Config / Registry / 多模型加载
├── llmjournal/
│   ├── journal.go      # Recorder + Journal 装饰器 + 计数 + 成本账
│   ├── config.go       # LLM_LOG 开关解析
│   ├── sink.go         # 落盘：有界队列 + 单写协程 + 按天轮转
│   ├── meta.go         # ctx 场景标注
│   ├── estimate.go     # 本地 token 估算
│   ├── price.go        # 单价表 + 分时计价 + 校验/热更
│   └── query.go        # 看板查询：列表 / 总览 / CSV 导出
├── examples/basic/     # 最小可运行示例
└── README.md
```

## License

[MIT](LICENSE)

---

## 2.0 新增：能力内核（`ai` / `protocol/*` / `aikit`）

`llm` 仍然只是「OpenAI 兼容 chat」。当你需要**文本 + 图像 + 语音**统一入口时，用 `aikit`：

```go
cfg, err := ai.LoadConfig("config/providers.json")
client, err := aikit.New(cfg, aikit.Options{Recorder: rec})   // rec 可为 nil

ctx = ai.WithCallMeta(ctx, ai.CallMeta{Scenario: "film.image", Session: "wk_1"})

txt, _ := client.Text("")          // 别名 text
img, _ := client.Image("")         // 别名 image
sp, _  := client.Speech("")        // 别名 speech

out, err := txt.Generate(ctx, ai.TextRequest{
    System:   []string{"你是分镜解析器"},
    Messages: []ai.Message{{Role: "user", Text: "…"}},
    JSONMode: true,
})
```

### 设计要点

- **多能力接口**：`Text` / `Image` / `Speech` 互相独立；没有 `Model` 大接口，避免空实现。
- **能力按模型声明**：注册表里每条模型写 `capabilities`；请求能力不匹配时**不发请求**直接拒绝。
- **协议决定适配器**：`openai`（DeepSeek/通义兼容/方舟兼容/Ollama）、`dashscope`（语音设计复刻、Qwen-Image）等。
- **一本账**：文本走 `llmjournal.Journal`（token/缓存），图像/语音走 `AddMedia`/`AddTTS`。
- **协议层不读文件**：参考图只接受 URL 或已读入字节，由宿主负责 IO。

### 注册表（`config/providers.json`）

```json
{
  "schema_version": 2,
  "providers": {
    "deepseek": { "protocol": "openai", "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY" },
    "dashscope": { "protocol": "dashscope", "base_url": "https://dashscope.aliyuncs.com", "api_key_env": "DASHSCOPE_API_KEY" }
  },
  "models": {
    "text.fast": { "provider": "deepseek", "model": "deepseek-chat", "capabilities": ["text"], "features": ["json_mode"] },
    "image.standard": { "provider": "dashscope", "model": "qwen-image", "capabilities": ["image"], "price_per_unit": 0.1, "unit": "张" },
    "speech.voice": { "provider": "dashscope", "model": "cosyvoice-v3.5-plus", "capabilities": ["speech"], "features": ["synth","design","clone"] }
  },
  "aliases": { "text": "text.fast", "image": "image.standard", "speech": "speech.voice" }
}
```

### 兼容性

`llm` 与 `llmjournal` 的公开 API **未改动**；`ai` / `protocol` / `aikit` 为纯新增。
既有项目（企微机器人、素材库）不需要任何修改。

---

## 2.0 新增：提示词机制（`prompt`）

提示词是**资产**，不是字符串。`prompt` 提供解析、变量契约、渲染、指纹与锁文件；**内容由业务仓库维护**。

```go
reg, err := prompt.Load("prompts")          // 扫描 *.prompt，任何一份有错即整体失败
r, err := reg.Render("intent.route", map[string]string{"topic": "做个三集短剧"})

ctx = ai.WithCallMeta(ctx, ai.CallMeta{
    Scenario: r.Scene,
    Prompt:   r.Fingerprint,                // 指纹会自动进账本（Record.prompt）
})
out, err := txt.Generate(ctx, ai.TextRequest{System: r.System, Messages: toMessages(r)})
```

### 文件格式（`.prompt`，零依赖自定义格式）

```
# 井号开头是人类说明，解析器忽略
# 注释只能独占一行；以下单值指令不支持行尾注释
# @id 必须与路径一致：intent/route.prompt
@id intent.route
@version v1
@desc 把一句话映射到封闭意图枚举
@model text.fast
# @scene 是账本场景，缺省用 id
@scene intent_route
@var topic required 用户原话
@var scene default=works 当前页面
@example user 做个三集短剧
@example assistant {"intent":"work.create","confidence":0.9}
@output {"type":"object","required":["intent"]}
====== system
你是意图路由器，只输出 JSON。
====== user
用户说：{{topic}}
====== end
```

为什么不用 JSON/YAML：JSON 写多行提示词要转义、不能注释；YAML 要引依赖且缩进报错难读。
自定义格式换来三件事：正文可整段复制、报错带**文件:行号**、零依赖。

### 严格性（这是本包的主要价值）

| 情况 | 行为 |
| --- | --- |
| 正文用了未声明的 `{{x}}` | 加载期报错，指到行 |
| 声明了变量但正文没用 | 加载期报错（死契约） |
| `@id` 与文件路径不一致 | 加载期报错（复制模板忘改 ID） |
| 头部混入正文（`======` 之前写了文字） | 加载期报错 |
| 渲染时缺必填 | 报错并**点名变量** |
| 渲染时传了未声明变量 | 报错（通常是把 `topic` 写成 `topics`） |
| 同一 ID 出现两份 | 加载期报错（版本并存会让"跑的是哪版"变成玄学） |

### 指纹与锁文件

`Spec.Fingerprint()` = 内容 sha256 前 16 位，覆盖版本、变量契约、示例、schema、system/user 正文。
`Lock` 把 `id → {version, fingerprint}` 落成文件提交进仓库，`Registry.Check(lock)` 返回四类漂移：

- `added` / `removed` / `version` / **`content`（版本号没变但内容变了，最危险）**

```go
lock := reg.BuildLock()
lock.Save("prompts/prompt.lock")            // 发版时显式更新
drifts := reg.Check(loaded)                  // CI 里比对
```

### 评测

评测集是 jsonl，`expect` 走子集匹配（多给字段不算错）：

```json
{"vars":{"topic":"做个三集短剧"},"expect":{"intent":"work.create"},"note":"新建项目"}
```

评测跑在业务侧（`aiprompt.Eval`），库只提供 `Spec.Render` 与指纹。
