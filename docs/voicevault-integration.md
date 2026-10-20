# voicevault 接入现状（2026-10-20 完成迁移）

voicevault 已**完全复用 gollm**：`llm` 客户端与 `llmjournal` 账本均以 gollm 为唯一实现，
voicevault 内的 `internal/llmjournal` 已删除，`internal/llm` 只保留一层类型别名（为了承载
分镜解析等业务函数与 time.Duration 形态的配置）。

## 一、`llm`：客户端复用

- 类型别名直接指向 `gollm/llm`（Request / Response / Message / Completer / CallError…）；
- `Config` 保留 `time.Duration`，内部转 `gollm.Duration`；
- `NewClient` 返回包装 gollm `*Client` 的薄壳；OpenAI 兼容协议、错误分类、思考开关全在 gollm。

## 二、`llmjournal`：账本复用（本次完成）

gollm 的 `llmjournal` 已升级为 voicevault 使用的**超集**：

| 能力 | 状态 |
| --- | --- |
| LLM token 计数 + 分时/缓存命中计价 | ✅ |
| TTS 按字符计费（`AddTTS` / `KindTTS`） | ✅ 本次迁入 |
| 图/视频按张/按秒计费（`AddMedia` / `Units` / `Unit` / `PricePerUnit` / `Resolution` / `BizID`） | ✅ 本次迁入 |
| 请求快照（`RequestPrompt` / `RequestRefs` / `RequestParams`） | ✅ 本次迁入 |
| 领域场景常量（storyboard_parse / image_gen / video_gen / asset_parse / tts_synth…） | ✅ 本次迁入 |
| 最近调用内存环 `Recent(limit)`（>256KB 图片自动截断） | ✅ 本次迁入 |
| 按调用 ID 回读落盘原记录 `Find(callID)`（含原始 base64） | ✅ 本次迁入 |
| 看板查询 Overview / List / ExportCSV / 单价热更 | ✅ |

voicevault 侧变更：
- 17 个文件的 import 从 `voicevault/internal/llmjournal` 改为 `github.com/cdisesx/gollm/llmjournal`；
- 删除 `internal/llmjournal`（含其测试，测试已在 gollm 内保留并全绿）；
- go.mod 使用 `replace github.com/cdisesx/gollm => ../../付费积分项目/gollm`。

## 三、边界：为什么看板 HTTP/页面仍留在应用侧

gollm 是库，不含 HTTP 框架与前端资源。看板的 handler 依赖应用的鉴权（管理员白名单）、
静态资源内嵌方式与 `AUTH_MODE`；放进库会让库依赖具体应用。
因此边界定为：

- **gollm 提供数据**：Overview / List / ExportCSV / Recent / Find / 单价表；
- **应用负责路由与页面**：`/api/v1/admin/llm-cost/*`、`/api/v1/admin/ai-calls`、`#/llm-cost`、`#/ai-calls`。

## 四、回归

迁移后 voicevault `go test ./...` 15 个包全绿；gollm `go test ./...` 全绿。
真机验证：分镜解析调用（LLM）、生图调用（image）均出现在「调用观测」页，成本与请求内容正确。
