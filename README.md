# APIProxy

把国产 AI 平台（WorkBuddy / CodeBuddy、Qoder）封装成本地 **OpenAI Chat Completions / Responses** 兼容接口的 Rust 网关。单二进制，自带网页 Console 和 CLI；面向个人本机使用。

## 功能

- `POST /v1/chat/completions`：支持 `stream=true/false`、tools、图片输入、`reasoning_content` 透传、`stream_options.include_usage`
- `POST /v1/responses`：兼容 OpenAI Responses 协议（Codex CLI / Responses SDK），支持 `input` / `instructions`、function / custom tools、`reasoning`、`max_output_tokens`、非流式响应与 Responses SSE 事件流
- `GET /v1/models`：自动合并所有提供商/账号的上游模型
- 多账号池：轮询、失败自动切号、凭证失效自动停用、429 冷却、额度耗尽冷却；账号被自动停用后测试成功会自动恢复
- 凭证自动续期：WorkBuddy / CodeBuddy、Qoder OAuth 账号在 access token 到期前自动用 refresh token 续期（新凭证写回 `data.json`），请求返回 401/403 时也会立即续期并重试一次
- 账号保留积分：每个账号可设保留积分数，余额小于等于该值的账号不再接受新请求（Console「账号」或 `apip accounts reserve` 设置）
- 智能选路：积分余额优先、模型时段限额过滤、会话粘性（同一会话优先同一提供商/模型/账号）
- 浏览器授权登录：生成授权链接、用户打开授权、网关自动轮询并添加账号（WorkBuddy / CodeBuddy、Qoder）
- 一键重新登录：账号标记「需重新登录」时可直接点击该账号的「重新登录」按钮，自动带入原提供商/区域并打开授权界面；登录成功后原位更新该账号凭证，保留保留积分、自定义名称、Base URL、签到记录等已有配置
- 自动签到与周期性福利：可配置每日时间（默认 `08:00`），按提供商开关；WorkBuddy 国内领取每日签到、连登 7/14/28 天兑换、免费抽奖次数、Buddy 旅行到达礼物，国际版领取每日奖励；不领取一次性新手礼包/补偿，也不消耗能量或自动执行任务
- 网页 Console：账号 / 模型 / 提供商 / 统计 / 设置
- 统计页：累计请求/错误/Token 用量、各账号上游积分余额、最近请求日志
- CLI：授权登录、账号管理、模型刷新、签到、直接对话测试
- 模块化 Provider：新增一个 crate 即可接入新平台，自动获得账号池、模型合并、签到调度、Console 管理

## 快速开始

```bash
cargo build --release
./target/release/apip serve
```

`serve` 默认在后台启动并立即返回终端；Web Console/API 继续在后台运行。`apip`（无子命令）等价于 `apip serve`。启动成功后打印：

```
Console : http://127.0.0.1:8787/
API     : http://127.0.0.1:8787/v1
API Key : sk-...
数据目录: ~/.local/share/apiproxy
日志: ~/.local/share/apiproxy/apip.log
```

代理服务管理：

```bash
apip status          # 查看后台网关状态
apip stop            # 停止后台网关
apip serve --foreground   # 前台运行（systemd/docker 使用）
```

首次启动自动生成 API Key，保存在 `<数据目录>/data.json`（Unix 下权限 `600`）。端口、监听地址、签到时间可在 Console「设置」修改后重启生效；也可用 `--port` 临时覆盖。

### 授权登录（推荐）

Console「账号 → 授权登录」选择提供商与区域，点「获取授权链接」；浏览器完成授权后，页面会自动轮询并添加账号。

CLI：

```bash
apip login --provider workbuddy --region cn
apip login --provider qoder --region global
# --no-open 只打印链接；--name 可指定账号名称
```

流程：

1. 获取官方设备授权链接（Qoder 使用 PKCE S256；WorkBuddy 使用 CodeBuddy 设备授权）
2. 自动打开浏览器（CLI 可关），用户完成授权
3. 网关每 2 秒轮询一次，成功后自动保存 access token / refresh token / 过期时间、添加账号并刷新模型
4. 链接 10 分钟有效；Console 与 CLI 都显示等待/失败/过期状态

重新登录同一上游账号（稳定 user id / email）会更新凭证；不同账号会保留为多个账号。账号列表中的「需重新登录」账号提供「重新登录」按钮，可一键带入提供商/区域并启动授权，完成后原位更新该账号并保留保留积分、自定义名称、Base URL、签到记录等既有配置。

仅支持浏览器授权登录；不再提供手动粘贴 token / PAT 的入口。已有账号仍可继续管理（启停、测试、签到、删除）。

## 客户端接入

任意 OpenAI SDK / 客户端：

```bash
curl http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-Max",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="sk-...")
print(client.chat.completions.create(
    model="DeepSeek-V4.1-Flash",
    messages=[{"role": "user", "content": "你好"}],
).choices[0].message.content)
```

Responses 协议（Codex CLI / OpenAI Responses SDK）：

```bash
curl http://127.0.0.1:8787/v1/responses \
  -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "input": [{"role": "user", "content": [{"type": "input_text", "text": "你好"}]}],
    "stream": true
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="sk-...")
resp = client.responses.create(
    model="DeepSeek-V4.1-Flash",
    input="你好",
)
print(resp.output_text)
```

Responses 接口会把 `input`、`instructions`、function / custom tools 等转换为内部 Chat Completions 请求，复用同一个账号池、模型路由与会话粘性；不支持 `previous_response_id`（网关不保存响应历史，请在 `input` 中提供完整上下文）。

模型列表：

```bash
curl http://127.0.0.1:8787/v1/models -H "Authorization: Bearer sk-..."
```

### 模型合并

- 所有启用提供商的上游模型自动合并；`/v1/models` 返回官方 `id`、`display_name`、`providers`、`aliases`
- 模型目录按**账号**分别拉取并缓存：同一提供商下国内/国际、免费/付费账号可调用的模型可能不同，合并后的模型会记录哪些账号实际提供它；Console「模型」页按提供商展示每个模型的可用账号（含区域、停用/不可用标记）
- 先按官方模型表重映射别名，例如 Qoder `DeepSeek-Flash` 与 WorkBuddy `deepseek-v4.1-flash` 合并为 `DeepSeek-V4.1-Flash`
- 未在官方别名表中的模型，按大小写、空格、下划线、连字符忽略的方式归一化：`DeepSeek-V4-Pro` 与 `deepseek-v4-pro`、`Qwen-3.8-Max` 与 `qwen3.8 max`、`GLM-5.3` 与 `glm-5.3` 视为同一模型
- 合并后的模型只列出一次；**下游应使用官方 ID 调用**，原 id、显示名、`provider/model` 仍作为兼容别名保留
- 同一模型在多个平台可用时，网关按提供商顺序尝试，某平台无账号/报错会自动切到下一个平台
- 同一提供商内只会选择模型目录包含该模型的账号；某账号不支持该模型时会继续尝试同提供商的其他账号或其他提供商
- 上游模型列表拉取失败时回退到内置模型表（Console 会标注），不影响已有模型路由
- 提供商页显示模型来源：`动态` / `缓存` / `回退` / `停用`，并给出失败原因，避免静默 0 模型
- 最近一次成功获取的完整模型目录会持久化；上游限流返回最小配置时优先使用缓存

### 模型路由与会话粘性

- 同一模型有多个提供商时，优先选择仍有可用积分的一方（后台每 5 分钟刷新额度缓存）
- 上游返回的时段限额会按“提供商 + 上游模型”记录：
  - 429 / `Retry-After`、限流/额度类错误会写入限额截止时间
  - 仅当该提供商所有账号都返回限流/额度错误时才记录；订阅门槛（Qoder `112`）等账号级拒绝不会封禁整个提供商
  - Qoder 的 `10605` 排队按上游 `retryAfterSeconds` 冷却对应账号，不再当作凭证失效
  - 处于限额的提供商在下次选择时被跳过；全部受限时返回 429 并给出最早恢复时间
- 同一会话优先复用上次成功的提供商/上游模型/账号（30 分钟）：
  - 优先使用请求头 `X-Session-Id` / `X-Conversation-Id`
  - 或 body 字段 `session_id` / `conversation_id`
  - 未提供时用模型 + 开场 system/首条 user 消息的哈希作为会话键，追加对话不会改变
- 首选提供商不可用、被限额或无账号，或粘性账号冷却/停用/被跳过时，自动换号或切换其他提供商并更新会话粘性
- 如果账号因订阅/套餐/区域权限被上游拒绝某个模型（如免费国际账号调用国内可用模型），会按「账号 + 模型」记住 30 分钟并跳过该账号的该模型，同一账号的其他模型和其他账号不受影响；Console 模型页会将该账号标记为不可用
- 设置了保留积分的账号在余额 ≤ 保留值时被跳过（余额来自每 5 分钟刷新的额度缓存；未知或超过 10 分钟的旧余额不拦截）；全部账号都被保留值拦截时返回 503 并说明原因

## 统计与请求日志

Console「统计」页显示：

- 请求数（小字显示失败数）
- Token 数（小字显示输出 Token）
- 缓存命中率（`cached_tokens / prompt_tokens`）
- 积分（可用 / 总数）
- 每个启用账号的可用余额、月额度、累计额度与单位（60 秒缓存）
  - WorkBuddy 可用余额 = 各套餐 `CycleCapacityRemain` 之和
  - WorkBuddy 月额度 = `Status=0` 套餐的 `CapacitySize` 之和
  - WorkBuddy 累计额度 = 所有套餐 `CapacitySize` 之和
  - Qoder 可用余额 = `userQuota` + `addOnQuota` + 可用共享包的 `remaining`
  - Qoder 月额度 = `userQuota.total`（不含个人资源包/add-on）
  - Qoder 累计额度 = `userQuota.total + addOnQuota.total + 共享包 cap`（共享包耗尽也计入累计）
  - 不同单位（credits / tokens）不混合求和，单位一致时才显示总额；`credit` / `credits` 等单复数写法视为同一单位
- 请求日志默认加载最近 10 条；点击“展开”后每页 50 条，可分页加载
- 日志字段：时间、状态、模型/上游模型、提供商/账号、耗时、Token、积分、HTTP 状态；内存保留最近 1000 条

日志写入数据目录的 `requests.jsonl`（权限 `600`），仅记录元数据，不保存提示词/回复正文；重启后仍可查看。未认证请求只进内存，不落盘。

## CLI

```bash
apip                              # 后台启动（等价 apip serve）
apip serve [--port 8787]          # 后台启动
apip serve --foreground           # 前台启动
apip status                       # 后台状态
apip stop                         # 停止后台网关
apip key                          # 打印本机 API Key
apip login --provider qoder --region cn
apip login --provider workbuddy --region global --no-open
apip accounts list
apip accounts remove <id>
apip accounts enable|disable <id>
apip accounts reserve <id> [credits]   # 设置保留积分；省略 credits 取消
apip accounts test <id>
apip models [--refresh]
apip providers
apip checkin [--account <id>]
apip settings
apip chat <model> "你好"
```

CLI 通过 HTTP 与后台网关通信。`serve --port` 会持久化端口，后续 CLI 自动使用；也可用全局 `--server http://127.0.0.1:<port>` 覆盖地址。

## 架构

```text
crates/
  core/                 gateway-core
    provider.rs         Provider trait、ChatDelta、错误分类
    registry.rs         官方模型 ID 归一化、跨提供商合并/重名路由
    store.rs            data.json（设置、账号、签到记录、冷却状态）
    openai.rs           OpenAI Chat Completions 响应/SSE 辅助
    responses.rs        OpenAI Responses 请求/响应/SSE 转换
  provider-workbuddy/   WorkBuddy / CodeBuddy
  provider-qoder/       Qoder（COSY 签名、RSA/AES 会话、自定义 base64）
  gateway/              apip 单二进制
    server.rs           OpenAI API + 管理 API + 调度器
    console.html        内嵌网页 Console
    main.rs             CLI + 启动
```

请求路径：

```text
client → /v1/chat/completions
       → 合并模型表解析 model
       → 账号池选号（轮询 + 冷却/停用过滤）
       → Provider::chat 打开上游流
       → 统一 ChatDelta → OpenAI SSE / 非流式聚合
```

签到：后台每 30 秒检查本地时间；到达设定时间且当天未执行时，对启用且开启自动签到的提供商账号逐个签到，结果写入 `data.json` 并显示在 Console。WorkBuddy 国内签到后会顺带领取连登兑换、免费抽奖次数和旅行到达礼物；手动签到不受提供商自动签到开关限制，也执行同样的周期性福利领取。

### 新增 Provider

1. `crates/provider-foo`，依赖 `gateway-core`
2. 实现 `Provider`：`models`、`chat`、`checkin`、`fallback_models`，可选覆盖 `validate`
   以及 `supports_login` / `start_login` / `poll_login`（浏览器授权）
3. `crates/gateway/src/main.rs` 的 `providers()` 注册
4. `crates/core` 无需改动；账号池、模型合并、Console、CLI、签到调度自动生效

`chat` 始终返回增量流；非流式由网关聚合，因此上游只支持 SSE 也没问题。

## 数据与安全

- 默认监听 `127.0.0.1:8787`，只适合本机个人使用
- 账号凭证（access token / refresh token）明文保存在 `data.json`（权限 `600`）；请求日志在 `requests.jsonl`（`600`）
- 不要把数据目录或 Console 暴露到公网
- 若确需从其他设备访问，请自行加反向代理、TLS 和访问控制；本项目没有多用户/权限体系
- 上游协议（尤其 Qoder 的 COSY 签名与审核策略）可能随时变化；请遵守各平台服务条款，仅用于个人自用

## 已知边界

- WorkBuddy 返回的模型/套餐权限拒绝（包括部分 403 响应）按账号级模型不可用处理，不会误判为凭证失效停用账号
- WorkBuddy 请求按官方客户端补齐渠道校验头（`X-CodeBuddy-Request`、`X-Request-ID`、`X-Conversation-*`、IDE/Agent 身份、CN 的 `X-Client-*` / `X-Auth-Method` / base64 `X-Userinfo` / `X-Agent-Core`、`X-Stainless-*`、B3/OTel trace 等）；同一会话的 `X-Conversation-ID` 与 `X-Root-Request-ID` 保持稳定，`X-Request-ID` 每次请求重新生成（等于 `X-Conversation-Message-ID`），聊天请求使用官方 `Accept: application/json`、gzip 压缩请求体、HTTP/1.1 与 Node 风格压缩声明，缺失这些标识时上游会以 `400 / 11128` 拦截，或把会话判定为非官方客户端并提前吊销（表现为后续续期返回 `12153 refresh token revoked`）
- WorkBuddy 11128 的另外两类成因也已在出站前处理：`developer` 角色统一转为 `system` 并保证首条消息是 `system`；国内版把原始 system 提示词移入首条 user 的 `<instructions>`、替换为中性 system，同时把已知第三方 Agent 指纹词（如 `DeepSeek Harness`、`Codex CLI`、`Claude Code`）用零宽空格打断，避免上游按 system prompt 关键词拦截
- 11128 归类为请求级渠道校验错误：provider 内换新请求 ID 重试一次，仍被拦截则直接返回 400 并停止在该提供商的账号池内继续换号重放同一请求
- WorkBuddy CN 5.13.x 还会校验桌面端设备身份 `X-Device-Token`（图灵盾令牌，无法离线生成，官方桌面端约每 5 分钟轮换）。请把实时令牌写入数据目录 `workbuddy-device-token`，或用 `WORKBUDDY_DEVICE_TOKEN_FILE` / `APIPROXY_WORKBUDDY_DEVICE_TOKEN_FILE` 指定文件，网关每次请求会重新读取文件；也可用 `WORKBUDDY_DEVICE_TOKEN` / `APIPROXY_WORKBUDDY_DEVICE_TOKEN` 直接提供（但过期后需重启）。未配置令牌的 CN OAuth 聊天与续期会失败并提示配置，不再用缺失设备身份的请求触发上游会话吊销。CN 请求的 `X-Domain` 使用官方产品域 `workbuddy.cn`（不是 JWT issuer 的 `www.workbuddy.cn`）
- WorkBuddy 签到按账号区域调用：国内走账号计费域的 `/v2/billing/meter/*`，国际账号走账号自身的 `codebuddy.ai` / `workbuddy.ai` 计费域；国际账号先查询签到活动状态，活动未开启时显示跳过，避免把跨域 401 误报为凭证无效；仅 OAuth 登录账号可签，`ck_` Key 会显示跳过
- 周期性福利仅覆盖已确认会重置的项目（每日签到、连登兑换、抽奖次数、旅行到达礼物）；成长任务奖励、企业版福利、礼包/补偿、盲盒、补签卡与限时活动不在自动领取范围
- Qoder 签到依赖官方活动接口；无活动时返回“暂无可签到活动”
- WorkBuddy / CodeBuddy OAuth 会自动续期：后台每小时检查一次，距 access token 到期不足 7 天时调用 `/v2/plugin/auth/token/refresh` 轮换 access token 与 refresh token；请求遇到 401/403 也会立即续期并重试一次。refresh token 是一次性轮换的：续期被拒（如 `12153 refresh token revoked`）或结果未知（超时/5xx）后网关会停止自动重试并标记「需重新登录」，避免重放旧令牌导致整个会话族被吊销；此时需重新授权。平台侧也可能提前吊销凭证（1–3 天），只能重新登录
- Qoder OAuth 设备令牌同样自动续期：后台每小时检查一次，距 access token 到期不足 7 天时调用 `{OpenAPI}/api/v1/deviceToken/refresh` 轮换 `dt-` / `drt-`（PAT 任务令牌走 `/api/v1/jobToken/refresh`）；上游每次刷新都会轮换 refresh token。续期被拒或结果未知后同样停止自动重试并标记「需重新登录」，refresh token 过期后仍需重新授权
- 请求日志仅记录元数据（不含提示词/回复正文）；默认 10 条，展开后每页 50 条
- Qoder 自定义 Base URL 同时用于 OAuth/签到 OpenAPI；一般建议留空
- 上游非流式请求也不做本地模型参数校验，错误按上游状态码回传

## 验证

```bash
cargo test
cargo clippy --all-targets
```

本地端到端验证可用任意 OpenAI 客户端指向 `serve` 打印的地址，或在 Console 中先「测试」账号、再在模型页刷新模型。
