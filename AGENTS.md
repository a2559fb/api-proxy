# AGENTS.md

面向在本仓库内工作的 AI 编程助手的规则与上下文。开始任务前先阅读本文件与 `README.md`。

## 项目概览

APIProxy 是一个 Rust 单体网关（二进制名 `apip`），把 WorkBuddy / CodeBuddy、Qoder 等上游封装为本地 OpenAI 兼容接口（`/v1/chat/completions`、`/v1/responses`、`/v1/models`），自带网页 Console、CLI、账号池、自动签到与统计。面向本机个人自用。

## 仓库结构

```text
crates/
  core/                 gateway-core：Provider trait、模型注册表、存储、OpenAI/Responses 协议转换
  provider-workbuddy/   WorkBuddy / CodeBuddy 提供商实现
  provider-qoder/       Qoder 提供商实现（COSY 签名、RSA/AES、自定义 base64）
  gateway/              apip 单二进制：CLI、HTTP 服务、调度器、内嵌 Console
```

职责边界：
- `crates/core` 不依赖任何具体 provider；只放通用抽象、协议转换、存储与模型合并。
- 每个上游平台一个 `crates/provider-<name>` crate，只实现该平台的协议与凭证逻辑。
- 账号轮询、失败切号、冷却、签到调度、模型合并、Console/CLI 都在 core/gateway 层，**不要在 provider 里重复实现**。
- `crates/gateway/src/server.rs`、`provider-workbuddy/src/lib.rs`、`provider-qoder/src/lib.rs` 较大，修改前先定位相关函数，避免大范围重写。

## 常用命令

```bash
cargo build --release
cargo test
cargo clippy --all-targets
./target/release/apip serve            # 后台启动
./target/release/apip serve --foreground
./target/release/apip status | stop
```

- 修改后至少运行 `cargo test` 与 `cargo clippy --all-targets`（如有网络/编译条件限制需在回复中说明未运行项）。
- 不要提交 `target/`、`data/`、`.apiproxy`、`*.log`（见 `.gitignore`）。
- 不要写入真实账号凭证、token 或数据目录文件。

## 编码规则

- Edition 2021，依赖统一在根 `Cargo.toml` 的 `[workspace.dependencies]` 声明，crate 内用 `.workspace = true`；新增依赖需同步更新工作区配置，优先复用已有依赖。
- 异步 trait 使用 `#[async_trait]`；错误处理用 `anyhow`/`thiserror`/`ProviderError`，不在生产路径随手 `unwrap()`/`expect()`（测试中可接受）。
- 日志用 `tracing`，避免输出 token、凭证或提示词/回复正文。
- 面向用户的界面/CLI/错误文案保持中文（与现有代码一致）。
- 保持现有代码风格与模块划分，避免无关重构；改动应最小化、聚焦任务。
- 新增功能需补对应单元测试（放在同文件 `#[cfg(test)] mod tests`）；优先覆盖纯函数与协议转换逻辑。

## 协议与行为约束

- `Provider::chat` 始终返回增量 `ChatStream`（`ChatDelta`）；非流式响应由网关聚合，不要在 provider 内区分流式/非流式。
- 媒体类型为 OpenAI 兼容格式；`/v1/responses` 通过转换成内部 Chat Completions 请求复用同一账号池与路由，不保存响应历史，不支持 `previous_response_id`。
- 模型 ID 统一走 `gateway-core::registry` 归一化与合并：对外使用官方 ID，原 id/别名保留兼容；不要在路由处硬编码平台模型名。
- 账号选择、冷却、保留积分过滤、会话粘性等逻辑集中在 gateway server 层；provider 只需如实上报错误（限流/凭证失效/订阅门槛等），由上层决定切号与限额。
- 签到（`checkin`）仅执行 README「已知边界」中确认的周期性福利；不得扩大到一次性礼包/补偿、成长任务或消耗能量的操作。
- 凭证以 `data.json`（权限 600）为准，请求日志 `requests.jsonl` 只记录元数据，不记录正文；未认证请求只进内存不落盘。

## 新增 Provider 步骤

1. 新建 `crates/provider-foo`，依赖 `gateway-core`，并加入根 `Cargo.toml` 的 `members`。
2. 实现 `Provider`：`models`、`chat`、`checkin`、`fallback_models`，可选 `validate` 及浏览器授权方法 `supports_login` / `start_login` / `poll_login`。
3. 在 `crates/gateway/src/main.rs` 的 `providers()` 中注册。
4. 不修改 `crates/core`；账号池、模型合并、Console、CLI、签到调度会自动生效。
5. 补充解析/签名等纯逻辑测试与必要的 mock 上游测试。

## 安全与边界

- 默认只监听 `127.0.0.1:8787`，无多用户/权限体系；不要引入将其暴露到公网的功能。
- 上游协议（尤其 Qoder 的 COSY 签名与 WorkBuddy 的官方客户端校验头）可能变化；修改时保持与 README 描述一致。
- 修改对外行为（API、CLI、Console、签到规则、数据格式）时同步更新 `README.md`。
- 严禁为通过测试而删除既有断言、硬编码绕过校验或伪造上游响应；如需求与现有测试冲突，先说明并确认。
