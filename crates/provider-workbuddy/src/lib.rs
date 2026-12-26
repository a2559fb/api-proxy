//! WorkBuddy / CodeBuddy (Tencent) provider.
//!
//! Upstream is OpenAI-compatible (`POST /v2/chat/completions`), authenticated
//! with a `ck_` API key or OAuth Bearer token. It only supports streaming, so
//! the gateway aggregates for `stream=false`. Both deployments verify the
//! official client's channel ids; daily check-in and the CN periodic benefits
//! live under `/v2/billing/meter/*` and `/v2/activity/growth/*`.

use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;

use async_trait::async_trait;
use base64::Engine;
use flate2::write::GzEncoder;
use flate2::Compression;
use futures::StreamExt;
use gateway_core::provider::{
    LoginAccount, LoginPoll, LoginStart, Provider, ProviderError, RefreshedCredential,
};
use gateway_core::{AccountView, Balance, ChatDelta, ChatStream, CheckinOutcome, RemoteModel};
use serde_json::{json, Map, Value};

const CHAT_PATH: &str = "/v2/chat/completions";
const MODELS_PATH: &str = "/v2/models";
const CONFIG_PATH: &str = "/v3/config";
const REFRESH_PATH: &str = "/v2/plugin/auth/token/refresh";
/// Refresh a little over a week before expiry so the rotated refresh token
/// never gets close to its own (slightly later) deadline.
const REFRESH_LEAD_MS: i64 = 7 * 24 * 3600 * 1000;
const CHECKIN_STATUS_PATH: &str = "/billing/meter/checkin-activity-status";
const CN_CHECKIN_STATUS_PATH: &str = "/v2/billing/meter/checkin-activity-status";
const CHECKIN_CLAIM_PATH: &str = "/v2/billing/meter/daily-checkin";
const STREAK_PATH: &str = "/v2/activity/growth/streak";
const REDEEM_SUMMARY_PATH: &str = "/v2/activity/growth/redeem/summary";
const REDEEM_PATH: &str = "/v2/activity/growth/redeem";
const TRAVEL_STATUS_PATH: &str = "/v2/activity/growth/buddy/travel/status";
const TRAVEL_CLAIM_PATH: &str = "/v2/activity/growth/buddy/travel/claim";
const LOTTERY_CHANCES_PATH: &str = "/v2/activity/growth/lottery/chances";
const LOTTERY_SUMMARY_PATH: &str = "/v2/activity/growth/lottery/summary";
const LOTTERY_DRAW_PATH: &str = "/v2/activity/growth/lottery/draw";

// Captured official CLI / desktop identities (CN 5.13.1 / CLI 2.185.0,
// international CLI 2.181.0). Both deployments reject requests that omit the
// channel-verification ids below with `11128 request illegal`.
const CLI_VERSION: &str = "2.181.0";
const CLI_UA: &str = "CLI/2.181.0 CodeBuddy/2.181.0";
const WORKBUDDY_VERSION: &str = "5.13.2";
const CN_UA: &str = "WorkBuddy/5.13.2 WorkBuddy/5.13.2 CLI/2.185.0";
const STAINLESS_PACKAGE_VERSION: &str = "7.39.0";
const STAINLESS_NODE_VERSION: &str = "v22.21.1";
/// One in-provider retry after a channel-verification rejection. The upstream
/// message itself asks the client to resend; retrying more than once only feeds
/// the risk control.
const CHANNEL_BLOCK_RETRIES: usize = 1;

#[derive(Clone)]
struct ConversationContext {
    conversation_id: String,
    root_request_id: String,
    first_turn: bool,
}

#[derive(Clone)]
struct PendingLogin {
    state: String,
    base: String,
    region: String,
    expires_at: i64,
}

pub struct WorkBuddyProvider {
    logins: Mutex<HashMap<String, PendingLogin>>,
}

impl WorkBuddyProvider {
    pub fn new() -> Self {
        Self {
            logins: Mutex::new(HashMap::new()),
        }
    }

    /// Load an optional operator-provided CN device token early during server
    /// startup so an explicit error can explain the device-identity gate.
    pub fn configure_device_token() {
        // Validate and cache the value at startup; a missing token is allowed
        // for older CN accounts/global routes and is reported by chat when it
        // is actually required.
        let _ = cn_device_token();
    }

    fn base(account: &AccountView<'_>) -> String {
        if let Some(base) = account.base_url.filter(|s| !s.trim().is_empty()) {
            return base.trim_end_matches('/').to_string();
        }
        let global = matches!(
            account.region.map(|r| {
                let r = r.to_ascii_lowercase();
                r == "global" || r == "intl" || r == "international" || r == "saas"
            }),
            Some(true)
        );
        if global {
            "https://www.codebuddy.ai".into()
        } else {
            // Current WorkBuddy CN desktop/web entrypoint. The legacy
            // copilot.tencent.com host issues tokens that idsvc refuses to
            // refresh (12153 refresh token revoked).
            "https://www.workbuddy.cn".into()
        }
    }

    fn login_base(region: Option<&str>, base: Option<&str>) -> (String, String) {
        let global = matches!(
            region.map(|r| r.to_ascii_lowercase()),
            Some(r) if r == "global" || r == "intl" || r == "international" || r == "saas"
        );
        let base = base
            .filter(|b| !b.trim().is_empty())
            .map(|b| b.trim_end_matches('/').to_string())
            .unwrap_or_else(|| {
                if global {
                    "https://www.codebuddy.ai".into()
                } else {
                    "https://www.workbuddy.cn".into()
                }
            });
        let tag = if base.contains("codebuddy.ai") {
            "global"
        } else {
            "cn"
        };
        (base, tag.to_string())
    }

    fn login_headers(base: &str, extra_b3: bool) -> Vec<(&'static str, String)> {
        let host = reqwest::Url::parse(base)
            .ok()
            .and_then(|u| u.host_str().map(str::to_string))
            .unwrap_or_default();
        let global = base.contains("codebuddy.ai") || base.contains("workbuddy.ai");
        let mut headers = vec![
            ("Host", host.clone()),
            ("X-Domain", host),
            ("User-Agent", if global { CLI_UA } else { CN_UA }.to_string()),
            ("X-Product", "SaaS".to_string()),
            ("X-No-Authorization", "true".to_string()),
            ("X-No-User-Id", "true".to_string()),
            ("X-No-Enterprise-Id", "true".to_string()),
            ("X-No-Department-Info", "true".to_string()),
            ("X-Requested-With", "XMLHttpRequest".to_string()),
            ("X-CodeBuddy-Request", "1".to_string()),
            ("Accept", "application/json".to_string()),
        ];
        if extra_b3 {
            headers.push(("X-B3-TraceId", rand_hex(16)));
            headers.push(("X-B3-SpanId", rand_hex(16)));
            headers.push(("X-B3-Sampled", "1".to_string()));
        }
        headers
    }

    /// Headers that make an authenticated request look like the official
    /// client. The codebuddy.cn / codebuddy.ai gateways verify these per
    /// request; without the conversation/request ids they answer
    /// `400 {"code":11128,"msg":"request illegal"}` — "not sent from an
    /// official client" — before the model is reached.
    fn identity_headers(intl: bool) -> Vec<(&'static str, String)> {
        Self::identity_headers_for(intl, None)
    }

    /// Chat headers keep the conversation id stable across turns (an official
    /// CLI keeps `X-Conversation-ID` for the life of a session and mints a
    /// fresh `X-Request-ID` per request, equal to
    /// `X-Conversation-Message-ID`).
    fn chat_identity_headers(
        intl: bool,
        request: &Value,
        account: &AccountView<'_>,
    ) -> Vec<(&'static str, String)> {
        let mut salt = account.id.to_string();
        if let Some(uid) = jwt_subject(account.credential) {
            salt.push('\0');
            salt.push_str(&uid);
        }
        let ctx = conversation_context(request, &salt);
        Self::identity_headers_for(intl, Some(&ctx))
    }

    fn identity_headers_for(
        intl: bool,
        ctx: Option<&ConversationContext>,
    ) -> Vec<(&'static str, String)> {
        let message_id = uuid::Uuid::new_v4().simple().to_string();
        let trace_id = uuid::Uuid::new_v4().simple().to_string();
        let span_id: String = uuid::Uuid::new_v4()
            .simple()
            .to_string()
            .chars()
            .take(16)
            .collect();
        let (conversation_id, request_id, root_request_id) = match ctx {
            Some(ctx) => {
                let request_id = if ctx.first_turn {
                    ctx.root_request_id.clone()
                } else {
                    uuid::Uuid::new_v4().simple().to_string()
                };
                (
                    ctx.conversation_id.clone(),
                    request_id,
                    ctx.root_request_id.clone(),
                )
            }
            None => {
                let conversation_id = uuid::Uuid::new_v4().to_string();
                let request_id = uuid::Uuid::new_v4().simple().to_string();
                (conversation_id, request_id.clone(), request_id)
            }
        };
        let (ua, ide_name, ide_type, ide_version, client_version) = if intl {
            (CLI_UA, "CLI", "CLI", CLI_VERSION, CLI_VERSION)
        } else {
            (
                CN_UA,
                "WorkBuddy",
                "WorkBuddy",
                WORKBUDDY_VERSION,
                WORKBUDDY_VERSION,
            )
        };
        let parent_span_id: String = uuid::Uuid::new_v4()
            .simple()
            .to_string()
            .chars()
            .take(16)
            .collect();
        let mut headers = vec![
            ("X-Request-ID", message_id.clone()),
            ("X-Conversation-ID", conversation_id),
            ("X-Conversation-Request-ID", request_id),
            ("X-Conversation-Message-ID", message_id),
            ("X-Root-Request-ID", root_request_id),
            ("X-Trace-ID", trace_id.clone()),
            ("traceparent", format!("00-{trace_id}-{span_id}-01")),
            ("b3", format!("{trace_id}-{span_id}-1")),
            ("X-B3-TraceId", trace_id),
            ("X-B3-SpanId", span_id),
            ("X-B3-ParentSpanId", parent_span_id),
            ("X-B3-Sampled", "1".to_string()),
            ("X-Requested-With", "XMLHttpRequest".to_string()),
            ("X-CodeBuddy-Request", "1".to_string()),
            ("X-Agent-Intent", "craft".to_string()),
            ("X-Agent-Purpose", "conversation".to_string()),
            ("X-Agent-Type", "main".to_string()),
            ("X-Agent-Runtime", "local-agent".to_string()),
            ("X-Private-Data", "false".to_string()),
            ("X-IDE-Name", ide_name.to_string()),
            ("X-IDE-Type", ide_type.to_string()),
            ("X-IDE-Version", ide_version.to_string()),
            ("User-Agent", ua.to_string()),
            ("x-stainless-arch", "x64".to_string()),
            ("x-stainless-lang", "js".to_string()),
            (
                "x-stainless-os",
                if intl { "Linux" } else { "Windows" }.to_string(),
            ),
            (
                "x-stainless-package-version",
                STAINLESS_PACKAGE_VERSION.to_string(),
            ),
            ("x-stainless-retry-count", "0".to_string()),
            ("x-stainless-runtime", "node".to_string()),
            (
                "x-stainless-runtime-version",
                STAINLESS_NODE_VERSION.to_string(),
            ),
            ("x-stainless-timeout", "1200".to_string()),
        ];
        // The CN desktop build also sends its app identity; the international
        // CLI does not (captured 5.13.1 vs 2.181.0).
        if !intl {
            headers.push(("X-Client-Version", client_version.to_string()));
            headers.push(("X-Client-Platform", "windows".to_string()));
            headers.push(("X-Client-Product", "WorkBuddy".to_string()));
            headers.push(("X-Agent-Core", "agent-cli".to_string()));
            if let Some(token) = cn_device_token() {
                headers.push(("X-Device-Token", token));
            }
        }
        headers
    }

    fn uses_intl(account: &AccountView<'_>, base: &str) -> bool {
        Self::is_global(account)
            || base.contains("codebuddy.ai")
            || base.contains("workbuddy.ai")
    }

    fn apply_auth_with_identity(
        req: reqwest::RequestBuilder,
        token: &str,
        account: &AccountView<'_>,
        base: &str,
        headers: Vec<(&'static str, String)>,
    ) -> reqwest::RequestBuilder {
        let intl = Self::uses_intl(account, base);
        // The two intl brand hosts issue non-interchangeable tokens, so follow
        // the account's own base instead of hard-coding one.
        let domain = if intl {
            reqwest::Url::parse(base)
                .ok()
                .and_then(|u| u.host_str().map(str::to_string))
                .unwrap_or_else(|| "www.codebuddy.ai".into())
        } else {
            // WorkBuddy desktop uses the product domain (`workbuddy.cn`), not
            // the JWT issuer host (`www.workbuddy.cn`) or CodeBuddy's domain.
            // A mismatched X-Domain is rejected at the APISIX edge.
            if account
                .base_url
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false)
            {
                jwt_issuer_host(token).unwrap_or_else(|| "www.codebuddy.cn".into())
            } else {
                "workbuddy.cn".into()
            }
        };
        let mut req = req
            .header("Authorization", format!("Bearer {token}"))
            .header("X-Domain", domain)
            .header("X-Product", "SaaS");
        // X-API-Key is required by /v3/config but rejected by chat/billing for
        // OAuth JWTs (401 not_found), so it is added only on model requests.
        if token.starts_with("ck_") {
            req = req.header("X-Api-Key", token);
        }
        for (key, value) in headers {
            req = req.header(key, value);
        }
        if !token.starts_with("ck_") {
            if let Some(uid) = jwt_subject(token) {
                if !intl {
                    // 5.13.x CN desktop sends its identity shape on every
                    // authenticated first-party call: X-Auth-Method + a
                    // base64 X-Userinfo envelope. Missing them is a client
                    // fingerprint mismatch that gets the session revoked.
                    let userinfo = json!({
                        "uin": uid,
                        "token_source": "bearer",
                    })
                    .to_string();
                    let userinfo =
                        base64::engine::general_purpose::STANDARD.encode(userinfo.as_bytes());
                    req = req
                        .header("X-Userinfo", userinfo)
                        .header("X-Auth-Method", "bearer");
                }
                req = req.header("X-User-Id", uid);
            }
        }
        req
    }

    fn apply_auth(
        req: reqwest::RequestBuilder,
        token: &str,
        account: &AccountView<'_>,
        base: &str,
    ) -> reqwest::RequestBuilder {
        let intl = Self::uses_intl(account, base);
        let headers = Self::identity_headers(intl);
        Self::apply_auth_with_identity(req, token, account, base, headers)
    }

    fn apply_chat_auth(
        req: reqwest::RequestBuilder,
        token: &str,
        account: &AccountView<'_>,
        base: &str,
        request: &Value,
    ) -> reqwest::RequestBuilder {
        let intl = Self::uses_intl(account, base);
        let headers = Self::chat_identity_headers(intl, request, account);
        Self::apply_auth_with_identity(req, token, account, base, headers)
    }

    /// Domain + refresh-source header for a refresh request. CN tokens are
    /// bound to the WorkBuddy product domain; the domain must match the target
    /// host, otherwise the gateway answers `401 Authorization Required`.
    fn refresh_domain(account: &AccountView<'_>, base: &str, intl: bool) -> String {
        if intl {
            return reqwest::Url::parse(base)
                .ok()
                .and_then(|u| u.host_str().map(str::to_string))
                .unwrap_or_else(|| "www.codebuddy.ai".into());
        }
        // A custom base URL (tests / self-hosted mirror) still belongs to the
        // credential's own realm, so keep following the JWT issuer.
        if account
            .base_url
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            return jwt_issuer_host(account.credential)
                .unwrap_or_else(|| "www.codebuddy.cn".into());
        }
        let host = reqwest::Url::parse(base)
            .ok()
            .and_then(|u| u.host_str().map(str::to_string))
            .or_else(|| jwt_issuer_host(account.credential))
            .unwrap_or_else(|| "www.workbuddy.cn".into());
        match host.as_str() {
            "www.workbuddy.cn" => "workbuddy.cn".into(),
            other => other.into(),
        }
    }

    fn apply_refresh_auth(
        req: reqwest::RequestBuilder,
        token: &str,
        account: &AccountView<'_>,
        base: &str,
        intl: bool,
    ) -> reqwest::RequestBuilder {
        let domain = Self::refresh_domain(account, base, intl);
        let mut req = req
            .header("Authorization", format!("Bearer {token}"))
            .header("X-Domain", domain)
            .header("X-Product", "SaaS");
        for (key, value) in Self::identity_headers(intl) {
            req = req.header(key, value);
        }
        if let Some(uid) = jwt_subject(token) {
            req = req.header("X-User-Id", uid);
        }
        req
    }

    fn is_global(account: &AccountView<'_>) -> bool {
        if matches!(
            account.region.map(|r| r.to_ascii_lowercase()),
            Some(r) if r == "global" || r == "intl" || r == "international" || r == "saas"
        ) {
            return true;
        }
        let base = Self::base(account);
        base.contains("codebuddy.ai") || base.contains("workbuddy.ai")
    }

    /// CN billing, chat and models all live on `www.workbuddy.cn` in current
    /// clients; keep copilot.tencent.com as a legacy fallback. A user base
    /// override or an intl account has exactly one billing host.
    fn billing_bases(account: &AccountView<'_>) -> Vec<String> {
        let base = Self::base(account);
        if Self::is_global(account) || account.base_url.is_some() {
            return vec![base];
        }
        let primary = "https://www.workbuddy.cn".to_string();
        if primary == base {
            vec![base]
        } else {
            vec![primary, base]
        }
    }

    fn checkin_request(
        client: &reqwest::Client,
        url: &str,
        account: &AccountView<'_>,
        base: &str,
    ) -> reqwest::RequestBuilder {
        Self::api_post(client, url, account, base).json(&json!({}))
    }

    async fn checkin_flow(
        client: &reqwest::Client,
        account: &AccountView<'_>,
        base: &str,
        global: bool,
    ) -> Result<CheckinOutcome, ProviderError> {
        // Domestic billing uses the `/v2` status route; the intl deployment
        // exposes the same probe without the version prefix.
        let status_path = if global {
            CHECKIN_STATUS_PATH
        } else {
            CN_CHECKIN_STATUS_PATH
        };
        let status_resp =
            Self::checkin_request(client, &format!("{base}{status_path}"), account, base)
                .send()
                .await
                .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
        let status = status_resp.status().as_u16();
        let text = status_resp.text().await.unwrap_or_default();
        match parse_checkin_activity(status, &text)? {
            CheckinActivity::Already(message) => Ok(CheckinOutcome {
                status: "already".into(),
                message,
                reward: None,
            }),
            CheckinActivity::Inactive(message) if global => Ok(CheckinOutcome {
                status: "skipped".into(),
                message,
                reward: None,
            }),
            // CN `checkin-activity-status` and `daily-checkin` are known to
            // disagree (status says inactive while the claim returns
            // "already checked in"), so still try the claim there.
            CheckinActivity::Inactive(_) | CheckinActivity::Active => {
                Self::claim_daily(client, account, base).await
            }
        }
    }

    fn api_get(
        client: &reqwest::Client,
        url: &str,
        account: &AccountView<'_>,
        base: &str,
    ) -> reqwest::RequestBuilder {
        Self::apply_auth(client.get(url), account.credential, account, base)
            .timeout(std::time::Duration::from_secs(20))
            .header("Accept", "application/json")
            .header("Origin", base)
            .header("Referer", format!("{base}/profile/growth-center"))
    }

    fn api_post(
        client: &reqwest::Client,
        url: &str,
        account: &AccountView<'_>,
        base: &str,
    ) -> reqwest::RequestBuilder {
        Self::apply_auth(client.post(url), account.credential, account, base)
            .timeout(std::time::Duration::from_secs(20))
            .header("Accept", "application/json")
            .header("Origin", base)
            .header("Referer", format!("{base}/profile/growth-center"))
    }

    async fn claim_daily(
        client: &reqwest::Client,
        account: &AccountView<'_>,
        base: &str,
    ) -> Result<CheckinOutcome, ProviderError> {
        let resp = Self::checkin_request(
            client,
            &format!("{base}{CHECKIN_CLAIM_PATH}"),
            account,
            base,
        )
        .send()
        .await
        .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        parse_checkin_response(status, &text)
    }

    /// Claim only benefits that reset on a known cycle. One-shot gifts and
    /// compensation are deliberately not touched; task rewards are also left
    /// alone because their rows do not expose a recurrence flag.
    async fn claim_cn_periodic(
        client: &reqwest::Client,
        account: &AccountView<'_>,
        base: &str,
    ) -> BenefitClaims {
        let mut claims = BenefitClaims::default();
        Self::claim_streak_tiers(client, account, base, &mut claims).await;
        Self::claim_travel_gift(client, account, base, &mut claims).await;
        Self::claim_lottery_chances(client, account, base, &mut claims).await;
        claims
    }

    async fn claim_streak_tiers(
        client: &reqwest::Client,
        account: &AccountView<'_>,
        base: &str,
        claims: &mut BenefitClaims,
    ) {
        let (status, value) = match read_json(Self::api_get(
            client,
            &format!("{base}{STREAK_PATH}"),
            account,
            base,
        ))
        .await
        {
            Ok(v) => v,
            Err(e) => {
                claims.warn("连登状态", e);
                return;
            }
        };
        if !response_ok(status, &value) {
            if reportable_status(status) {
                claims.warn("连登状态", format!("HTTP {status}"));
            }
            return;
        }
        let data = data_of(&value);
        let days = numeric(
            data.pointer("/streak/days")
                .or_else(|| data.get("streak_days"))
                .unwrap_or(&Value::Null),
        )
        .unwrap_or(0.0);
        let redemption = data.get("redemption_status");
        let mut summary: Option<Value> = None;
        for (tier, need, label) in [
            ("7d", 7.0, "7天"),
            ("14d", 14.0, "14天"),
            ("28d", 28.0, "28天"),
        ] {
            let key = format!("tier_{tier}_status");
            let mut tier_status = redemption
                .and_then(|r| r.get(&key))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if tier_status.is_empty() {
                if summary.is_none() {
                    summary = read_json(Self::api_get(
                        client,
                        &format!("{base}{REDEEM_SUMMARY_PATH}"),
                        account,
                        base,
                    ))
                    .await
                    .ok()
                    .filter(|(s, v)| response_ok(*s, v))
                    .map(|(_, v)| v);
                }
                let summary_key = match tier {
                    "7d" => "starter_status",
                    "14d" => "advanced_status",
                    _ => "legendary_status",
                };
                tier_status = summary
                    .as_ref()
                    .and_then(|v| v.pointer("/data"))
                    .and_then(|d| d.get(summary_key))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
            }
            if tier_status == "claimed" || tier_status == "locked" {
                continue;
            }
            if tier_status != "available" && days < need {
                continue;
            }
            let body = json!({
                "tier": tier,
                "client_token": format!("redeem-{tier}-{}", uuid::Uuid::new_v4()),
            });
            let (status, value) = match read_json(
                Self::api_post(client, &format!("{base}{REDEEM_PATH}"), account, base).json(&body),
            )
            .await
            {
                Ok(v) => v,
                Err(e) => {
                    claims.warn(&format!("连登{label}兑换"), e);
                    break;
                }
            };
            if response_ok(status, &value) {
                let data = data_of(&value);
                let reward = credit_reward(&value);
                claims.reward += reward.unwrap_or(0.0);
                claims.claimed += 1;
                let extra = data
                    .get("cards_granted")
                    .and_then(numeric)
                    .map(|n| format!(" +{}补签卡", fmt_num(n)))
                    .unwrap_or_default();
                let note = match reward {
                    Some(n) if n > 0.0 => {
                        format!("连登{label}兑换+{}积分{extra}", fmt_num(n))
                    }
                    _ => format!("连登{label}兑换{extra}"),
                };
                claims.notes.push(note);
            } else if json_code(&value) == Some(409) || status == 403 {
                continue;
            } else {
                if reportable_status(status) {
                    claims.warn(&format!("连登{label}兑换"), format!("HTTP {status}"));
                }
                break;
            }
        }
    }

    async fn claim_travel_gift(
        client: &reqwest::Client,
        account: &AccountView<'_>,
        base: &str,
        claims: &mut BenefitClaims,
    ) {
        let (status, value) = match read_json(Self::api_get(
            client,
            &format!("{base}{TRAVEL_STATUS_PATH}"),
            account,
            base,
        ))
        .await
        {
            Ok(v) => v,
            Err(e) => {
                claims.warn("旅行状态", e);
                return;
            }
        };
        if !response_ok(status, &value) {
            if reportable_status(status) {
                claims.warn("旅行状态", format!("HTTP {status}"));
            }
            return;
        }
        let data = data_of(&value);
        let state = data
            .get("state")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if state != "arrived" {
            return;
        }
        let Some(record_id) = data.get("record_id").filter(|v| !v.is_null()) else {
            return;
        };
        if record_id.as_i64() == Some(0) || record_id.as_str() == Some("") {
            return;
        }
        let body = json!({ "record_id": record_id });
        let (status, value) = match read_json(
            Self::api_post(client, &format!("{base}{TRAVEL_CLAIM_PATH}"), account, base)
                .json(&body),
        )
        .await
        {
            Ok(v) => v,
            Err(e) => {
                claims.warn("旅行礼物", e);
                return;
            }
        };
        if response_ok(status, &value) {
            let reward = credit_reward(&value).unwrap_or(0.0);
            claims.reward += reward;
            claims.claimed += 1;
            claims.notes.push(if reward > 0.0 {
                format!("旅行到达礼物+{}积分", fmt_num(reward))
            } else {
                "旅行到达礼物已领取".into()
            });
        } else if reportable_status(status) {
            claims.warn("旅行礼物", format!("HTTP {status}"));
        }
    }

    async fn claim_lottery_chances(
        client: &reqwest::Client,
        account: &AccountView<'_>,
        base: &str,
        claims: &mut BenefitClaims,
    ) {
        let (status, value) = match read_json(Self::api_get(
            client,
            &format!("{base}{LOTTERY_CHANCES_PATH}"),
            account,
            base,
        ))
        .await
        {
            Ok(v) => v,
            Err(e) => {
                claims.warn("抽奖次数", e);
                return;
            }
        };
        let mut chances = if response_ok(status, &value) {
            ["balance", "chances", "remaining"]
                .iter()
                .find_map(|k| data_of(&value).get(*k).and_then(numeric))
                .unwrap_or(0.0)
        } else {
            if reportable_status(status) {
                claims.warn("抽奖次数", format!("HTTP {status}"));
            }
            0.0
        };
        if chances <= 0.0 {
            if let Ok((status, value)) = read_json(Self::api_get(
                client,
                &format!("{base}{LOTTERY_SUMMARY_PATH}"),
                account,
                base,
            ))
            .await
            {
                if response_ok(status, &value) {
                    chances = ["chances", "balance"]
                        .iter()
                        .find_map(|k| data_of(&value).get(*k).and_then(numeric))
                        .unwrap_or(0.0);
                }
            }
        }
        let draws = chances.clamp(0.0, 20.0) as usize;
        if draws == 0 {
            return;
        }
        let mut won = 0usize;
        for _ in 0..draws {
            let body = json!({ "client_token": format!("draw-{}", uuid::Uuid::new_v4()) });
            let (status, value) = match read_json(
                Self::api_post(client, &format!("{base}{LOTTERY_DRAW_PATH}"), account, base)
                    .json(&body),
            )
            .await
            {
                Ok(v) => v,
                Err(e) => {
                    claims.warn("抽奖", e);
                    break;
                }
            };
            if response_ok(status, &value) {
                won += 1;
                claims.reward += credit_reward(&value).unwrap_or(0.0);
            } else {
                if reportable_status(status) {
                    claims.warn("抽奖", format!("HTTP {status}"));
                }
                break;
            }
        }
        if won > 0 {
            claims.claimed += won;
            claims.notes.push(format!("抽奖 {won} 次"));
        }
    }
}

impl Default for WorkBuddyProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
struct BenefitClaims {
    notes: Vec<String>,
    warnings: Vec<String>,
    reward: f64,
    claimed: usize,
}

impl BenefitClaims {
    fn warn(&mut self, label: &str, detail: impl std::fmt::Display) {
        let detail = detail.to_string();
        let detail: String = detail.chars().take(80).collect();
        self.warnings.push(format!("{label}未领取（{detail}）"));
    }
}

fn combine_checkin(daily: CheckinOutcome, benefits: BenefitClaims) -> CheckinOutcome {
    let mut parts = Vec::new();
    if !daily.message.trim().is_empty() {
        parts.push(daily.message);
    }
    parts.extend(benefits.notes);
    if !benefits.warnings.is_empty() {
        parts.push(format!("福利提示: {}", benefits.warnings.join("；")));
    }
    let reward = daily.reward.unwrap_or(0.0) + benefits.reward;
    CheckinOutcome {
        status: if benefits.claimed > 0 {
            "success".into()
        } else {
            daily.status
        },
        message: parts.join("；"),
        reward: if reward > 0.0 { Some(reward) } else { None },
    }
}

fn json_code(value: &Value) -> Option<i64> {
    value.get("code").and_then(|c| {
        c.as_i64()
            .or_else(|| c.as_str().and_then(|s| s.parse().ok()))
    })
}

fn data_of(value: &Value) -> &Value {
    value.get("data").unwrap_or(value)
}

fn response_ok(status: u16, value: &Value) -> bool {
    (200..300).contains(&status) && json_code(value).map(|c| c == 0).unwrap_or(true)
}

fn reportable_status(status: u16) -> bool {
    status == 401 || status == 403 || status >= 500
}

/// First credit-like reward in a claim/draw receipt. Energy is intentionally
/// not added: it is a different unit from the credits shown in statistics.
fn credit_reward(value: &Value) -> Option<f64> {
    let data = data_of(value);
    [
        "credit",
        "credits",
        "reward_credit",
        "credit_granted",
        "prize_credit",
        "amount",
    ]
    .iter()
    .find_map(|key| data.get(*key).and_then(numeric))
}

async fn read_json(req: reqwest::RequestBuilder) -> Result<(u16, Value), String> {
    let resp = req.send().await.map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    let value = serde_json::from_str(&text).unwrap_or(Value::Null);
    Ok((status, value))
}

fn fmt_num(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

fn looks_like_model_plan_gate(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    let mentions_model = body.contains("模型") || lower.contains("model");
    let mentions_denial = body.contains("不可用")
        || body.contains("不支持")
        || body.contains("无权限")
        || body.contains("订阅")
        || body.contains("套餐")
        || lower.contains("pricingurl")
        || lower.contains("not available")
        || lower.contains("not supported")
        || lower.contains("subscription")
        || lower.contains("permission")
        || lower.contains("plan");
    mentions_model && mentions_denial || lower.contains("pricingurl")
}

/// Hosts to try for token refresh, ordered by the credential's own issuer so
/// CN/global or CodeBuddy/WorkBuddy tokens hit the matching plugin endpoint.
fn refresh_bases(account: &AccountView<'_>) -> Vec<String> {
    let base = WorkBuddyProvider::base(account);
    if account
        .base_url
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
    {
        return vec![base];
    }
    let mut out: Vec<String> = Vec::new();
    let mut push = |value: &str| {
        let value = value.trim_end_matches('/').to_string();
        if !value.is_empty() && !out.contains(&value) {
            out.push(value);
        }
    };
    if let Some(host) = jwt_issuer_host(account.credential) {
        match host.as_str() {
            // CN WorkBuddy tokens refresh on the current product entrypoint
            // (www.workbuddy.cn). Older codebuddy.cn / copilot.tencent.com
            // hosts are only fallbacks: idsvc revokes the session with 12153
            // when a refresh token is presented there.
            "www.workbuddy.cn" => push("https://www.workbuddy.cn"),
            "www.codebuddy.cn" => {
                push("https://www.workbuddy.cn");
                push("https://www.codebuddy.cn");
            }
            "copilot.tencent.com" => {
                push("https://www.workbuddy.cn");
                push("https://copilot.tencent.com");
            }
            "www.workbuddy.ai" => push("https://www.workbuddy.ai"),
            "www.codebuddy.ai" => push("https://www.codebuddy.ai"),
            _ => {}
        }
    }
    push(&base);
    if WorkBuddyProvider::is_global(account) {
        push("https://www.codebuddy.ai");
        push("https://www.workbuddy.ai");
    } else {
        push("https://www.workbuddy.cn");
        push("https://copilot.tencent.com");
    }
    out
}

fn norm_timestamp_ms(value: f64) -> Option<i64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    // Some upstream builds return seconds while others return milliseconds.
    if value < 100_000_000_000.0 {
        Some((value * 1000.0) as i64)
    } else {
        Some(value as i64)
    }
}

fn parse_refresh_response(
    value: &Value,
    old_refresh: &str,
    now: i64,
) -> Result<RefreshedCredential, String> {
    let code = value.get("code").and_then(|c| {
        c.as_i64()
            .or_else(|| c.as_str().and_then(|s| s.parse().ok()))
    });
    if code != Some(0) {
        let msg = value
            .get("msg")
            .or_else(|| value.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("");
        return Err(format!(
            "code={}: {}",
            code.map(|c| c.to_string()).unwrap_or_else(|| "?".into()),
            msg
        ));
    }
    let outer = value
        .get("data")
        .filter(|d| d.is_object())
        .ok_or_else(|| "续期响应缺少 data".to_string())?;
    // Some builds wrap the token payload one level deeper (`data.data`).
    let contains_token = |v: &Value| {
        ["accessToken", "access_token", "token"]
            .iter()
            .any(|k| v.get(*k).and_then(Value::as_str).map(|s| !s.trim().is_empty()).unwrap_or(false))
    };
    let data = if contains_token(outer) {
        outer
    } else {
        outer
            .get("data")
            .filter(|d| d.is_object())
            .unwrap_or(outer)
    };
    let credential = ["accessToken", "access_token", "token"]
        .iter()
        .find_map(|k| data.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "续期响应缺少 accessToken".to_string())?
        .to_string();
    let refresh_token = ["refreshToken", "refresh_token"]
        .iter()
        .find_map(|k| data.get(*k).and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            let old = old_refresh.trim();
            (!old.is_empty()).then(|| old.to_string())
        });
    let expires_at = ["expiresAt", "expires_at"]
        .iter()
        .find_map(|k| data.get(*k).and_then(numeric).and_then(norm_timestamp_ms))
        .or_else(|| {
            ["expiresIn", "expires_in"]
                .iter()
                .find_map(|k| data.get(*k).and_then(numeric))
                .filter(|secs| *secs > 0.0)
                .map(|secs| now + (secs * 1000.0) as i64)
        })
        .or_else(|| jwt_expiry_ms(&credential));
    Ok(RefreshedCredential {
        credential,
        refresh_token,
        expires_at,
    })
}

fn refresh_failure(status: u16, text: &str) -> ProviderError {
    let msg = format!(
        "HTTP {status}: {}",
        text.chars().take(300).collect::<String>()
    );
    match status {
        429 => ProviderError::RateLimited {
            message: format!("令牌续期限流: {msg}"),
            retry_after_ms: 60_000,
        },
        400 | 401 | 403 => ProviderError::Auth(format!("令牌续期被拒绝（需重新授权）: {msg}")),
        // The gateway/proxy may have forwarded the request before failing;
        // the one-shot refresh token might already be consumed upstream, so
        // the caller must not replay it automatically.
        408 | 500..=599 => ProviderError::RefreshUncertain(format!("令牌续期结果未知: {msg}")),
        _ => ProviderError::Unavailable(format!("令牌续期失败: {msg}")),
    }
}

fn refresh_body_failure(text: &str, detail: &str) -> ProviderError {
    let lowered = text.to_ascii_lowercase();
    let dead = lowered.contains("expired")
        || lowered.contains("invalid")
        || lowered.contains("revoked")
        || lowered.contains("format error")
        || detail.contains("12153")
        || detail.contains("10001");
    let msg = format!(
        "{}: {}",
        detail,
        text.chars().take(300).collect::<String>()
    );
    if dead {
        ProviderError::Auth(format!("刷新令牌已失效（需重新授权）: {msg}"))
    } else {
        ProviderError::Unavailable(format!("令牌续期失败: {msg}"))
    }
}

fn is_channel_block(status: u16, body: &str) -> bool {
    if !matches!(status, 400 | 403) {
        return false;
    }
    let lowered = body.to_ascii_lowercase();
    body.contains("11128")
        || lowered.contains("illegal api invocation")
        || lowered.contains("unapproved channel")
        || lowered.contains("first message is not system prompt")
        || lowered.contains("request illegal")
}

fn classify(status: u16, body: &str) -> ProviderError {
    let msg = format!(
        "HTTP {status}: {}",
        body.chars().take(400).collect::<String>()
    );
    // A model/plan gate can ride 401/403; keep it as an account-scoped bad
    // request instead of treating it as an invalid credential that disables
    // the account.
    if matches!(status, 401 | 403) && looks_like_model_plan_gate(body) {
        return ProviderError::BadRequest(msg);
    }
    match status {
        401 | 403 => ProviderError::Auth(msg),
        429 => ProviderError::RateLimited {
            message: msg,
            retry_after_ms: 60_000,
        },
        _ if (400..500).contains(&status) => ProviderError::BadRequest(msg),
        _ => ProviderError::Unavailable(msg),
    }
}

#[async_trait]
impl Provider for WorkBuddyProvider {
    fn id(&self) -> &'static str {
        "workbuddy"
    }

    fn name(&self) -> &'static str {
        "WorkBuddy / CodeBuddy"
    }

    fn default_base_url(&self) -> &'static str {
        "https://www.workbuddy.cn"
    }

    fn credential_identity(&self, credential: &str) -> Option<String> {
        jwt_remote_id(credential)
    }

    fn supports_login(&self) -> bool {
        true
    }

    async fn start_login(
        &self,
        client: &reqwest::Client,
        region: Option<&str>,
        base: Option<&str>,
    ) -> Result<LoginStart, ProviderError> {
        let (base, tag) = Self::login_base(region, base);
        let nonce = rand_hex(8);
        let platform = if tag == "global" { "CLI" } else { "workbuddy" };
        let url = format!("{base}/v2/plugin/auth/state?platform={platform}&nonce={nonce}");
        let mut req = client
            .post(url)
            .timeout(std::time::Duration::from_secs(20))
            .json(&json!({ "nonce": nonce }));
        for (k, v) in Self::login_headers(&base, false) {
            req = req.header(k, v);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status >= 400 {
            return Err(classify(status, &text));
        }
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Unavailable(format!("登录响应解析失败: {e}")))?;
        let auth_url = value
            .pointer("/data/authUrl")
            .and_then(Value::as_str)
            .unwrap_or("");
        let state = value
            .pointer("/data/state")
            .and_then(Value::as_str)
            .unwrap_or("");
        if auth_url.is_empty() || state.is_empty() {
            return Err(ProviderError::Unavailable(format!(
                "上游未返回授权链接: {}",
                text.chars().take(300).collect::<String>()
            )));
        }
        let flow_id = uuid::Uuid::new_v4().to_string();
        let now = gateway_core::now_ms();
        self.logins.lock().unwrap().insert(
            flow_id.clone(),
            PendingLogin {
                state: state.to_string(),
                base,
                region: tag,
                expires_at: now + 10 * 60 * 1000,
            },
        );
        Ok(LoginStart {
            flow_id,
            url: auth_url.to_string(),
            message: "在浏览器中完成 WorkBuddy / CodeBuddy 登录".into(),
            expires_at: Some(now + 10 * 60 * 1000),
        })
    }

    async fn poll_login(
        &self,
        client: &reqwest::Client,
        flow_id: &str,
    ) -> Result<LoginPoll, ProviderError> {
        let pending = self.logins.lock().unwrap().get(flow_id).cloned();
        let Some(pending) = pending else {
            return Ok(LoginPoll::Expired {
                message: "登录会话不存在或已结束".into(),
            });
        };
        if gateway_core::now_ms() > pending.expires_at {
            self.logins.lock().unwrap().remove(flow_id);
            return Ok(LoginPoll::Expired {
                message: "登录链接已过期，请重新获取".into(),
            });
        }
        let url = format!(
            "{}/v2/plugin/auth/token?state={}",
            pending.base,
            urlencode(&pending.state)
        );
        let mut req = client.get(url).timeout(std::time::Duration::from_secs(20));
        for (k, v) in Self::login_headers(&pending.base, true) {
            req = req.header(k, v);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status >= 400 {
            return Err(classify(status, &text));
        }
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Unavailable(format!("授权轮询解析失败: {e}")))?;
        let code = value.get("code").and_then(|c| {
            c.as_i64()
                .or_else(|| c.as_str().and_then(|s| s.parse().ok()))
        });
        if code == Some(11217) {
            return Ok(LoginPoll::Pending {
                message: "等待浏览器完成授权".into(),
            });
        }
        if code != Some(0) {
            return Ok(LoginPoll::Failed {
                message: format!(
                    "授权失败 code={}: {}",
                    code.unwrap_or(-1),
                    text.chars().take(300).collect::<String>()
                ),
            });
        }
        let data = value.get("data").cloned().unwrap_or(Value::Null);
        let credential = ["accessToken", "token"]
            .iter()
            .find_map(|k| data.get(*k).and_then(Value::as_str))
            .unwrap_or("")
            .to_string();
        if credential.is_empty() {
            return Ok(LoginPoll::Pending {
                message: "等待授权令牌".into(),
            });
        }
        let name = jwt_name(&credential).unwrap_or_else(|| {
            let tail: String = credential
                .chars()
                .rev()
                .take(6)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            format!("WorkBuddy {} {tail}", pending.region)
        });
        let remote_id = jwt_remote_id(&credential);
        let refresh_token = data
            .get("refreshToken")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let expires_at = data
            .get("expiresIn")
            .and_then(Value::as_i64)
            .filter(|n| *n > 0)
            .map(|secs| gateway_core::now_ms() + secs * 1000);
        self.logins.lock().unwrap().remove(flow_id);
        Ok(LoginPoll::Success(LoginAccount {
            name,
            remote_id,
            credential,
            refresh_token,
            expires_at,
            region: Some(pending.region),
            base_url: None,
        }))
    }

    async fn cancel_login(&self, flow_id: &str) {
        self.logins.lock().unwrap().remove(flow_id);
    }

    fn credential_needs_refresh(&self, account: &AccountView<'_>) -> bool {
        if account.credential.starts_with("ck_") {
            return false;
        }
        if account
            .refresh_token
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            return false;
        }
        let expires_at = account
            .expires_at
            .filter(|t| *t > 0)
            .or_else(|| jwt_expiry_ms(account.credential));
        expires_at
            .map(|t| t - gateway_core::now_ms() <= REFRESH_LEAD_MS)
            .unwrap_or(false)
    }

    async fn refresh_credential(
        &self,
        client: &reqwest::Client,
        account: &AccountView<'_>,
    ) -> Result<Option<RefreshedCredential>, ProviderError> {
        let refresh_token = account.refresh_token.map(str::trim).unwrap_or("");
        if refresh_token.is_empty() || account.credential.starts_with("ck_") {
            return Ok(None);
        }
        if !Self::is_global(account) && account.base_url.is_none() && cn_device_token().is_none() {
            return Err(ProviderError::Unavailable(
                "WorkBuddy CN 5.13.x 需要设备令牌 X-Device-Token，请配置 WORKBUDDY_DEVICE_TOKEN_FILE 或数据目录 workbuddy-device-token".into(),
            ));
        }
        let mut route_errors = Vec::new();
        for base in refresh_bases(account) {
            let intl = Self::is_global(account)
                || base.contains("codebuddy.ai")
                || base.contains("workbuddy.ai");
            // Real CN clients send `plugin`; the intl plugin uses `ide-main`.
            let source = if intl { "ide-main" } else { "plugin" };
            let mut req = Self::apply_refresh_auth(
                client.post(format!("{base}{REFRESH_PATH}")),
                account.credential,
                account,
                &base,
                intl,
            )
            .timeout(std::time::Duration::from_secs(20))
            .header("Accept", "application/json, text/plain, */*")
            .header("X-Refresh-Token", refresh_token)
            .header("X-Auth-Refresh-Source", source)
            .json(&json!({}));
            if !intl {
                req = req.header("Accept-Language", "zh-CN");
            }
            let resp = match req.send().await {
                Ok(resp) => resp,
                Err(err) if err.is_connect() => {
                    // Failed before the request was written (DNS/TLS/connect),
                    // so the refresh token was definitely not consumed.
                    return Err(ProviderError::Unavailable(format!(
                        "令牌续期请求失败: {err}"
                    )));
                }
                Err(err) => {
                    return Err(ProviderError::RefreshUncertain(format!(
                        "令牌续期请求结果未知: {err}"
                    )));
                }
            };
            let status = resp.status().as_u16();
            let text = match resp.text().await {
                Ok(text) => text,
                Err(err) if status < 400 => {
                    return Err(ProviderError::RefreshUncertain(format!(
                        "令牌续期响应读取失败: {err}"
                    )));
                }
                Err(_) => String::new(),
            };
            let route_miss = matches!(status, 404 | 405)
                // APISIX rejects a wrong host/domain with an HTML 401 before
                // the auth service sees the refresh token; try the next realm
                // host instead of treating it as a dead credential.
                || (matches!(status, 401 | 403)
                    && serde_json::from_str::<Value>(&text).is_err());
            if route_miss {
                route_errors.push(format!("{base} HTTP {status}"));
                continue;
            }
            if status >= 400 {
                return Err(refresh_failure(status, &text));
            }
            let value: Value = match serde_json::from_str(&text) {
                Ok(value) => value,
                Err(err) => {
                    // A 2xx response may already carry a rotated token pair
                    // that we failed to parse; never replay the old token.
                    return Err(ProviderError::RefreshUncertain(format!(
                        "令牌续期响应解析失败: {err}"
                    )));
                }
            };
            return match parse_refresh_response(&value, refresh_token, gateway_core::now_ms()) {
                Ok(creds) => Ok(Some(creds)),
                Err(detail) => Err(refresh_body_failure(&text, &detail)),
            };
        }
        Err(ProviderError::Unavailable(format!(
            "令牌续期端点不可用: {}",
            route_errors.join("; ")
        )))
    }

    fn fallback_models(&self) -> Vec<RemoteModel> {
        // Current CodeBuddy CLI catalog (captured from /v3/config
        // data.agents[].models + data.models). Keep this in sync with the
        // live list; it is only used when model discovery is throttled.
        [
            ("hy4std", "Hy4", 960_000u32, true, true),
            ("hy4flash-free", "Hy4 flash", 960_000, true, true),
            ("hy4flash", "Hy4 flash", 960_000, true, true),
            ("default", "Default", 200_000, false, false),
            (
                "deepseek-v4.1-flash",
                "DeepSeek-V4.1-Flash",
                1_000_000,
                true,
                true,
            ),
            ("glm-5.3", "GLM-5.3", 1_000_000, true, true),
            ("glm-5.3-flash", "GLM-5.3-Flash", 1_000_000, true, true),
            ("glm-5.2", "GLM-5.2", 1_000_000, true, true),
            ("space-bunny", "Space-Bunny", 1_000_000, true, true),
            (
                "minimax-m3.1-flash",
                "MiniMax-M3.1-Flash",
                1_000_000,
                true,
                true,
            ),
            ("minimax-m2.7", "MiniMax-M2.7", 200_000, true, true),
            ("kimi-k3.1-pro", "Kimi-K3.1-Pro", 1_000_000, true, true),
            ("kimi-k3-1", "Kimi-K3", 1_000_000, true, true),
            (
                "kimi-k2.8-preview",
                "Kimi-K2.8-Preview",
                1_000_000,
                true,
                true,
            ),
            ("deepseek-v4-pro", "DeepSeek-V4-Pro", 1_000_000, true, true),
            ("step-5-preview", "Step-5-Preview", 1_000_000, true, true),
            (
                "mimo-v2.6-pro",
                "Xiaomi MiMo-V2.6-Pro",
                1_000_000,
                true,
                true,
            ),
        ]
        .into_iter()
        .map(|(id, name, context, vision, reasoning)| RemoteModel {
            id: id.to_string(),
            upstream_id: id.to_string(),
            name: name.to_string(),
            context_length: Some(context),
            reasoning,
            vision,
        })
        .collect()
    }

    async fn models(
        &self,
        client: &reqwest::Client,
        account: &AccountView<'_>,
    ) -> Result<Vec<RemoteModel>, ProviderError> {
        let base = Self::base(account);
        let mut errors: Vec<String> = Vec::new();
        for path in [MODELS_PATH, CONFIG_PATH] {
            let attempts = if path == CONFIG_PATH { 2 } else { 1 };
            for attempt in 0..attempts {
                let req = Self::apply_auth(
                    client.get(format!("{base}{path}")),
                    account.credential,
                    account,
                    &base,
                )
                .timeout(std::time::Duration::from_secs(20))
                // /v3/config requires the key header for OAuth JWTs too.
                .header("X-Api-Key", account.credential)
                .header("Accept", "application/json");
                let resp = match req.send().await {
                    Ok(resp) => resp,
                    Err(e) => {
                        // A transport failure on /v2/models must not prevent
                        // trying /v3/config; otherwise a transient outage skips
                        // the only endpoint that currently serves the catalog.
                        errors.push(format!("{path} request failed: {e}"));
                        break;
                    }
                };
                let status = resp.status().as_u16();
                let text = resp.text().await.unwrap_or_default();
                if status >= 400 {
                    errors.push(format!("{path} HTTP {status}"));
                    break;
                }
                let value: Value = match serde_json::from_str(&text) {
                    Ok(v) => v,
                    Err(e) => {
                        errors.push(format!("{path} JSON: {e}"));
                        break;
                    }
                };
                let models = if path == CONFIG_PATH {
                    parse_config_models(&value)
                } else {
                    parse_models(&value)
                };
                if !models.is_empty() {
                    tracing::info!(
                        provider = "workbuddy",
                        path,
                        count = models.len(),
                        "workbuddy models loaded"
                    );
                    return Ok(models);
                }
                let code = value.get("code").and_then(|c| c.as_i64());
                errors.push(format!(
                    "{path} returned no models (code={})",
                    code.map(|c| c.to_string()).unwrap_or_else(|| "?".into())
                ));
                if attempt + 1 < attempts {
                    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
                }
            }
        }
        Err(ProviderError::Unavailable(errors.join("; ")))
    }

    async fn chat(
        &self,
        client: &reqwest::Client,
        account: &AccountView<'_>,
        request: &Value,
        upstream_model: &str,
    ) -> Result<ChatStream, ProviderError> {
        let base = Self::base(account);
        let intl = Self::uses_intl(account, &base);
        if !intl && account.base_url.is_none() && cn_device_token().is_none() {
            return Err(ProviderError::Unavailable(
                "WorkBuddy CN 5.13.x 需要设备令牌 X-Device-Token，请配置 WORKBUDDY_DEVICE_TOKEN_FILE 或数据目录 workbuddy-device-token，避免会话被吊销".into(),
            ));
        }
        let payload = build_payload_for(request, upstream_model, intl);
        let body = gzip_json(&payload)?;
        let mut channel_retries = 0usize;
        let resp = loop {
            let req = Self::apply_chat_auth(
                client.post(format!("{base}{CHAT_PATH}")),
                account.credential,
                account,
                &base,
                request,
            )
            // The official CLI/desktop sends `Accept: application/json` even
            // for stream=true; SSE is selected by the body, not this header.
            // It also gzips the chat body (since 5.9.3); a plain JSON body is
            // another client-fingerprint mismatch checked by CN risk control.
            .header("Accept", "application/json")
            .header("Content-Type", "application/json")
            .header("Content-Encoding", "gzip")
            .body(body.clone());
            let resp = req
                .send()
                .await
                .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
            let status = resp.status().as_u16();
            if status < 400 {
                break resp;
            }
            let retry_after_ms = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<i64>().ok())
                .map(|s| s * 1000)
                .unwrap_or(0);
            let text = resp.text().await.unwrap_or_default();
            if is_channel_block(status, &text) {
                if channel_retries < CHANNEL_BLOCK_RETRIES {
                    channel_retries += 1;
                    let jitter = {
                        use rand::Rng;
                        rand::thread_rng().gen_range(250u64..=550u64)
                    };
                    tracing::warn!(
                        attempt = channel_retries,
                        "workbuddy 渠道校验拦截，换新请求 ID 重试"
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(jitter)).await;
                    continue;
                }
                return Err(ProviderError::ChannelBlocked(
                    text.chars().take(300).collect(),
                ));
            }
            let mut err = classify(status, &text);
            if let ProviderError::RateLimited {
                retry_after_ms: retry,
                ..
            } = &mut err
            {
                if retry_after_ms > 0 {
                    *retry = retry_after_ms;
                }
            }
            return Err(err);
        };
        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|v| v.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false);
        if !is_sse {
            let text = resp.text().await.unwrap_or_default();
            return Err(ProviderError::Unavailable(format!(
                "上游未返回 SSE: {}",
                text.chars().take(300).collect::<String>()
            )));
        }

        let state = (resp.bytes_stream(), Vec::<u8>::new(), false);
        let stream = futures::stream::unfold(state, |(mut bytes, mut buf, mut done)| async move {
            loop {
                if let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line);
                    let line = line.trim();
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim();
                    if data == "[DONE]" {
                        return None;
                    }
                    if let Ok(value) = serde_json::from_str::<Value>(data) {
                        if let Some(err) = value.get("error") {
                            return Some((
                                Err(ProviderError::Unavailable(err.to_string())),
                                (bytes, buf, done),
                            ));
                        }
                        let delta = parse_chunk(&value);
                        if !delta.is_empty() {
                            return Some((Ok(delta), (bytes, buf, done)));
                        }
                    }
                    continue;
                }
                if done {
                    if buf.is_empty() {
                        return None;
                    }
                    buf.push(b'\n');
                    continue;
                }
                match bytes.next().await {
                    Some(Ok(chunk)) => buf.extend_from_slice(&chunk),
                    Some(Err(e)) => {
                        done = true;
                        return Some((
                            Err(ProviderError::Unavailable(e.to_string())),
                            (bytes, buf, done),
                        ));
                    }
                    None => done = true,
                }
            }
        });
        Ok(Box::pin(stream))
    }

    async fn checkin(
        &self,
        client: &reqwest::Client,
        account: &AccountView<'_>,
    ) -> Result<CheckinOutcome, ProviderError> {
        if account.credential.starts_with("ck_") {
            return Ok(CheckinOutcome {
                status: "skipped".into(),
                message: "ck_ 静态 Key 不支持签到".into(),
                reward: None,
            });
        }
        let global = Self::is_global(account);
        let mut first_error = None;
        for base in Self::billing_bases(account) {
            match Self::checkin_flow(client, account, &base, global).await {
                Ok(daily) => {
                    let benefits = if global {
                        BenefitClaims::default()
                    } else {
                        Self::claim_cn_periodic(client, account, &base).await
                    };
                    return Ok(combine_checkin(daily, benefits));
                }
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
            }
        }
        Err(first_error
            .unwrap_or_else(|| ProviderError::Unavailable("没有可用的签到计费域".into())))
    }

    async fn balance(
        &self,
        client: &reqwest::Client,
        account: &AccountView<'_>,
    ) -> Result<Option<Balance>, ProviderError> {
        let base = Self::base(account);
        let req = Self::apply_auth(
            client.post(format!("{base}/v2/billing/meter/get-user-resource")),
            account.credential,
            account,
            &base,
        )
        .timeout(std::time::Duration::from_secs(15))
        .header("Accept", "application/json")
        .json(&json!({}));
        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status >= 400 {
            return Err(classify(status, &text));
        }
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| ProviderError::Unavailable(format!("额度响应解析失败: {e}")))?;
        let code = value.get("code").and_then(|c| {
            c.as_i64()
                .or_else(|| c.as_str().and_then(|s| s.parse().ok()))
        });
        if code != Some(0) {
            return Err(ProviderError::BadRequest(format!(
                "额度查询失败 code={}: {}",
                code.map(|c| c.to_string()).unwrap_or_else(|| "?".into()),
                value
                    .get("msg")
                    .or_else(|| value.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
            )));
        }
        parse_resource_balance(&value).map_err(ProviderError::BadRequest)
    }

    async fn validate(
        &self,
        client: &reqwest::Client,
        account: &AccountView<'_>,
    ) -> Result<String, ProviderError> {
        let base = Self::base(account);
        let req = Self::apply_auth(
            client.get(format!("{base}/v2/accounts")),
            account.credential,
            account,
            &base,
        )
        .timeout(std::time::Duration::from_secs(20))
        .header("Accept", "application/json");
        let resp = req
            .send()
            .await
            .map_err(|e| ProviderError::Unavailable(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status >= 400 {
            return Err(classify(status, &text));
        }
        let value: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let nick = value
            .pointer("/data/accounts/0/nickname")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let models = self
            .models(client, account)
            .await
            .map(|m| m.len())
            .unwrap_or(0);
        if nick.is_empty() && models == 0 {
            return Err(ProviderError::Auth(
                "上游未返回账号信息或模型，凭证可能无效".into(),
            ));
        }
        Ok(if nick.is_empty() {
            format!("凭证有效，发现 {models} 个模型")
        } else {
            format!("凭证有效（{nick}），发现 {models} 个模型")
        })
    }
}

/// Build the upstream body from the client request. Keeps known chat fields
/// only; upstream rejects several OpenAI extras.
fn numeric(value: &Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|s| s.parse().ok()))
}

/// Treat singular/plural spellings of the same upstream unit (`credit` /
/// `credits`) as one unit. Genuinely different units still error.
fn normalize_unit(unit: &str) -> String {
    match unit.trim().to_ascii_lowercase().as_str() {
        "credit" | "credits" => "credits".into(),
        "token" | "tokens" => "tokens".into(),
        other => other.into(),
    }
}

fn parse_resource_balance(value: &Value) -> Result<Option<Balance>, String> {
    let accounts = value
        .pointer("/data/Response/Data/Accounts")
        .and_then(Value::as_array);
    if let Some(items) = accounts {
        if !items.is_empty() {
            let mut available = 0.0;
            let mut monthly = 0.0;
            let mut total = 0.0;
            let mut found = false;
            let mut units = std::collections::BTreeSet::new();
            for item in items {
                // Current usable balance is the cycle remaining. CapacityRemain
                // is the package's lifetime/trial remainder and must not be
                // presented as the current balance.
                let remain = ["CycleCapacityRemain", "CapacityRemain"]
                    .iter()
                    .find_map(|k| item.get(*k).and_then(numeric));
                if let Some(n) = remain {
                    available += n;
                    found = true;
                }
                let size = item.get("CapacitySize").and_then(numeric).unwrap_or(0.0);
                total += size;
                let status = item.get("Status").and_then(numeric).unwrap_or(0.0);
                if status == 0.0 {
                    monthly += size;
                }
                if let Some(unit) = item
                    .get("CapacityUnit")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    units.insert(normalize_unit(unit));
                }
            }
            if found {
                return finish_balance(available, monthly, total, units);
            }
        }
    }
    let direct = [
        "/data/Response/Data/CycleCapacityRemain",
        "/data/Response/Data/CapacityRemain",
    ]
    .iter()
    .find_map(|path| value.pointer(path).and_then(numeric));
    if let Some(n) = direct {
        let mut units = std::collections::BTreeSet::new();
        if let Some(unit) = value
            .pointer("/data/Response/Data/CapacityUnit")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            units.insert(normalize_unit(unit));
        }
        let size = value
            .pointer("/data/Response/Data/CapacitySize")
            .and_then(numeric);
        return finish_balance(n, size.unwrap_or(0.0), size.unwrap_or(0.0), units);
    }
    Ok(None)
}

fn finish_balance(
    amount: f64,
    monthly_quota: f64,
    total_quota: f64,
    units: std::collections::BTreeSet<String>,
) -> Result<Option<Balance>, String> {
    if units.len() > 1 {
        return Err(format!(
            "额度包含多种单位，无法相加: {}",
            units.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(Some(Balance {
        amount,
        unit: units.into_iter().next().unwrap_or_else(|| "credits".into()),
        monthly_quota: if monthly_quota > 0.0 {
            Some(monthly_quota)
        } else {
            None
        },
        total_quota: if total_quota > 0.0 {
            Some(total_quota)
        } else {
            None
        },
    }))
}

enum CheckinActivity {
    Active,
    Inactive(String),
    Already(String),
}

fn parse_checkin_activity(status: u16, text: &str) -> Result<CheckinActivity, ProviderError> {
    let value: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    let code = value.get("code").and_then(|c| {
        c.as_i64()
            .or_else(|| c.as_str().and_then(|s| s.parse().ok()))
    });
    let data = value.get("data").cloned().unwrap_or(Value::Null);
    let msg = ["message", "msg", "errorMessage"]
        .iter()
        .find_map(|k| value.get(*k).and_then(Value::as_str))
        .or_else(|| data.get("message").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let lowered = text.to_ascii_lowercase();
    let inactive_text = text.contains("未开启")
        || text.contains("未开始")
        || text.contains("已结束")
        || text.contains("已过期")
        || lowered.contains("not started")
        || lowered.contains("not active")
        || lowered.contains("inactive")
        || lowered.contains("expired");
    let inactive_code = matches!(code, Some(1002) | Some(1003));
    let enterprise = (text.contains("企业") || lowered.contains("enterprise"))
        && (text.contains("不支持")
            || lowered.contains("not support")
            || lowered.contains("only available"));
    let inactive_message = || {
        if !msg.is_empty() {
            msg.clone()
        } else if enterprise {
            "企业版账号不支持个人签到福利".to_string()
        } else {
            "签到活动未开启或已过期".to_string()
        }
    };

    if status == 401 || status == 403 {
        return Err(classify(status, text));
    }
    if status >= 400 {
        return if inactive_text || inactive_code || enterprise {
            Ok(CheckinActivity::Inactive(inactive_message()))
        } else {
            Err(classify(status, text))
        };
    }
    if code != Some(0) {
        return if inactive_text || inactive_code || enterprise {
            Ok(CheckinActivity::Inactive(inactive_message()))
        } else {
            Err(ProviderError::BadRequest(format!(
                "签到状态查询失败 code={}: {}",
                code.map(|c| c.to_string()).unwrap_or_else(|| "?".into()),
                text.chars().take(300).collect::<String>()
            )))
        };
    }
    let checked = [
        "today_checked_in",
        "todayCheckedIn",
        "checked_in",
        "checkedIn",
    ]
    .iter()
    .find_map(|k| data.get(*k).and_then(Value::as_bool))
    .unwrap_or(false);
    if checked {
        let message = if msg.is_empty() {
            "今日已签到".to_string()
        } else {
            msg.clone()
        };
        return Ok(CheckinActivity::Already(message));
    }
    let active = data.get("active").and_then(Value::as_bool).unwrap_or(false);
    if active {
        Ok(CheckinActivity::Active)
    } else {
        Ok(CheckinActivity::Inactive(inactive_message()))
    }
}

fn parse_checkin_response(status: u16, text: &str) -> Result<CheckinOutcome, ProviderError> {
    // Parse the body even on HTTP 4xx: "already checked in" often arrives as
    // 400/409 (or code 10001), and must not be reported as an error.
    let value: Value = serde_json::from_str(text).unwrap_or(Value::Null);
    let code = value.get("code").and_then(|c| {
        c.as_i64()
            .or_else(|| c.as_str().and_then(|s| s.parse().ok()))
    });
    let data = value.get("data").cloned().unwrap_or(Value::Null);
    let credit = data
        .get("credit")
        .or_else(|| data.get("credits"))
        .and_then(numeric);
    let delayed = data
        .get("credit_delayed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let streak = data.get("streak_days").and_then(Value::as_i64);
    let msg = ["message", "msg", "errorMessage"]
        .iter()
        .find_map(|k| value.get(*k).and_then(Value::as_str))
        .or_else(|| data.get("message").and_then(Value::as_str))
        .unwrap_or("")
        .to_string();
    let lowered = text.to_ascii_lowercase();
    let already_text = lowered.contains("already")
        || lowered.contains("checked in")
        || text.contains("已签到")
        || text.contains("重复签到")
        || text.contains("今日已")
        || text.contains("已完成签到")
        || (text.contains("已领取") && (text.contains("签到") || text.contains("今日")));
    let already_flag = [
        "signed",
        "checked_in",
        "checkedIn",
        "isSigned",
        "signedToday",
    ]
    .iter()
    .find_map(|k| data.get(*k).and_then(Value::as_bool))
    .unwrap_or(false);

    if status == 401 || status == 403 {
        if already_text {
            return Ok(CheckinOutcome {
                status: "already".into(),
                message: if msg.is_empty() {
                    "今日已签到".into()
                } else {
                    msg
                },
                reward: None,
            });
        }
        return Err(classify(status, text));
    }
    let enterprise = (text.contains("企业") || lowered.contains("enterprise"))
        && (text.contains("不支持")
            || lowered.contains("not support")
            || lowered.contains("only available"));
    if enterprise {
        return Ok(CheckinOutcome {
            status: "skipped".into(),
            message: if msg.is_empty() {
                "企业版账号不支持个人签到福利".into()
            } else {
                msg
            },
            reward: None,
        });
    }
    let inactive_code = matches!(code, Some(1002) | Some(1003));
    if status >= 400 && !already_text && !already_flag && !inactive_code {
        return Err(classify(status, text));
    }
    match code {
        Some(0) => Ok(CheckinOutcome {
            status: "success".into(),
            message: if delayed {
                "签到成功，积分待入账".into()
            } else {
                match (credit, streak) {
                    (Some(c), Some(s)) => format!("签到成功 +{} 积分，连续 {s} 天", fmt_num(c)),
                    (Some(c), None) => format!("签到成功 +{} 积分", fmt_num(c)),
                    _ => "签到成功".into(),
                }
            },
            reward: credit,
        }),
        // 1002/1003: activity not started / ended. 10001: already claimed.
        Some(1002) | Some(1003) => Ok(CheckinOutcome {
            status: "skipped".into(),
            message: if msg.is_empty() {
                "签到活动未开启或已结束".into()
            } else {
                msg
            },
            reward: None,
        }),
        Some(10001) => Ok(CheckinOutcome {
            status: "already".into(),
            message: if msg.is_empty() {
                "今日已签到".into()
            } else {
                msg
            },
            reward: None,
        }),
        _ if already_flag || already_text => Ok(CheckinOutcome {
            status: "already".into(),
            message: if msg.is_empty() {
                "今日已签到".into()
            } else {
                msg
            },
            reward: None,
        }),
        Some(other) => Err(ProviderError::BadRequest(format!(
            "签到失败 code={other}: {}",
            text.chars().take(300).collect::<String>()
        ))),
        None => Err(ProviderError::Unavailable(format!(
            "签到响应无法识别 (HTTP {status}): {}",
            text.chars().take(300).collect::<String>()
        ))),
    }
}


fn gzip_json(value: &Value) -> Result<Vec<u8>, ProviderError> {
    let raw = serde_json::to_vec(value)
        .map_err(|e| ProviderError::BadRequest(format!("请求序列化失败: {e}")))?;
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(&raw)
        .map_err(|e| ProviderError::BadRequest(format!("请求压缩失败: {e}")))?;
    encoder
        .finish()
        .map_err(|e| ProviderError::BadRequest(format!("请求压缩失败: {e}")))
}

/// WorkBuddy CN 5.13.x verifies Turing Shield device identity. The official
/// desktop refreshes its token roughly every five minutes; load a fresh token
/// from an operator-supplied file when configured, rather than only accepting
/// a single value frozen in the process environment.
fn cn_device_token() -> Option<String> {
    if let Some(path) = [
        "WORKBUDDY_DEVICE_TOKEN_FILE",
        "APIPROXY_WORKBUDDY_DEVICE_TOKEN_FILE",
    ]
    .iter()
    .find_map(|key| std::env::var(key).ok())
    {
        match std::fs::read_to_string(path.trim()) {
            Ok(value) => {
                let token = value.trim().to_string();
                if !token.is_empty() {
                    return Some(token);
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "读取 WorkBuddy 设备令牌文件失败");
            }
        }
    }
    if let Some(token) = [
        "WORKBUDDY_DEVICE_TOKEN",
        "APIPROXY_WORKBUDDY_DEVICE_TOKEN",
    ]
    .iter()
    .find_map(|key| std::env::var(key).ok())
    .map(|value| value.trim().to_string())
    .filter(|value| !value.is_empty())
    {
        return Some(token);
    }
    // Convenient local setup: drop the current official token in this file in
    // the APIProxy data directory (or WORKBUDDY_DEVICE_TOKEN_FILE elsewhere).
    let path = gateway_core::data_dir().join("workbuddy-device-token");
    std::fs::read_to_string(path)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub fn build_payload(request: &Value, model: &str) -> Value {
    build_payload_for(request, model, true)
}

/// Build the upstream body for a specific deployment. The CN gateway rejects
/// system prompts that carry third-party agent fingerprints (Codex CLI, DSH,
/// etc.) with `11128`; for CN the original system prompt is moved into the
/// first user message as `<instructions>` and replaced with a neutral line.
pub fn build_payload_for(request: &Value, model: &str, intl: bool) -> Value {
    const ALLOWED: &[&str] = &[
        "messages",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "n",
        "response_format",
        "reasoning_effort",
        "parallel_tool_calls",
    ];
    let mut out = Map::new();
    out.insert("model".into(), Value::String(model.into()));
    out.insert("stream".into(), Value::Bool(true));
    for key in ALLOWED {
        if let Some(v) = request.get(*key) {
            out.insert((*key).into(), v.clone());
        }
    }
    if let Some(msgs) = request.get("messages").and_then(Value::as_array) {
        let mut messages: Vec<Value> = msgs.iter().map(normalize_message).collect();
        let first_is_system = messages
            .first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("system");
        if !first_is_system {
            messages.insert(
                0,
                json!({"role": "system", "content": "You are a helpful assistant."}),
            );
        }
        out.insert("messages".into(), Value::Array(messages));
    }
    if let Some(tools) = request.get("tools").and_then(Value::as_array) {
        let cleaned: Vec<Value> = tools.iter().filter_map(clean_tool).collect();
        if cleaned.is_empty() {
            out.remove("tool_choice");
        } else {
            out.insert("tools".into(), Value::Array(cleaned));
            if let Some(tc) = request.get("tool_choice") {
                out.insert("tool_choice".into(), tc.clone());
            }
        }
    }
    let mut payload = Value::Object(out);
    if !intl {
        mask_cn_system_prompt(&mut payload);
    }
    payload
}

fn normalize_message(msg: &Value) -> Value {
    let mut m = msg.clone();
    // OpenAI Responses/Codex uses `developer` for instructions; WorkBuddy
    // only accepts `system`/`user`/`assistant`/`tool`, and a `developer` role
    // is itself a 11128 fingerprint.
    if m.get("role").and_then(Value::as_str) == Some("developer") {
        m["role"] = Value::String("system".into());
    }
    if let Some(content) = m.get("content").cloned() {
        if let Some(parts) = content.as_array() {
            let has_image = parts.iter().any(|p| {
                p.get("type").and_then(Value::as_str) == Some("image_url")
                    || p.get("image_url").is_some()
                    || p.get("input_image").is_some()
            });
            if !has_image {
                let text = parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str).or_else(|| p.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                m["content"] = Value::String(text);
            }
        }
    }
    neutralize_message_content(&mut m);
    m
}

/// Known agent-identity phrases the upstream content filter matches. A zero
/// width space (U+200B) splits the substring without changing what the model
/// reads.
const BLOCKED_PROMPT_PHRASES: &[(&str, usize)] = &[
    ("deepseek harness", 8),
    ("codex cli", 5),
    ("claude code", 6),
    ("openai codex", 6),
];

fn insert_zwsp_case_insensitive(text: &str, phrase: &str, split: usize) -> String {
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len() + 8);
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(phrase) {
        let start = cursor + rel;
        let end = start + phrase.len();
        out.push_str(&text[cursor..start + split]);
        out.push('\u{200B}');
        out.push_str(&text[start + split..end]);
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

fn neutralize_blocked_phrases(text: &str) -> String {
    let mut out = text.to_string();
    for (phrase, split) in BLOCKED_PROMPT_PHRASES {
        out = insert_zwsp_case_insensitive(&out, phrase, *split);
    }
    out
}

fn neutralize_message_content(message: &mut Value) {
    let Some(content) = message.get_mut("content") else {
        return;
    };
    match content {
        Value::String(text) => *text = neutralize_blocked_phrases(text),
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(text) => *text = neutralize_blocked_phrases(text),
                    _ => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            let fixed = neutralize_blocked_phrases(text);
                            if fixed != text {
                                part["text"] = Value::String(fixed);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn message_content_text(message: &Value) -> Option<String> {
    match message.get("content")? {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => {
            let text = parts
                .iter()
                .filter_map(|p| {
                    p.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| p.as_str())
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

fn prepend_instructions(message: &mut Value, instructions: &str) {
    let block = format!(
        "<instructions>\n{instructions}\n</instructions>\n\n请遵循以上指令回答。\n\n"
    );
    match message.get_mut("content") {
        Some(Value::String(text)) => {
            *text = format!("{block}{text}");
        }
        Some(Value::Array(parts)) => {
            parts.insert(0, json!({"type": "text", "text": block}));
        }
        _ => {
            message["content"] = Value::String(block);
        }
    }
}

/// Replace the CN system prompt with a neutral line; move the original
/// instructions into the first user message so the model still receives them.
fn mask_cn_system_prompt(payload: &mut Value) {
    let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let mut system_parts: Vec<String> = Vec::new();
    for message in messages.iter() {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            if let Some(text) = message_content_text(message) {
                if !text.trim().is_empty() {
                    system_parts.push(text);
                }
            }
        }
    }
    if system_parts.is_empty() {
        return;
    }
    let Some(user_idx) = messages
        .iter()
        .position(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    else {
        return;
    };
    let instructions = neutralize_blocked_phrases(&system_parts.join("\n\n"));
    prepend_instructions(&mut messages[user_idx], &instructions);
    let mut kept: Vec<Value> = Vec::with_capacity(messages.len());
    let mut first_system_done = false;
    for message in messages.drain(..) {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            if !first_system_done {
                first_system_done = true;
                let mut neutral = message;
                neutral["role"] = Value::String("system".into());
                neutral["content"] = Value::String("You are a helpful assistant.".into());
                kept.push(neutral);
            }
            continue;
        }
        kept.push(message);
    }
    if !first_system_done {
        kept.insert(
            0,
            json!({"role": "system", "content": "You are a helpful assistant."}),
        );
    }
    *messages = kept;
}

fn clean_tool(tool: &Value) -> Option<Value> {
    if tool
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("function")
        != "function"
    {
        return None;
    }
    let mut tool = tool.clone();
    let function = tool.get_mut("function")?.as_object_mut()?;
    function.remove("strict");
    match function.get_mut("parameters") {
        Some(params @ Value::Object(_)) => {
            let valid = params
                .as_object()
                .map(|p| !p.is_empty() && p.contains_key("type"))
                .unwrap_or(false);
            if !valid {
                return None;
            }
            strip_schema(params);
        }
        Some(_) => return None,
        None => {}
    }
    Some(tool)
}

fn strip_schema(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("additionalProperties");
            map.remove("$schema");
            for v in map.values_mut() {
                strip_schema(v);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(strip_schema),
        _ => {}
    }
}

fn parse_chunk(value: &Value) -> ChatDelta {
    let mut delta = ChatDelta::default();
    if let Some(usage) = value.get("usage").filter(|u| !u.is_null()) {
        delta.usage = Some(usage.clone());
    }
    let Some(choice) = value.get("choices").and_then(|c| c.get(0)) else {
        return delta;
    };
    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
        if !reason.is_empty() {
            delta.finish_reason = Some(reason.into());
        }
    }
    if let Some(d) = choice.get("delta") {
        delta.role = d.get("role").and_then(Value::as_str).map(str::to_string);
        delta.content = d.get("content").and_then(Value::as_str).map(str::to_string);
        delta.reasoning_content = d
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(calls) = d.get("tool_calls").and_then(Value::as_array) {
            if !calls.is_empty() {
                delta.tool_calls = Some(calls.clone());
            }
        }
    }
    delta
}

/// Loose parser for `/v2/models` and `/v3/config` shapes.
/// Parse `/v3/config`: `data.agents[].models` lists the CLI-visible model ids;
/// `data.models[]` carries display names and capabilities. A throttled upstream
/// may return only `enterpriseId/productFeatures` (no models) — return empty so
/// the caller can report/fallback instead of inventing entries.
pub fn parse_config_models(value: &Value) -> Vec<RemoteModel> {
    let data = value.get("data").unwrap_or(value);
    let mut allowed: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(agents) = data.get("agents").and_then(Value::as_array) {
        for agent in agents {
            if let Some(models) = agent.get("models").and_then(Value::as_array) {
                for id in models {
                    if let Some(id) = id.as_str() {
                        if !id.is_empty() {
                            allowed.insert(id.to_string());
                        }
                    }
                }
            }
        }
    }

    // `default` is present in data.models and accepted by chat, but the CLI
    // agent list omits it. Keep it available instead of silently dropping it.
    if data
        .get("models")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .any(|m| m.get("id").and_then(Value::as_str) == Some("default"))
        })
        .unwrap_or(false)
    {
        allowed.insert("default".into());
    }

    let mut out: Vec<RemoteModel> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |id: &str, meta: Option<&Value>| {
        if id.is_empty() || !seen.insert(id.to_string()) {
            return;
        }
        if !allowed.is_empty() && !allowed.contains(id) {
            return;
        }
        let pick = |keys: &[&str]| meta.and_then(|m| keys.iter().find_map(|k| m.get(*k)));
        let name = pick(&["display_name", "displayName", "name"])
            .and_then(Value::as_str)
            .unwrap_or(id);
        let context_length = pick(&["maxInputTokens", "max_input_tokens", "context_length"])
            .and_then(Value::as_u64)
            .map(|n| n.min(u32::MAX as u64) as u32);
        let vision = pick(&["supportsImages", "supports_images", "is_vl", "vision"])
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let reasoning = pick(&["onlyReasoning", "only_reasoning", "is_reasoning"])
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || match pick(&["reasoning"]) {
                Some(Value::Bool(v)) => *v,
                Some(Value::Object(_)) => true,
                _ => false,
            };
        out.push(RemoteModel {
            id: id.to_string(),
            upstream_id: id.to_string(),
            name: name.to_string(),
            context_length,
            reasoning,
            vision,
        });
    };

    if let Some(items) = data.get("models").and_then(Value::as_array) {
        for item in items {
            let id = ["id", "model", "key"]
                .iter()
                .find_map(|k| item.get(*k).and_then(Value::as_str))
                .unwrap_or("");
            push(id, Some(item));
        }
    } else if let Some(map) = data.get("models").and_then(Value::as_object) {
        for (id, item) in map {
            push(id, Some(item));
        }
    }

    // Minimal config can contain agents[].models without data.models metadata.
    for id in &allowed {
        push(id, None);
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

fn pick_meta<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    let map = value.as_object()?;
    keys.iter().find_map(|k| map.get(*k))
}

pub fn parse_models(value: &Value) -> Vec<RemoteModel> {
    const RESERVED: &[&str] = &[
        "data",
        "models",
        "chat",
        "app",
        "id",
        "name",
        "display_name",
        "displayName",
        "owned_by",
        "object",
        "error",
        "code",
        "message",
        "msg",
        "status",
        "version",
        "enable",
        "enabled",
        "is_vl",
        "is_reasoning",
        "reasoning",
        "vision",
        "params",
        "parameters",
        "temperature",
        "top_p",
        "max_tokens",
        "context_config",
        "thinking_config",
        "created",
        "type",
        "source",
        "key",
        "metadata",
        "config",
        "settings",
        "extra",
        "billing",
        "quota",
    ];
    fn is_model_key(key: &str) -> bool {
        !key.is_empty()
            && key.len() <= 64
            && !RESERVED.contains(&key)
            && key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
    }
    fn walk(
        value: &Value,
        in_models: bool,
        out: &mut Vec<RemoteModel>,
        seen: &mut std::collections::HashSet<String>,
    ) {
        match value {
            Value::Array(items) => items.iter().for_each(|v| walk(v, in_models, out, seen)),
            Value::Object(map) => {
                if let Some(id) = map.get("id").and_then(Value::as_str) {
                    if !id.is_empty() && seen.insert(id.to_string()) {
                        let name = map
                            .get("display_name")
                            .or_else(|| map.get("displayName"))
                            .or_else(|| map.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or(id);
                        out.push(RemoteModel {
                            id: id.to_string(),
                            upstream_id: id.to_string(),
                            name: name.to_string(),
                            context_length: map
                                .get("context_length")
                                .and_then(Value::as_u64)
                                .map(|n| n as u32),
                            reasoning: map
                                .get("reasoning")
                                .and_then(Value::as_bool)
                                .unwrap_or(false),
                            vision: map.get("vision").and_then(Value::as_bool).unwrap_or(false),
                        });
                    }
                }
                for (key, child) in map {
                    let child_in_models =
                        in_models || matches!(key.as_str(), "models" | "chat" | "app" | "byok");
                    let child_has_id = child.as_object().and_then(|m| m.get("id")).is_some();
                    if in_models && is_model_key(key) && !child_has_id {
                        // map form: {"models": {"deepseek-v3": {}, "hy4-preview": {...}}}
                        if seen.insert(key.clone()) {
                            let name = pick_meta(child, &["display_name", "displayName", "name"])
                                .and_then(Value::as_str)
                                .unwrap_or(key);
                            out.push(RemoteModel {
                                id: key.to_string(),
                                upstream_id: key.to_string(),
                                name: name.to_string(),
                                context_length: pick_meta(child, &["context_length"])
                                    .and_then(Value::as_u64)
                                    .map(|n| n as u32),
                                reasoning: pick_meta(child, &["reasoning"])
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false),
                                vision: pick_meta(child, &["vision"])
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false),
                            });
                        }
                        continue;
                    }
                    if child.is_object() || child.is_array() {
                        walk(child, child_in_models, out, seen);
                    }
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    walk(value, false, &mut out, &mut seen);
    out
}

fn rand_hex(bytes: usize) -> String {
    use rand::RngCore;
    let mut buf = vec![0u8; bytes];
    rand::thread_rng().fill_bytes(&mut buf);
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

fn urlencode(value: &str) -> String {
    value
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Host from the JWT issuer, used as the CN `X-Domain`.
fn jwt_issuer_host(token: &str) -> Option<String> {
    let claims = jwt_claims(token)?;
    let issuer = claims.get("iss")?.as_str()?;
    reqwest::Url::parse(issuer)
        .ok()?
        .host_str()
        .map(str::to_string)
}

fn jwt_claims(token: &str) -> Option<Value> {
    let payload = token.split('.').nth(1)?;
    let padded = match payload.len() % 4 {
        2 => format!("{payload}=="),
        3 => format!("{payload}="),
        _ => payload.to_string(),
    };
    let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .or_else(|_| base64::engine::general_purpose::STANDARD.decode(&padded))
        .ok()?;
    serde_json::from_slice(&raw).ok()
}

fn jwt_expiry_ms(token: &str) -> Option<i64> {
    let claims = jwt_claims(token)?;
    let exp = claims.get("exp")?;
    let secs = exp
        .as_i64()
        .or_else(|| exp.as_str().and_then(|s| s.parse().ok()))?;
    (secs > 0).then_some(secs * 1000)
}

fn first_claim(claims: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| {
        claims
            .get(*k)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
    })
}

/// Extract a display name from an OAuth access token's JWT payload.
fn jwt_name(token: &str) -> Option<String> {
    let claims = jwt_claims(token)?;
    first_claim(&claims, &["email", "preferred_username", "sub"])
}

/// JWT subject, used by the CN gateway's `X-User-Id` header.
fn jwt_subject(token: &str) -> Option<String> {
    let claims = jwt_claims(token)?;
    first_claim(&claims, &["sub", "email", "preferred_username"])
}

/// Stable account identity for login dedupe. Prefer email/username so two
/// accounts never collapse onto a shared `sub`; empty claims are skipped.
fn jwt_remote_id(token: &str) -> Option<String> {
    let claims = jwt_claims(token)?;
    first_claim(&claims, &["email", "preferred_username", "sub"])
}

/// Derive deterministic conversation ids from the opening messages. Official
/// clients keep the same `X-Conversation-ID` for every turn of a session, so
/// deriving it from the opening system + first user message survives appended
/// turns (and process restarts) while still being unique per conversation.
fn conversation_context(request: &Value, salt: &str) -> ConversationContext {
    let mut data = Vec::new();
    data.extend_from_slice(b"workbuddy-conversation-v1\0");
    data.extend_from_slice(salt.as_bytes());
    data.push(0);
    if let Some(user) = request.get("user").and_then(Value::as_str) {
        data.extend_from_slice(user.as_bytes());
        data.push(0);
    }
    let mut has_system = false;
    let mut has_user = false;
    let mut first_turn = true;
    if let Some(messages) = request.get("messages").and_then(Value::as_array) {
        for message in messages {
            let role = message.get("role").and_then(Value::as_str).unwrap_or("");
            if matches!(role, "assistant" | "tool") {
                first_turn = false;
            }
            let take = match role {
                "system" | "developer" if !has_system => {
                    has_system = true;
                    true
                }
                "user" if !has_user => {
                    has_user = true;
                    true
                }
                _ => false,
            };
            if take {
                data.extend_from_slice(role.as_bytes());
                data.push(b':');
                if let Some(content) = message.get("content") {
                    data.extend_from_slice(
                        serde_json::to_string(content)
                            .unwrap_or_default()
                            .as_bytes(),
                    );
                }
                data.push(0);
            }
        }
    }
    let digest = md5::compute(data.as_slice()).0;
    let mut root_data = b"workbuddy-root-v1\0".to_vec();
    root_data.extend_from_slice(&data);
    root_data.extend_from_slice(&digest);
    let root_request_id = format!("{:x}", md5::compute(root_data.as_slice()));
    ConversationContext {
        conversation_id: uuid_v4_from_digest(digest),
        root_request_id,
        first_turn,
    }
}

fn uuid_v4_from_digest(mut bytes: [u8; 16]) -> String {
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn injects_system_and_forces_stream() {
        let req = json!({
            "model": "x",
            "stream": false,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": [{"type":"text","text":"hi"}]}],
            "unknown": 1
        });
        let payload = build_payload(&req, "hy4-preview");
        assert_eq!(payload["stream"], true);
        assert!(payload.get("stream_options").is_none());
        assert!(payload.get("unknown").is_none());
        assert_eq!(payload["messages"][0]["role"], "system");
        assert_eq!(payload["messages"][1]["content"], "hi");
    }

    #[test]
    fn parses_resource_balance_with_unit() {
        let v = json!({"code":0,"data":{"Response":{"Data":{"Accounts":[
            {"CapacityUnit":"credits","CapacitySize":1500,"CapacityRemain":0,"CycleCapacityRemain":0,"Status":3},
            {"CapacityUnit":"credits","CapacitySize":500,"CapacityRemain":500,"CycleCapacityRemain":0,"Status":0}
        ]}}}});
        let b = parse_resource_balance(&v).unwrap().unwrap();
        assert_eq!(b.amount, 0.0);
        assert_eq!(b.monthly_quota, Some(500.0));
        assert_eq!(b.total_quota, Some(2000.0));
        assert_eq!(b.unit, "credits");
        let v =
            json!({"data":{"Response":{"Data":{"CapacityUnit":"tokens","CapacityRemain":"12.5"}}}});
        assert_eq!(parse_resource_balance(&v).unwrap().unwrap().unit, "tokens");
        assert!(parse_resource_balance(&json!({"code":0}))
            .unwrap()
            .is_none());
        let mixed = json!({"data":{"Response":{"Data":{"Accounts":[
            {"CapacityUnit":"credits","CapacityRemain":1},
            {"CapacityUnit":"tokens","CapacityRemain":2}
        ]}}}});
        assert!(parse_resource_balance(&mixed).is_err());
    }

    #[test]
    fn checkin_already_is_not_an_error() {
        let out = parse_checkin_response(200, r#"{"code":10001,"msg":"今日已签到"}"#).unwrap();
        assert_eq!(out.status, "already");
        let out =
            parse_checkin_response(400, r#"{"code":11109,"msg":"already checked in"}"#).unwrap();
        assert_eq!(out.status, "already");
        let out = parse_checkin_response(409, "already signed today").unwrap();
        assert_eq!(out.status, "already");
        let out =
            parse_checkin_response(200, r#"{"code":0,"data":{"credit":100,"streak_days":7}}"#)
                .unwrap();
        assert_eq!(out.status, "success");
        assert_eq!(out.reward, Some(100.0));
        assert!(parse_checkin_response(400, r#"{"code":123,"msg":"bad request"}"#).is_err());

        let out = parse_checkin_response(400, r#"{"code":1002,"msg":"活动未开始"}"#).unwrap();
        assert_eq!(out.status, "skipped");
        let out = parse_checkin_response(400, r#"{"code":1003,"msg":"活动已结束"}"#).unwrap();
        assert_eq!(out.status, "skipped");
        let out =
            parse_checkin_response(400, r#"{"code":10001,"msg":"企业账号不支持该操作"}"#).unwrap();
        assert_eq!(out.status, "skipped");
        let out =
            parse_checkin_response(200, r#"{"code":0,"data":{"credit_delayed":true}}"#).unwrap();
        assert_eq!(out.status, "success");
        assert!(out.message.contains("待入账"));
    }

    #[test]
    fn benefit_failures_are_reported_without_failing_checkin() {
        let daily = CheckinOutcome {
            status: "success".into(),
            message: "签到成功 +100 积分".into(),
            reward: Some(100.0),
        };
        let mut benefits = BenefitClaims::default();
        benefits.warn("抽奖", "HTTP 500");
        let out = combine_checkin(daily, benefits);
        assert_eq!(out.status, "success");
        assert_eq!(out.reward, Some(100.0));
        assert!(out.message.contains("福利提示"));
        assert!(out.message.contains("抽奖未领取"));
    }

    #[test]
    fn cn_domain_follows_token_issuer() {
        use base64::Engine;
        let claims = json!({"iss": "https://www.workbuddy.cn/auth/realms/copilot"}).to_string();
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims);
        assert_eq!(
            jwt_issuer_host(&format!("h.{payload}.s")).as_deref(),
            Some("www.workbuddy.cn")
        );
    }

    #[test]
    fn official_channel_headers_are_sent() {
        let intl = WorkBuddyProvider::identity_headers(true);
        let get = |key: &str| {
            intl.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.as_str())
                .unwrap_or("")
        };
        assert_eq!(get("X-CodeBuddy-Request"), "1");
        assert_eq!(get("X-Requested-With"), "XMLHttpRequest");
        assert_eq!(get("X-IDE-Type"), "CLI");
        assert_eq!(get("X-Agent-Purpose"), "conversation");
        assert!(get("User-Agent").starts_with("CLI/"));
        assert!(!get("X-Request-ID").is_empty());
        assert!(!get("X-Conversation-ID").is_empty());
        assert_eq!(get("X-Request-ID"), get("X-Conversation-Message-ID"));
        assert_eq!(get("X-Root-Request-ID"), get("X-Conversation-Request-ID"));
        assert_ne!(get("X-Request-ID"), get("X-Conversation-Request-ID"));
        assert_ne!(get("X-Conversation-ID"), get("X-Conversation-Message-ID"));
        assert_eq!(get("X-Agent-Runtime"), "local-agent");
        assert_eq!(get("X-Private-Data"), "false");
        assert_eq!(get("X-IDE-Version"), "2.181.0");
        assert!(intl.iter().all(|(k, _)| *k != "Accept-Language"));
        assert!(intl.iter().all(|(k, _)| *k != "X-Client-Version"));

        let cn = WorkBuddyProvider::identity_headers(false);
        let cn_get = |key: &str| {
            cn.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.as_str())
                .unwrap_or("")
        };
        assert!(cn
            .iter()
            .any(|(k, v)| *k == "User-Agent" && v.starts_with("WorkBuddy/")));
        assert_eq!(cn_get("X-Client-Version"), "5.13.2");
        assert_eq!(cn_get("X-Client-Platform"), "windows");
        assert_eq!(cn_get("X-Client-Product"), "WorkBuddy");
        assert_eq!(cn_get("X-Agent-Runtime"), "local-agent");
        assert_eq!(cn_get("X-Agent-Core"), "agent-cli");
        assert_eq!(cn_get("X-Private-Data"), "false");
        assert!(!cn_get("X-B3-ParentSpanId").is_empty());
        assert!(intl.iter().all(|(k, _)| *k != "X-Agent-Core"));
    }

    #[test]
    fn conversation_ids_are_stable_across_turns() {
        let first = json!({"messages":[{"role":"user","content":"hello"}]});
        let later = json!({"messages":[
            {"role":"user","content":"hello"},
            {"role":"assistant","content":"hi"},
            {"role":"user","content":"again"}
        ]});
        let other = json!({"messages":[{"role":"user","content":"different"}]});
        let c1 = conversation_context(&first, "acct");
        let c2 = conversation_context(&later, "acct");
        let c3 = conversation_context(&other, "acct");
        assert_eq!(c1.conversation_id, c2.conversation_id);
        assert_eq!(c1.root_request_id, c2.root_request_id);
        assert_ne!(c1.conversation_id, c3.conversation_id);
        assert!(c1.first_turn);
        assert!(!c2.first_turn);
        assert_eq!(c1.conversation_id.len(), 36);
        assert_eq!(c1.conversation_id.chars().filter(|c| *c == '-').count(), 4);

        let h1 = WorkBuddyProvider::identity_headers_for(false, Some(&c1));
        let h2 = WorkBuddyProvider::identity_headers_for(false, Some(&c2));
        let val = |headers: &Vec<(&'static str, String)>, key: &str| {
            headers
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        assert_eq!(val(&h1, "X-Conversation-ID"), val(&h2, "X-Conversation-ID"));
        assert_eq!(val(&h1, "X-Root-Request-ID"), val(&h2, "X-Root-Request-ID"));
        assert_eq!(
            val(&h1, "X-Conversation-Request-ID"),
            val(&h1, "X-Root-Request-ID")
        );
        assert_ne!(
            val(&h2, "X-Conversation-Request-ID"),
            val(&h2, "X-Root-Request-ID")
        );
        assert_ne!(val(&h1, "X-Request-ID"), val(&h2, "X-Request-ID"));
        assert_eq!(val(&h1, "X-Request-ID"), val(&h1, "X-Conversation-Message-ID"));
    }

    #[test]
    fn builder_masks_cn_system_prompt_and_rewrites_fingerprints() {
        let req = json!({
            "model": "x",
            "messages": [
                {"role": "developer", "content": "You are a coding agent running in the Codex CLI. You are powered by DeepSeek Harness."},
                {"role": "user", "content": "hi"}
            ]
        });
        let cn = build_payload_for(&req, "kimi-k3.1-pro", false);
        let msgs = cn["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "You are a helpful assistant.");
        assert_eq!(msgs[1]["role"], "user");
        let user_text = msgs[1]["content"].as_str().unwrap();
        assert!(user_text.contains("<instructions>"));
        assert!(user_text.contains("DeepSeek\u{200B} Harness"));
        assert!(user_text.contains("Codex\u{200B} CLI"));
        assert!(user_text.ends_with("hi"));
        assert!(!cn.to_string().contains("DeepSeek Harness"));
        assert!(!cn.to_string().contains("Codex CLI"));
        assert!(msgs.iter().all(|m| m["role"] != "developer"));

        let intl = build_payload_for(&req, "kimi-k3.1-pro", true);
        let msgs = intl["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        let sys = msgs[0]["content"].as_str().unwrap();
        assert!(sys.contains("DeepSeek\u{200B} Harness"));
        assert!(!sys.contains("DeepSeek Harness"));
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[1]["content"], "hi");
    }

    #[test]
    fn detects_channel_block_bodies() {
        assert!(is_channel_block(
            400,
            r#"{"code":11128,"msg":"Illegal API invocation from an unapproved channel"}"#
        ));
        assert!(is_channel_block(
            400,
            r#"{"code":11128,"msg":"request illegal"}"#
        ));
        assert!(is_channel_block(400, "first message is not system prompt"));
        assert!(!is_channel_block(400, r#"{"code":11133}"#));
        assert!(!is_channel_block(429, "11128"));
    }

    #[tokio::test]
    async fn cn_checkin_claims_periodic_benefits() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::<(String, String, String)>::new()));
        let server_seen = seen.clone();
        let server = tokio::spawn(async move {
            for _ in 0..20 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let n = stream.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                let split = buf
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|i| i + 4)
                    .unwrap_or(buf.len());
                let head = String::from_utf8_lossy(&buf[..split]).to_ascii_lowercase();
                let content_length = head
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                let mut body_bytes = buf[split..].to_vec();
                while body_bytes.len() < content_length {
                    let n = stream.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    body_bytes.extend_from_slice(&chunk[..n]);
                }
                let path = head
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_string();
                let request_body = String::from_utf8_lossy(&body_bytes).to_string();
                server_seen
                    .lock()
                    .unwrap()
                    .push((path.clone(), head, request_body));
                let body = match path.as_str() {
                    p if p.ends_with("/v2/billing/meter/checkin-activity-status") => {
                        r#"{"code":0,"data":{"active":true,"today_checked_in":false}}"#
                    }
                    p if p.ends_with("/v2/billing/meter/daily-checkin") => {
                        r#"{"code":0,"data":{"credit":100,"streak_days":8}}"#
                    }
                    p if p.ends_with("/v2/activity/growth/streak") => {
                        r#"{"code":0,"data":{"streak":{"days":8},"redemption_status":{"tier_7d_status":"available","tier_14d_status":"locked","tier_28d_status":"claimed"}}}"#
                    }
                    p if p.ends_with("/v2/activity/growth/redeem") => {
                        r#"{"code":0,"data":{"credit_granted":50,"cards_granted":1}}"#
                    }
                    p if p.ends_with("/v2/activity/growth/buddy/travel/status") => {
                        r#"{"code":0,"data":{"state":"arrived","record_id":7}}"#
                    }
                    p if p.ends_with("/v2/activity/growth/buddy/travel/claim") => {
                        r#"{"code":0,"data":{"reward_credit":30}}"#
                    }
                    p if p.ends_with("/v2/activity/growth/lottery/chances") => {
                        r#"{"code":0,"data":{"balance":2}}"#
                    }
                    p if p.ends_with("/v2/activity/growth/lottery/draw") => {
                        r#"{"code":0,"data":{"prize_name":"积分"}}"#
                    }
                    _ => r#"{"code":404,"msg":"not found"}"#,
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "cn",
            credential: "eyJhbGciOiJub25lIn0.e30.",
            region: Some("cn"),
            base_url: Some(&base),
            refresh_token: None,
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let outcome = provider
            .checkin(&reqwest::Client::new(), &account)
            .await
            .unwrap();
        server.abort();

        assert_eq!(outcome.status, "success");
        assert_eq!(outcome.reward, Some(180.0));
        assert!(outcome.message.contains("连登7天兑换+50积分"));
        assert!(outcome.message.contains("旅行到达礼物+30积分"));
        assert!(outcome.message.contains("抽奖 2 次"));

        let seen = seen.lock().unwrap();
        let paths: Vec<&str> = seen.iter().map(|(path, _, _)| path.as_str()).collect();
        assert_eq!(paths[0], "/v2/billing/meter/checkin-activity-status");
        assert_eq!(paths[1], "/v2/billing/meter/daily-checkin");
        assert!(paths.contains(&"/v2/activity/growth/streak"));
        assert!(paths.contains(&"/v2/activity/growth/buddy/travel/claim"));
        assert_eq!(
            paths
                .iter()
                .filter(|p| **p == "/v2/activity/growth/lottery/draw")
                .count(),
            2
        );
        let headers = &seen[0].1;
        assert!(headers.contains("x-codebuddy-request: 1"));
        assert!(headers.contains("x-conversation-id:"));
        assert!(headers.contains("x-conversation-request-id:"));
        assert!(headers.contains("x-domain: www.codebuddy.cn"));
        assert!(headers.contains("user-agent: workbuddy/"));

        let body_for = |path: &str| {
            seen.iter()
                .find(|(p, _, _)| p == path)
                .map(|(_, _, body)| serde_json::from_str::<Value>(body).unwrap_or(Value::Null))
                .unwrap_or(Value::Null)
        };
        let redeem = body_for("/v2/activity/growth/redeem");
        assert_eq!(redeem["tier"], "7d");
        assert!(redeem["client_token"]
            .as_str()
            .unwrap_or("")
            .starts_with("redeem-7d-"));
        let travel = body_for("/v2/activity/growth/buddy/travel/claim");
        assert_eq!(travel["record_id"], 7);
        let draw_tokens: Vec<String> = seen
            .iter()
            .filter(|(p, _, _)| p == "/v2/activity/growth/lottery/draw")
            .filter_map(|(_, _, body)| {
                serde_json::from_str::<Value>(body)
                    .ok()
                    .and_then(|v| v["client_token"].as_str().map(str::to_string))
            })
            .collect();
        assert_eq!(draw_tokens.len(), 2);
        assert!(draw_tokens.iter().all(|t| t.starts_with("draw-")));
    }

    #[tokio::test]
    async fn intl_chat_sends_official_channel_headers() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(String::new()));
        let server_seen = seen.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = stream.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            *server_seen.lock().unwrap() = String::from_utf8_lossy(&buf).to_ascii_lowercase();
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "intl",
            credential: "eyJhbGciOiJub25lIn0.e30.",
            region: Some("global"),
            base_url: Some(&base),
            refresh_token: None,
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let request = json!({
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let mut stream = provider
            .chat(
                &reqwest::Client::new(),
                &account,
                &request,
                "deepseek-v4.1-flash",
            )
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.content.as_deref(), Some("ok"));
        server.await.unwrap();

        let headers = seen.lock().unwrap();
        assert!(headers.starts_with("post /v2/chat/completions"));
        let count = |name: &str| {
            headers
                .lines()
                .filter(|line| line.starts_with(&format!("{name}: ")))
                .count()
        };
        for name in [
            "x-codebuddy-request",
            "x-request-id",
            "x-conversation-id",
            "x-conversation-request-id",
            "x-conversation-message-id",
            "x-root-request-id",
            "user-agent",
            "x-agent-purpose",
            "x-ide-type",
        ] {
            assert_eq!(count(name), 1, "{name} must appear exactly once");
        }
        assert!(headers.contains("x-codebuddy-request: 1"));
        assert!(headers.contains("x-agent-purpose: conversation"));
        assert!(headers.contains("x-ide-type: cli"));
        assert!(headers.contains("user-agent: cli/2.181.0 codebuddy/2.181.0"));
        assert!(headers.contains("accept: application/json"));
        assert!(!headers.contains("accept-language:"));
        assert!(!headers.contains("cli/unknown"));
    }

    #[tokio::test]
    async fn cn_chat_sends_official_identity_and_gzip_body() {
        use base64::Engine;
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new((String::new(), Vec::<u8>::new())));
        let server_seen = seen.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let split = buf
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| i + 4)
                .unwrap_or(buf.len());
            let head = String::from_utf8_lossy(&buf[..split]).to_string();
            let head_lower = head.to_ascii_lowercase();
            let content_length = head_lower
                .lines()
                .find_map(|line| {
                    line.strip_prefix("content-length:")
                        .and_then(|v| v.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            let mut body = buf[split..].to_vec();
            while body.len() < content_length {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..n]);
            }
            // Keep the original header values (base64 is case-sensitive).
            *server_seen.lock().unwrap() = (head, body);
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        let claims = json!({"sub": "uid-123", "exp": (gateway_core::now_ms() / 1000) + 3600})
            .to_string();
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims);
        let credential = format!("h.{payload}.s");
        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "cn",
            credential: &credential,
            region: Some("cn"),
            base_url: Some(&base),
            refresh_token: None,
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let request = json!({
            "model": "kimi-k3.1-pro",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let mut stream = provider
            .chat(&reqwest::Client::new(), &account, &request, "kimi-k3.1-pro")
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.content.as_deref(), Some("ok"));
        server.await.unwrap();

        let seen = seen.lock().unwrap();
        let headers = seen.0.to_ascii_lowercase();
        assert!(headers.contains("content-encoding: gzip"));
        assert!(headers.contains("x-auth-method: bearer"));
        assert!(headers.contains("x-agent-core: agent-cli"));
        assert!(headers.contains("x-client-version: 5.13.2"));
        assert!(headers.contains(
            "user-agent: workbuddy/5.13.2 workbuddy/5.13.2 cli/2.185.0"
        ));
        let userinfo = seen
            .0
            .lines()
            .find_map(|line| {
                let (key, value) = line.split_once(':')?;
                key.trim()
                    .eq_ignore_ascii_case("x-userinfo")
                    .then(|| value.trim().to_string())
            })
            .expect("x-userinfo header");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&userinfo)
            .unwrap();
        let decoded: Value = serde_json::from_slice(&decoded).unwrap();
        assert_eq!(decoded["uin"], "uid-123");
        assert_eq!(decoded["token_source"], "bearer");

        let mut decoder = flate2::read::GzDecoder::new(seen.1.as_slice());
        let mut json_text = String::new();
        use std::io::Read;
        decoder.read_to_string(&mut json_text).unwrap();
        let body: Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(body["model"], "kimi-k3.1-pro");
        assert_eq!(body["stream"], true);
    }

    #[tokio::test]
    async fn channel_block_retries_once_with_fresh_request_ids() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let server_seen = seen.clone();
        let server = tokio::spawn(async move {
            for i in 0..2 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let n = stream.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                server_seen
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).to_ascii_lowercase());
                if i == 0 {
                    let body = r#"{"code":11128,"msg":"Illegal API invocation from an unapproved channel"}"#;
                    let response = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    stream.write_all(response.as_bytes()).await.unwrap();
                } else {
                    let body = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    stream.write_all(response.as_bytes()).await.unwrap();
                }
            }
        });

        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "intl",
            credential: "eyJhbGciOiJub25lIn0.e30.",
            region: Some("global"),
            base_url: Some(&base),
            refresh_token: None,
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let request = json!({
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let mut stream = provider
            .chat(
                &reqwest::Client::new(),
                &account,
                &request,
                "deepseek-v4.1-flash",
            )
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.content.as_deref(), Some("ok"));
        server.await.unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        let header = |raw: &str, name: &str| -> String {
            raw.lines()
                .find_map(|line| line.strip_prefix(&format!("{name}: ")))
                .unwrap_or("")
                .to_string()
        };
        assert_eq!(
            header(&seen[0], "x-conversation-id"),
            header(&seen[1], "x-conversation-id")
        );
        assert_eq!(
            header(&seen[0], "x-root-request-id"),
            header(&seen[1], "x-root-request-id")
        );
        assert_ne!(header(&seen[0], "x-request-id"), header(&seen[1], "x-request-id"));
    }

    #[tokio::test]
    async fn channel_block_returns_dedicated_error_after_retry() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_count = count.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let n = stream.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                server_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let body = r#"{"code":11128,"msg":"Illegal API invocation from an unapproved channel"}"#;
                let response = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });

        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "intl",
            credential: "eyJhbGciOiJub25lIn0.e30.",
            region: Some("global"),
            base_url: Some(&base),
            refresh_token: None,
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let request = json!({
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let err = provider
            .chat(
                &reqwest::Client::new(),
                &account,
                &request,
                "deepseek-v4.1-flash",
            )
            .await
            .err()
            .unwrap();
        server.abort();
        assert!(matches!(err, ProviderError::ChannelBlocked(_)));
        assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn normalizes_credit_and_credits_units() {
        let v = json!({"data":{"Response":{"Data":{"Accounts":[
            {"CapacityUnit":"credit","CapacitySize":100,"CycleCapacityRemain":10,"Status":0},
            {"CapacityUnit":"credits","CapacitySize":200,"CycleCapacityRemain":20,"Status":0}
        ]}}}});
        let b = parse_resource_balance(&v).unwrap().unwrap();
        assert_eq!(b.amount, 30.0);
        assert_eq!(b.monthly_quota, Some(300.0));
        assert_eq!(b.total_quota, Some(300.0));
        assert_eq!(b.unit, "credits");
    }

    #[test]
    fn global_checkin_activity_states() {
        let active = parse_checkin_activity(
            200,
            r#"{"code":0,"data":{"active":true,"today_checked_in":false}}"#,
        )
        .unwrap();
        assert!(matches!(active, CheckinActivity::Active));

        let checked = parse_checkin_activity(
            200,
            r#"{"code":0,"data":{"active":true,"today_checked_in":true}}"#,
        )
        .unwrap();
        match checked {
            CheckinActivity::Already(message) => assert_eq!(message, "今日已签到"),
            _ => panic!("checked-in activity must be already"),
        }

        let closed = parse_checkin_activity(
            200,
            r#"{"code":0,"data":{"active":false,"daily_credit":100}}"#,
        )
        .unwrap();
        match closed {
            CheckinActivity::Inactive(message) => assert!(message.contains("未开启")),
            _ => panic!("closed activity must be skipped"),
        }

        let ended = parse_checkin_activity(400, r#"{"code":1003,"msg":"活动已结束"}"#).unwrap();
        assert!(matches!(ended, CheckinActivity::Inactive(_)));
        let not_started =
            parse_checkin_activity(400, r#"{"code":1002,"msg":"活动未开始"}"#).unwrap();
        assert!(matches!(not_started, CheckinActivity::Inactive(_)));
        let enterprise =
            parse_checkin_activity(403, r#"{"code":10001,"msg":"企业账号不支持该操作"}"#);
        // 403 remains an auth-class error; enterprise phrasing on a 200 body is
        // the skip case.
        assert!(enterprise.is_err());
        let enterprise =
            parse_checkin_activity(200, r#"{"code":10001,"msg":"企业账号不支持该操作"}"#).unwrap();
        assert!(matches!(enterprise, CheckinActivity::Inactive(_)));
    }

    #[tokio::test]
    async fn global_checkin_uses_account_billing_host() {
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let server_seen = seen.clone();
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = Vec::new();
                let mut chunk = [0u8; 1024];
                loop {
                    let n = stream.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                let text = String::from_utf8_lossy(&buf);
                let path = text
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_string();
                server_seen.lock().unwrap().push(path.clone());
                let body = if path.contains("checkin-activity-status") {
                    r#"{"code":0,"data":{"active":true,"today_checked_in":false}}"#
                } else {
                    r#"{"code":0,"data":{"credit":30,"streak_days":2}}"#
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });

        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "intl",
            credential: "eyJhbGciOiJub25lIn0.e30.",
            region: Some("global"),
            base_url: Some(&base),
            refresh_token: None,
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let outcome = provider
            .checkin(&reqwest::Client::new(), &account)
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(outcome.status, "success");
        assert_eq!(outcome.reward, Some(30.0));
        let paths = seen.lock().unwrap();
        assert_eq!(paths[0], "/billing/meter/checkin-activity-status");
        assert_eq!(paths[1], "/v2/billing/meter/daily-checkin");
    }

    #[test]
    fn parses_current_config_catalog() {
        let v = json!({
            "code": 0,
            "data": {
                "agents": [{"models": ["hy4std", "deepseek-v4.1-flash"]}],
                "models": [
                    {"id": "hy4std", "name": "Hy4", "maxInputTokens": 960000, "supportsImages": true, "onlyReasoning": true},
                    {"id": "deepseek-v4.1-flash", "name": "DeepSeek-V4.1-Flash", "maxInputTokens": 1000000, "supportsImages": true, "onlyReasoning": true},
                    {"id": "default", "name": "Default", "maxInputTokens": 200000, "supportsToolCall": true},
                    {"id": "minimax-video-h3", "name": "Video", "maxInputTokens": 1000}
                ]
            }
        });
        let models = parse_config_models(&v);
        assert_eq!(models.len(), 3);
        assert!(models.iter().any(|m| m.id == "default"));
        let ds = models
            .iter()
            .find(|m| m.id == "deepseek-v4.1-flash")
            .unwrap();
        assert_eq!(ds.name, "DeepSeek-V4.1-Flash");
        assert_eq!(ds.context_length, Some(1_000_000));
        assert!(ds.reasoning && ds.vision);
        assert!(models.iter().all(|m| m.id != "minimax-video-h3"));
        assert!(parse_config_models(&json!({"data":{"enterpriseId":"x"}})).is_empty());
    }

    #[test]
    fn fallback_catalog_is_current_and_unique() {
        let models = WorkBuddyProvider::new().fallback_models();
        assert_eq!(models.len(), 17);
        let mut ids = std::collections::HashSet::new();
        for m in &models {
            assert!(ids.insert(m.id.clone()), "duplicate {}", m.id);
            if m.id != "default" {
                assert!(m.vision && m.reasoning);
            }
        }
        assert!(ids.contains("hy4std"));
        assert!(ids.contains("space-bunny"));
        assert!(ids.contains("mimo-v2.6-pro"));
        assert!(ids.contains("default"));
        assert!(!ids.contains("hy3"));
    }

    #[test]
    fn classifies_model_plan_gate_403_as_bad_request() {
        let err = classify(403, r#"{"code":"112","msg":"model not available for plan"}"#);
        assert!(matches!(err, ProviderError::BadRequest(_)));
        let auth = classify(403, r#"{"code":"401","msg":"unauthorized"}"#);
        assert!(matches!(auth, ProviderError::Auth(_)));
    }

    #[test]
    fn parses_map_form_models() {
        let v = json!({
            "data": {"models": {
                "deepseek-v3": {},
                "auto": {},
                "hy4-preview": {"display_name": "Hy4", "reasoning": true},
                "metadata": {"version": 3}
            }}
        });
        let models = parse_models(&v);
        let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
        assert!(ids.contains(&"deepseek-v3"));
        assert!(ids.contains(&"auto"));
        assert!(ids.contains(&"hy4-preview"));
        assert!(!ids.contains(&"metadata"));
        let hy4 = models.iter().find(|m| m.id == "hy4-preview").unwrap();
        assert!(hy4.reasoning);
    }

    #[test]
    fn decodes_jwt_display_name() {
        use base64::Engine;
        let claims = json!({"email": "me@example.com"}).to_string();
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims);
        assert_eq!(
            jwt_name(&format!("h.{payload}.s")).as_deref(),
            Some("me@example.com")
        );
    }

    #[test]
    fn parses_openai_model_list() {
        let v = json!({"data": {"models": [{"id": "hy4", "display_name": "Hy4"}]}});
        let models = parse_models(&v);
        assert!(models.iter().any(|m| m.id == "hy4" && m.name == "Hy4"));
    }

    #[test]
    fn jwt_expiry_and_refresh_due_detection() {
        use base64::Engine;
        let now = gateway_core::now_ms();
        let claims = json!({"exp": (now + 24 * 3600 * 1000) / 1000}).to_string();
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims);
        let token = format!("h.{payload}.s");
        assert!(jwt_expiry_ms(&token)
            .map(|exp| exp <= now + 2 * 24 * 3600 * 1000)
            .unwrap_or(false));

        let provider = WorkBuddyProvider::new();
        let account = AccountView {
            id: "a",
            name: "cn",
            credential: &token,
            region: Some("cn"),
            base_url: None,
            refresh_token: Some("rt"),
            expires_at: Some(now + 24 * 3600 * 1000),
        };
        assert!(provider.credential_needs_refresh(&account));

        let far = AccountView {
            expires_at: Some(now + 20 * 24 * 3600 * 1000),
            ..account.clone()
        };
        assert!(!provider.credential_needs_refresh(&far));

        // Static ck_ keys and accounts without a refresh token never auto-refresh.
        let key = AccountView {
            credential: "ck_static",
            expires_at: Some(now - 1),
            ..account.clone()
        };
        assert!(!provider.credential_needs_refresh(&key));
        let no_rt = AccountView {
            refresh_token: None,
            ..account.clone()
        };
        assert!(!provider.credential_needs_refresh(&no_rt));
    }

    #[test]
    fn parses_refresh_response_variants() {
        let now = 1_700_000_000_000i64;
        let ok = json!({
            "code": 0,
            "data": {
                "accessToken": "new-access",
                "refreshToken": "new-refresh",
                "expiresIn": 3600
            }
        });
        let creds = parse_refresh_response(&ok, "old-refresh", now).unwrap();
        assert_eq!(creds.credential, "new-access");
        assert_eq!(creds.refresh_token.as_deref(), Some("new-refresh"));
        assert_eq!(creds.expires_at, Some(now + 3600 * 1000));

        // A response that does not rotate the refresh token keeps the old one.
        let no_rotate = json!({"code": 0, "data": {"accessToken": "x", "expiresAt": 1700000000}});
        let creds = parse_refresh_response(&no_rotate, "old-refresh", now).unwrap();
        assert_eq!(creds.refresh_token.as_deref(), Some("old-refresh"));
        assert_eq!(creds.expires_at, Some(1_700_000_000_000));

        let rejected = json!({"code": 12153, "msg": "refresh token failed: token format error"});
        let err = parse_refresh_response(&rejected, "old", now).unwrap_err();
        assert!(err.contains("12153"));
        let body = rejected.to_string();
        assert!(matches!(
            refresh_body_failure(&body, &err),
            ProviderError::Auth(_)
        ));

        // Nested `data.data` payload shape.
        let nested = json!({
            "code": 0,
            "data": { "data": { "accessToken": "nested-token", "refreshToken": "nested-rt", "expiresIn": 3600 } }
        });
        let creds = parse_refresh_response(&nested, "old", now).unwrap();
        assert_eq!(creds.credential, "nested-token");
        assert_eq!(creds.refresh_token.as_deref(), Some("nested-rt"));

        // Revoked refresh token is a definitive auth failure; 5xx/408 leave
        // the one-shot outcome unknown so callers must not replay the token.
        let revoked = r#"{"code":12153,"msg":"12153:refresh token failed:idsvc token: invalid_grant: refresh token revoked (http 401)"}"#;
        assert!(matches!(
            refresh_failure(401, revoked),
            ProviderError::Auth(_)
        ));
        assert!(matches!(
            refresh_body_failure(revoked, "code=12153"),
            ProviderError::Auth(_)
        ));
        assert!(matches!(
            refresh_failure(502, "bad gateway"),
            ProviderError::RefreshUncertain(_)
        ));
        assert!(matches!(
            refresh_failure(408, "timeout"),
            ProviderError::RefreshUncertain(_)
        ));
        assert!(matches!(
            refresh_failure(429, "slow down"),
            ProviderError::RateLimited { .. }
        ));
    }

    #[test]
    fn refresh_bases_follow_token_issuer() {
        use base64::Engine;
        let make = |iss: &str| {
            let claims = json!({"iss": iss}).to_string();
            let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims);
            format!("h.{payload}.s")
        };
        let cn_token = make("https://www.workbuddy.cn/auth/realms/copilot");
        let account = AccountView {
            id: "a",
            name: "cn",
            credential: &cn_token,
            region: Some("cn"),
            base_url: None,
            refresh_token: Some("rt"),
            expires_at: None,
        };
        let bases = refresh_bases(&account);
        assert_eq!(bases[0], "https://www.workbuddy.cn");

        // Legacy www.codebuddy.cn / copilot.tencent.com tokens still refresh
        // on the current CN product host first (idsvc revokes them with 12153
        // when sent to the legacy hosts).
        let codebuddy_token = make("https://www.codebuddy.cn/auth/realms/copilot");
        let codebuddy_account = AccountView {
            credential: &codebuddy_token,
            region: Some("cn"),
            ..account.clone()
        };
        let bases = refresh_bases(&codebuddy_account);
        assert_eq!(bases[0], "https://www.workbuddy.cn");
        assert!(bases.contains(&"https://www.codebuddy.cn".to_string()));
        assert_eq!(
            WorkBuddyProvider::refresh_domain(
                &codebuddy_account,
                "https://www.workbuddy.cn",
                false
            ),
            "workbuddy.cn"
        );
        let copilot_token = make("https://copilot.tencent.com/auth/realms/copilot");
        let copilot_account = AccountView {
            credential: &copilot_token,
            region: Some("cn"),
            ..account.clone()
        };
        assert_eq!(refresh_bases(&copilot_account)[0], "https://www.workbuddy.cn");

        let intl_token = make("https://www.workbuddy.ai/auth/realms/copilot");
        let account = AccountView {
            credential: &intl_token,
            region: Some("global"),
            ..account.clone()
        };
        let bases = refresh_bases(&account);
        assert_eq!(bases[0], "https://www.workbuddy.ai");

        // Explicit base override (used by tests/self-hosted mirrors) is exclusive.
        let account = AccountView {
            base_url: Some("http://127.0.0.1:9999"),
            ..account.clone()
        };
        assert_eq!(refresh_bases(&account), vec!["http://127.0.0.1:9999"]);

        // CN refresh targets the host it is sent to; WorkBuddy uses
        // www.workbuddy.cn while the CodeBuddy CLI uses copilot.tencent.com.
        let cn_token = make("https://www.workbuddy.cn/auth/realms/copilot");
        let account = AccountView {
            credential: &cn_token,
            region: Some("cn"),
            base_url: None,
            refresh_token: Some("rt"),
            ..account.clone()
        };
        assert_eq!(refresh_bases(&account)[0], "https://www.workbuddy.cn");
        assert_eq!(
            WorkBuddyProvider::refresh_domain(&account, "https://www.workbuddy.cn", false),
            "workbuddy.cn"
        );
        assert_eq!(
            WorkBuddyProvider::refresh_domain(&account, "https://copilot.tencent.com", false),
            "copilot.tencent.com"
        );
        let intl_token = make("https://www.workbuddy.ai/auth/realms/copilot");
        let account = AccountView {
            credential: &intl_token,
            region: Some("global"),
            ..account.clone()
        };
        assert_eq!(
            WorkBuddyProvider::refresh_domain(&account, "https://www.workbuddy.ai", true),
            "www.workbuddy.ai"
        );
    }

    #[tokio::test]
    async fn refresh_credential_posts_plugin_refresh_request() {
        use base64::Engine;
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new((String::new(), String::new())));
        let server_seen = seen.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let split = buf
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|i| i + 4)
                .unwrap_or(buf.len());
            let head = String::from_utf8_lossy(&buf[..split]).to_ascii_lowercase();
            let content_length = head
                .lines()
                .find_map(|line| {
                    line.strip_prefix("content-length:")
                        .and_then(|v| v.trim().parse::<usize>().ok())
                })
                .unwrap_or(0);
            let mut body_bytes = buf[split..].to_vec();
            while body_bytes.len() < content_length {
                let n = stream.read(&mut chunk).await.unwrap_or(0);
                if n == 0 {
                    break;
                }
                body_bytes.extend_from_slice(&chunk[..n]);
            }
            *server_seen.lock().unwrap() =
                (head, String::from_utf8_lossy(&body_bytes).to_string());
            let body = r#"{"code":0,"data":{"accessToken":"new-token","refreshToken":"new-refresh","expiresIn":3600}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        let claims = json!({
            "iss": "https://www.codebuddy.cn/auth/realms/copilot",
            "sub": "user-123",
            "exp": (gateway_core::now_ms() / 1000) + 3600
        })
        .to_string();
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(claims);
        let credential = format!("h.{payload}.s");
        let base = format!("http://{addr}");
        let account = AccountView {
            id: "a",
            name: "cn",
            credential: &credential,
            region: Some("cn"),
            base_url: Some(&base),
            refresh_token: Some("old-refresh"),
            expires_at: None,
        };
        let provider = WorkBuddyProvider::new();
        let creds = provider
            .refresh_credential(&reqwest::Client::new(), &account)
            .await
            .unwrap()
            .unwrap();
        server.await.unwrap();

        assert_eq!(creds.credential, "new-token");
        assert_eq!(creds.refresh_token.as_deref(), Some("new-refresh"));
        assert!(creds.expires_at.unwrap() > gateway_core::now_ms());
        let seen = seen.lock().unwrap();
        assert!(seen.0.starts_with("post /v2/plugin/auth/token/refresh"));
        assert!(seen.0.contains("x-refresh-token: old-refresh"));
        assert!(seen.0.contains("authorization: bearer h."));
        assert!(seen.0.contains("x-auth-refresh-source: plugin"));
        assert!(seen.0.contains("x-domain: www.codebuddy.cn"));
        assert!(seen
            .0
            .contains("accept: application/json, text/plain, */*"));
        assert!(seen.0.contains("x-request-id:"));
        assert!(seen.0.contains("x-user-id: user-123"));
        assert_eq!(seen.1.trim(), "{}");
    }
}
