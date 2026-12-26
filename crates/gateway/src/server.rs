//! Gateway HTTP server: OpenAI API, admin API and the embedded console.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use futures::future::join_all;
use futures::StreamExt;
use gateway_core::openai;
use gateway_core::provider::{account_view, AccountView};
use gateway_core::registry::{AccountCatalog, ProviderContribution};
use gateway_core::responses as responses_api;
use gateway_core::{
    Account, ChatDelta, CheckinRecord, LoginPoll, ModelRegistry, Provider, ProviderError,
    RemoteModel, Store,
};

use crate::stats::{usage_cached_tokens, usage_credits, usage_tokens, RequestLog, StatsStore};
use serde_json::{json, Value};

#[derive(Clone)]
pub struct ModelLimit {
    pub until_ms: i64,
    pub reason: String,
}

#[derive(Clone)]
pub struct SessionPin {
    pub provider: String,
    pub upstream_model: String,
    /// Last account that successfully served this session's provider/model.
    /// Keeping it pinned across turns avoids alternating accounts (and regions)
    /// inside one conversation.
    pub account_id: Option<String>,
    pub at: i64,
}

pub type ModelLimits = Arc<tokio::sync::Mutex<HashMap<String, ModelLimit>>>;
pub type SessionPins = Arc<tokio::sync::Mutex<HashMap<String, SessionPin>>>;

#[derive(Clone)]
pub struct CreditSnapshot {
    pub at: i64,
    pub total: Option<f64>,
    pub monthly_quota: Option<f64>,
    pub total_quota: Option<f64>,
    pub unit: Option<String>,
    pub units: Vec<String>,
    pub accounts: Vec<Value>,
}

#[derive(Clone)]
pub(crate) struct PendingLogin {
    pub(crate) name: Option<String>,
    /// When set, a successful login updates this exact account in place so
    /// settings such as `reserve_credits` are preserved during re-login.
    pub(crate) relogin_account_id: Option<String>,
    pub(crate) started_at: i64,
}

pub struct AppState {
    pub store: Arc<RwLock<Store>>,
    pub providers: Vec<Arc<dyn Provider>>,
    pub registry: Arc<RwLock<ModelRegistry>>,
    pub client: reqwest::Client,
    pub started_at: i64,
    /// Per-provider round-robin cursor.
    pub cursors: tokio::sync::Mutex<HashMap<String, usize>>,
    /// Interactive login flows keyed by `provider:flow_id`.
    pub logins: tokio::sync::Mutex<HashMap<String, PendingLogin>>,
    pub stats: Arc<StatsStore>,
    pub credits: tokio::sync::Mutex<Option<CreditSnapshot>>,
    pub model_limits: ModelLimits,
    /// Per-account model denials (e.g. a free global account cannot call a
    /// model its CN sibling can), keyed by provider + account + model.
    pub account_model_limits: ModelLimits,
    pub session_pins: SessionPins,
    /// Per-account async locks so concurrent requests never rotate the same
    /// OAuth refresh token twice.
    pub refresh_locks: tokio::sync::Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl AppState {
    pub fn provider(&self, id: &str) -> Option<Arc<dyn Provider>> {
        self.providers.iter().find(|p| p.id() == id).cloned()
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(console))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses_handler))
        .route("/api/admin/overview", get(admin_overview))
        .route("/api/admin/stats", get(admin_stats))
        .route("/api/admin/logs", get(admin_logs))
        .route("/api/admin/accounts", get(admin_accounts))
        .route(
            "/api/admin/accounts/{id}",
            patch(admin_patch_account).delete(admin_delete_account),
        )
        .route("/api/admin/accounts/{id}/test", post(admin_test_account))
        .route(
            "/api/admin/accounts/{id}/checkin",
            post(admin_checkin_account),
        )
        .route("/api/admin/providers", get(admin_providers))
        .route("/api/admin/providers/{id}", patch(admin_patch_provider))
        .route("/api/admin/models", get(admin_models))
        .route("/api/admin/models/refresh", post(admin_refresh_models))
        .route(
            "/api/admin/settings",
            get(admin_settings).patch(admin_patch_settings),
        )
        .route("/api/admin/login/start", post(admin_login_start))
        .route("/api/admin/login/{flow_id}", get(admin_login_poll))
        .route(
            "/api/admin/login/{flow_id}/cancel",
            post(admin_login_cancel),
        )
        .route("/api/admin/checkin", post(admin_checkin_all))
        .layer(axum::middleware::from_fn(no_store_headers))
        .with_state(state)
}

async fn no_store_headers(
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let mut response = next.run(request).await;
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    response
}

async fn console() -> Response {
    // The console is embedded in the binary. Never let a browser keep an old
    // HTML/JS version after the service is rebuilt and restarted.
    Response::builder()
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-store, max-age=0")
        .header(header::PRAGMA, "no-cache")
        .header(header::EXPIRES, "0")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(axum::body::Body::from(include_str!("console.html")))
        .unwrap()
}

fn authorized(headers: &HeaderMap, state: &AppState) -> bool {
    let expected = state.store.read().unwrap().data.settings.api_key.clone();
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .unwrap_or("");
    !expected.is_empty() && token == expected
}

fn json_error(status: StatusCode, message: impl Into<String>, kind: &str) -> Response {
    (status, Json(openai::error_body(message, kind, None))).into_response()
}

fn provider_error_response(err: &ProviderError) -> Response {
    let status = StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::BAD_GATEWAY);
    let kind = match err {
        ProviderError::Auth(_) => "authentication_error",
        ProviderError::BadRequest(_) => "invalid_request_error",
        ProviderError::Quota(_) | ProviderError::RateLimited { .. } => "rate_limit_error",
        ProviderError::Unavailable(_) | ProviderError::RefreshUncertain(_) => "upstream_error",
        ProviderError::ChannelBlocked(_) => "invalid_request_error",
    };
    json_error(status, err.to_string(), kind)
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

// ---------------------------------------------------------------------------
// Model registry
// ---------------------------------------------------------------------------

fn merge_model_lists(catalogs: &[AccountCatalog]) -> Vec<RemoteModel> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for catalog in catalogs {
        for model in &catalog.models {
            let key = gateway_core::registry::normalize_model_id(&model.id);
            if key.is_empty() || !seen.insert(key) {
                continue;
            }
            out.push(model.clone());
        }
    }
    out
}

/// Fetch models for every enabled provider. Each enabled account is queried
/// separately because CN/global and free/paid accounts can expose different
/// catalogs under the same provider; routing and the Console use those
/// per-account scopes. Falls back to per-account cache, then provider cache /
/// static fallback when a live call fails.
pub async fn refresh_registry(state: &AppState) -> ModelRegistry {
    let mut contributions = Vec::new();
    let mut statuses: Vec<(String, String, Option<String>)> = Vec::new();
    for provider in &state.providers {
        // Snapshot settings and owned account views, then release the store
        // lock before any network call.
        let (enabled, accounts): (bool, Vec<OwnedView>) = {
            let store = state.store.read().unwrap();
            let enabled = store.provider_settings(provider.id()).enabled;
            let accounts = if enabled {
                store
                    .data
                    .accounts
                    .iter()
                    .filter(|a| a.provider == provider.id() && a.enabled)
                    .map(|a| view_owned(account_view(&store, a)))
                    .collect()
            } else {
                Vec::new()
            };
            (enabled, accounts)
        };
        if !enabled {
            statuses.push((provider.id().to_string(), "disabled".to_string(), None));
            continue;
        }

        let (provider_cache, cached_by_account): (Option<Vec<RemoteModel>>, HashMap<String, Vec<RemoteModel>>) = {
            let store = state.store.read().unwrap();
            let provider_cache = store
                .cached_models(provider.id())
                .map(|entry| entry.models)
                .filter(|models| !models.is_empty());
            let cached_by_account = accounts
                .iter()
                .filter_map(|account| {
                    store
                        .cached_account_models(&account.id)
                        .map(|entry| entry.models)
                        .filter(|models| !models.is_empty())
                        .map(|models| (account.id.clone(), models))
                })
                .collect();
            (provider_cache, cached_by_account)
        };

        let fetched = join_all(accounts.iter().map(|account| {
            let mut view = account.clone();
            let client = &state.client;
            let id = account.id.clone();
            let name = account.name.clone();
            let provider = provider.clone();
            let state_ref = state;
            async move {
                if let Some(current) = prepare_account(state_ref, &provider, &id).await {
                    view = owned_view_for(state_ref, &current);
                }
                let failed_credential = view.credential.clone();
                let mut result = provider.models(client, &view.as_view()).await;
                if let Err(original) = result {
                    if matches!(&original, ProviderError::Auth(_)) {
                        result = match refresh_after_auth(
                            state_ref,
                            &provider,
                            &id,
                            &failed_credential,
                        )
                        .await
                        {
                            Ok(Some(updated)) => {
                                view = owned_view_for(state_ref, &updated);
                                provider.models(client, &view.as_view()).await
                            }
                            Ok(None) => Err(original),
                            Err(err) => Err(merge_refresh_error(original, err)),
                        };
                    } else {
                        result = Err(original);
                    }
                }
                (id, name, result)
            }
        }))
        .await;

        let mut catalogs: Vec<AccountCatalog> = Vec::new();
        let mut persist_catalogs: Vec<AccountCatalog> = Vec::new();
        let mut live_caches: Vec<(String, Vec<RemoteModel>)> = Vec::new();
        let mut errors: Vec<String> = Vec::new();
        let mut live_accounts = 0usize;
        let mut cached_accounts = 0usize;
        let mut fallback_accounts = 0usize;

        for (account_id, account_name, result) in fetched {
            match result {
                Ok(models) if !models.is_empty() => {
                    live_accounts += 1;
                    live_caches.push((account_id.clone(), models.clone()));
                    persist_catalogs.push(AccountCatalog {
                        account_id: account_id.clone(),
                        models: models.clone(),
                    });
                    catalogs.push(AccountCatalog { account_id, models });
                }
                Ok(_) => {
                    errors.push(format!("{account_name}: 上游返回空模型列表"));
                    if let Some(models) = cached_by_account.get(&account_id).cloned() {
                        cached_accounts += 1;
                        persist_catalogs.push(AccountCatalog {
                            account_id: account_id.clone(),
                            models: models.clone(),
                        });
                        catalogs.push(AccountCatalog { account_id, models });
                    } else {
                        fallback_accounts += 1;
                        catalogs.push(AccountCatalog {
                            account_id,
                            models: provider.fallback_models(),
                        });
                    }
                }
                Err(err) => {
                    errors.push(format!("{account_name}: {err}"));
                    if let Some(models) = cached_by_account.get(&account_id).cloned() {
                        cached_accounts += 1;
                        persist_catalogs.push(AccountCatalog {
                            account_id: account_id.clone(),
                            models: models.clone(),
                        });
                        catalogs.push(AccountCatalog { account_id, models });
                    } else {
                        fallback_accounts += 1;
                        catalogs.push(AccountCatalog {
                            account_id,
                            models: provider.fallback_models(),
                        });
                    }
                }
            }
        }

        let mut provider_models = merge_model_lists(&catalogs);
        let mut fallback_used = fallback_accounts > 0;
        let mut source = if live_accounts > 0 {
            "dynamic"
        } else if cached_accounts > 0 {
            "cache"
        } else {
            "fallback"
        };
        if accounts.is_empty() || provider_models.is_empty() {
            if let Some(models) = provider_cache {
                provider_models = models;
                source = "cache";
                fallback_used = false;
            } else {
                provider_models = provider.fallback_models();
                source = "fallback";
                fallback_used = true;
            }
        }
        let persist_models = merge_model_lists(&persist_catalogs);
        if !live_caches.is_empty() || !persist_models.is_empty() {
            let mut store = state.store.write().unwrap();
            for (account_id, models) in &live_caches {
                store.cache_account_models(account_id, models.clone());
            }
            if !persist_models.is_empty() {
                // Keep the provider-level cache as the union of account
                // catalogs for when all accounts are removed/disabled.
                store.cache_models(provider.id(), persist_models);
            }
            if let Err(err) = store.save() {
                tracing::warn!(provider = provider.id(), error = %err, "failed to save model cache");
            }
        }

        let error = if errors.is_empty() {
            if accounts.is_empty() {
                Some("没有可用账号".into())
            } else {
                None
            }
        } else {
            Some(errors.join("；"))
        };
        tracing::info!(
            provider = provider.id(),
            count = provider_models.len(),
            source,
            live_accounts,
            cached_accounts,
            fallback_accounts,
            "models refreshed"
        );
        contributions.push(ProviderContribution {
            provider: provider.id().to_string(),
            models: provider_models,
            accounts: catalogs,
            fallback: fallback_used,
        });
        statuses.push((provider.id().to_string(), source.to_string(), error));
    }
    let mut registry = ModelRegistry::build_scoped(contributions);
    let counts: Vec<usize> = statuses
        .iter()
        .map(|(provider_id, _, _)| {
            registry
                .entries()
                .iter()
                .filter(|entry| entry.variants.iter().any(|v| v.provider == *provider_id))
                .count()
        })
        .collect();
    for ((provider, source, error), count) in statuses.into_iter().zip(counts) {
        registry.set_source(provider, source, count, error);
    }
    registry
}

async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let registry = state.registry.read().unwrap();
    let data: Vec<Value> = registry
        .entries()
        .iter()
        .map(|e| {
            json!({
                "id": e.exposed_id,
                "object": "model",
                "created": registry.refreshed_at() / 1000,
                "owned_by": if e.variants.len() == 1 { e.variants[0].provider.clone() } else { "merged".to_string() },
                "display_name": e.name,
                "context_length": e.context_length,
                "providers": e.providers(),
                "aliases": e.aliases(),
                "merged": e.variants.len() > 1,
                "capabilities": {
                    "reasoning": e.reasoning,
                    "vision": e.vision,
                }
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

async fn get_model(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let registry = state.registry.read().unwrap();
    match registry.resolve(&id) {
        Some((e, _)) => Json(json!({
            "id": e.exposed_id,
            "object": "model",
            "created": registry.refreshed_at() / 1000,
            "owned_by": if e.variants.len() == 1 { e.variants[0].provider.clone() } else { "merged".to_string() },
            "display_name": e.name,
            "providers": e.providers(),
            "aliases": e.aliases(),
        }))
        .into_response(),
        None => json_error(
            StatusCode::NOT_FOUND,
            format!("未知模型: {id}"),
            "not_found",
        ),
    }
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

fn candidate_accounts(state: &AppState, provider: &str) -> Vec<Account> {
    let store = state.store.read().unwrap();
    let now = gateway_core::now_ms();
    store
        .data
        .accounts
        .iter()
        .filter(|a| a.provider == provider && a.available(now))
        .cloned()
        .collect()
}

impl CreditSnapshot {
    /// Last refreshed balance for one account, or `None` when the snapshot is
    /// stale or the balance could not be fetched.
    fn balance_for(&self, account_id: &str) -> Option<f64> {
        if gateway_core::now_ms() - self.at > CREDIT_FRESH_MS {
            return None;
        }
        self.accounts
            .iter()
            .find(|row| row.get("account_id").and_then(Value::as_str) == Some(account_id))
            .and_then(|row| row.get("credits").and_then(Value::as_f64))
    }
}

/// An account with a positive reserve stops serving once its last known
/// balance is at or below it. Unknown or stale balances never block.
fn below_reserve(account: &Account, snapshot: Option<&CreditSnapshot>) -> bool {
    let Some(reserve) = account.reserve_credits.filter(|r| *r > 0.0) else {
        return false;
    };
    snapshot
        .and_then(|snapshot| snapshot.balance_for(&account.id))
        .map(|balance| balance <= reserve)
        .unwrap_or(false)
}

#[cfg(test)]
async fn ordered_candidates_for(
    state: &AppState,
    provider: &str,
    upstream_model: &str,
    scope: &[String],
) -> Vec<Account> {
    ordered_candidates_for_session(state, provider, upstream_model, scope, None).await
}

/// Order eligible accounts for a provider/model. When `preferred_account`
/// (the session-pinned account) is still eligible, it is placed first so a
/// conversation keeps the same account across turns instead of round-robin
/// alternating. If it is unavailable or fails, the normal round-robin order
/// provides failover.
async fn ordered_candidates_for_session(
    state: &AppState,
    provider: &str,
    upstream_model: &str,
    scope: &[String],
    preferred_account: Option<&str>,
) -> Vec<Account> {
    let snapshot = state.credits.lock().await.clone();
    let mut accounts = candidate_accounts(state, provider);
    if !scope.is_empty() {
        accounts.retain(|account| scope.iter().any(|id| id == &account.id));
    }
    accounts.retain(|account| !below_reserve(account, snapshot.as_ref()));
    if !upstream_model.is_empty() {
        let now = gateway_core::now_ms();
        let mut limits = state.account_model_limits.lock().await;
        limits.retain(|_, limit| limit.until_ms > now);
        accounts.retain(|account| {
            !limits.contains_key(&account_limit_key(provider, &account.id, upstream_model))
        });
    }
    if let Some(preferred) = preferred_account {
        if let Some(index) = accounts.iter().position(|account| account.id == preferred) {
            let mut ordered = Vec::with_capacity(accounts.len());
            ordered.push(accounts[index].clone());
            ordered.extend(accounts[..index].iter().cloned());
            ordered.extend(accounts[index + 1..].iter().cloned());
            return ordered;
        }
    }
    if accounts.len() <= 1 {
        return accounts;
    }
    let mut cursors = state.cursors.lock().await;
    let cursor = cursors.entry(provider.to_string()).or_insert(0);
    let start = *cursor % accounts.len();
    *cursor = cursor.wrapping_add(1);
    let mut ordered = accounts[start..].to_vec();
    ordered.extend_from_slice(&accounts[..start]);
    ordered
}

#[cfg(test)]
async fn ordered_candidates(state: &AppState, provider: &str) -> Vec<Account> {
    ordered_candidates_for(state, provider, "", &[]).await
}

fn owned_view_for(state: &AppState, account: &Account) -> OwnedView {
    let store = state.store.read().unwrap();
    view_owned(account_view(&store, account))
}

/// If another process (or a manual edit) rotated this account's credentials
/// in `data.json`, adopt them instead of replaying our older one-shot refresh
/// token (which upstream would reject as a replay and revoke).
fn reconcile_account_from_disk(
    state: &AppState,
    account_id: &str,
    current: &Account,
) -> Option<Account> {
    let path = state.store.read().unwrap().path.clone();
    let raw = std::fs::read(&path).ok()?;
    let disk: gateway_core::StoreFile = serde_json::from_slice(&raw).ok()?;
    let disk_account = disk.accounts.into_iter().find(|a| a.id == account_id)?;
    let changed = disk_account.credential != current.credential
        || disk_account.refresh_token != current.refresh_token;
    if !changed {
        return None;
    }
    let mut store = state.store.write().unwrap();
    let updated = {
        let mem = store
            .data
            .accounts
            .iter_mut()
            .find(|a| a.id == account_id)?;
        if mem.credential == disk_account.credential
            && mem.refresh_token == disk_account.refresh_token
        {
            return None;
        }
        mem.credential = disk_account.credential.clone();
        mem.refresh_token = disk_account.refresh_token.clone();
        mem.refresh_rejected_at = disk_account.refresh_rejected_at;
        mem.expires_at = disk_account.expires_at;
        mem.clone()
    };
    drop(store);
    tracing::info!(
        account = %updated.name,
        account_id,
        "adopted rotated OAuth credentials from data.json"
    );
    Some(updated)
}

fn mark_refresh_blocked(state: &AppState, account_id: &str, reason: &str) {
    let mut store = state.store.write().unwrap();
    if let Some(account) = store
        .data
        .accounts
        .iter_mut()
        .find(|a| a.id == account_id)
    {
        account.refresh_rejected_at = Some(gateway_core::now_ms());
        account.last_error = Some(format!(
            "凭证自动续期失败，请重新授权: {}",
            reason.chars().take(240).collect::<String>()
        ));
        if let Err(err) = store.save() {
            tracing::warn!(account_id, error = %err, "failed to persist refresh failure state");
        }
    }
}

/// Refresh one account's credential when due (or after an auth failure).
///
/// `stale_credential` is `None` for proactive renewal and `Some(credential)`
/// for reactive renewal after an upstream 401/403. Returns `Ok(Some(account))`
/// when a new credential was saved (or another task/login already replaced the
/// stale one), and `Ok(None)` when renewal is unsupported or unnecessary.
async fn refresh_account(
    state: &AppState,
    provider: &Arc<dyn Provider>,
    account_id: &str,
    stale_credential: Option<&str>,
) -> Result<Option<Account>, ProviderError> {
    let lock = {
        let mut locks = state.refresh_locks.lock().await;
        locks
            .entry(account_id.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    };
    let _guard = lock.lock().await;

    let account = {
        let store = state.store.read().unwrap();
        let Some(account) = store.account(account_id).cloned() else {
            return Ok(None);
        };
        account
    };
    let account = reconcile_account_from_disk(state, account_id, &account).unwrap_or(account);
    let view = owned_view_for(state, &account);
    let should_refresh = match stale_credential {
        Some(stale) => {
            if account.credential != stale {
                // A concurrent request or re-login already replaced it.
                return Ok(Some(account));
            }
            true
        }
        None => provider.credential_needs_refresh(&view.as_view()),
    };
    if !should_refresh {
        return Ok(None);
    }
    // Upstream executes a one-shot refresh-token rotation: replaying a token
    // already rejected (revoked/expired) or one whose exchange outcome is
    // unknown would revoke the whole session family. Wait for re-login.
    if account.refresh_rejected_at.is_some() {
        return Ok(None);
    }
    if account
        .refresh_token
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .is_empty()
    {
        return Ok(None);
    }
    let refreshed = match provider
        .refresh_credential(&state.client, &view.as_view())
        .await
    {
        Ok(Some(refreshed)) => refreshed,
        Ok(None) => return Ok(None),
        Err(err) => {
            let block = matches!(
                err,
                ProviderError::Auth(_) | ProviderError::RefreshUncertain(_)
            );
            if block {
                mark_refresh_blocked(state, account_id, &err.to_string());
                tracing::warn!(
                    provider = provider.id(),
                    account = %account.name,
                    error = %err,
                    "OAuth 凭证续期被拒绝或结果未知，已停止自动续期，请重新授权"
                );
            }
            return Err(err);
        }
    };
    if refreshed.credential.trim().is_empty() {
        return Ok(None);
    }

    let mut store = state.store.write().unwrap();
    let current_snapshot = store.account(account_id).cloned();
    let Some(current_snapshot) = current_snapshot else {
        return Ok(None);
    };
    if current_snapshot.credential != account.credential {
        return Ok(Some(current_snapshot));
    }
    let updated = {
        let Some(current) = store
            .data
            .accounts
            .iter_mut()
            .find(|a| a.id == account_id)
        else {
            return Ok(None);
        };
        current.credential = refreshed.credential.trim().to_string();
        if let Some(refresh_token) = refreshed
            .refresh_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            current.refresh_token = Some(refresh_token.to_string());
        }
        current.expires_at = refreshed.expires_at;
        current.refresh_rejected_at = None;
        current.clone()
    };
    if let Err(err) = store.save() {
        tracing::warn!(provider = provider.id(), account_id, error = %err, "failed to save refreshed credential");
    }
    drop(store);
    tracing::info!(
        provider = provider.id(),
        account = %updated.name,
        expires_at = ?updated.expires_at,
        "OAuth 凭证已自动续期"
    );
    Ok(Some(updated))
}

async fn prepare_account(
    state: &AppState,
    provider: &Arc<dyn Provider>,
    account_id: &str,
) -> Option<Account> {
    match refresh_account(state, provider, account_id, None).await {
        Ok(_) => state
            .store
            .read()
            .unwrap()
            .account(account_id)
            .cloned(),
        Err(err) => {
            // Early renewal failure must not break a still-valid access token;
            // the real request (or the next scheduler pass) will retry.
            tracing::warn!(
                provider = provider.id(),
                account_id,
                error = %err,
                "OAuth 凭证预续期失败，继续使用当前凭证"
            );
            state
                .store
                .read()
                .unwrap()
                .account(account_id)
                .cloned()
        }
    }
}

async fn refresh_after_auth(
    state: &AppState,
    provider: &Arc<dyn Provider>,
    account_id: &str,
    failed_credential: &str,
) -> Result<Option<Account>, ProviderError> {
    match refresh_account(state, provider, account_id, Some(failed_credential)).await {
        Ok(account) => Ok(account),
        Err(err) => {
            tracing::warn!(
                provider = provider.id(),
                account_id,
                error = %err,
                "OAuth 凭证鉴权失败后续期失败"
            );
            Err(err)
        }
    }
}

fn merge_refresh_error(original: ProviderError, refresh: ProviderError) -> ProviderError {
    if matches!(refresh, ProviderError::Auth(_)) {
        refresh
    } else {
        original
    }
}

fn mark_failure(state: &AppState, account_id: &str, err: &ProviderError) {
    let mut store = state.store.write().unwrap();
    store.record_failure(account_id, &err.to_string(), err.cooldown_ms());
}

fn mark_success(state: &AppState, account_id: &str) {
    if let Ok(mut store) = state.store.write() {
        let was_auto_disabled = store
            .account(account_id)
            .map(|a| !a.enabled && a.disabled_reason.is_some())
            .unwrap_or(false);
        store.record_success(account_id);
        if was_auto_disabled {
            let _ = store.save();
        }
    }
}

enum ChatOpen {
    First(gateway_core::ChatStream),
    Empty(gateway_core::ChatStream),
}

/// Open a provider stream and read its first event before committing it.
/// Qoder and WorkBuddy can accept the HTTP request and then report
/// quota/auth failures in the first SSE envelope; without this the gateway
/// would emit a 200 stream instead of failing over (or refreshing).
async fn open_chat_once(
    provider: &Arc<dyn Provider>,
    client: &reqwest::Client,
    view: &AccountView<'_>,
    request: &Value,
    upstream_model: &str,
) -> Result<ChatOpen, ProviderError> {
    let mut stream = provider
        .chat(client, view, request, upstream_model)
        .await?;
    match stream.next().await {
        Some(Err(err)) => Err(err),
        Some(Ok(first)) => {
            let stream = Box::pin(futures::stream::iter([Ok(first)]).chain(stream));
            Ok(ChatOpen::First(stream))
        }
        None => Ok(ChatOpen::Empty(stream)),
    }
}

async fn open_stream(
    state: &Arc<AppState>,
    provider: Arc<dyn Provider>,
    accounts: Vec<Account>,
    request: &Value,
    upstream_model: &str,
) -> Result<ChatStreamResult, ProviderError> {
    let mut last_err = ProviderError::Unavailable("没有可用账号".into());
    let mut limit_hint: Option<(i64, String)> = None;
    // A provider-wide model limit is only justified when every account for the
    // provider hit a rate/quota limit. If any account was rejected for another
    // reason (plan gate, bad request), another account may still serve it.
    let mut all_limited = true;
    // `accounts` may be a subset: `candidate_accounts` removes accounts that
    // are cooling down. Those accounts never reported a model limit, so they
    // must not be covered by a provider-wide ban either.
    let covered_all = {
        let enabled = state
            .store
            .read()
            .unwrap()
            .data
            .accounts
            .iter()
            .filter(|a| a.provider == provider.id() && a.enabled)
            .count();
        accounts.len() >= enabled
    };
    for account in accounts {
        let mut view = {
            let store = state.store.read().unwrap();
            view_owned(account_view(&store, &account))
        };
        if let Some(current) = prepare_account(state, &provider, &account.id).await {
            view = owned_view_for(state, &current);
        }
        let failed_credential = view.credential.clone();
        let mut opened =
            open_chat_once(&provider, &state.client, &view.as_view(), request, upstream_model)
                .await;
        if let Err(original) = opened {
            if matches!(&original, ProviderError::Auth(_)) {
                opened = match refresh_after_auth(
                    state,
                    &provider,
                    &account.id,
                    &failed_credential,
                )
                .await
                {
                    Ok(Some(updated)) => {
                        view = owned_view_for(state, &updated);
                        open_chat_once(
                            &provider,
                            &state.client,
                            &view.as_view(),
                            request,
                            upstream_model,
                        )
                        .await
                    }
                    Ok(None) => Err(original),
                    Err(err) => Err(merge_refresh_error(original, err)),
                };
            } else {
                opened = Err(original);
            }
        }
        match opened {
            Ok(ChatOpen::First(stream)) | Ok(ChatOpen::Empty(stream)) => {
                mark_success(state, &account.id);
                return Ok(ChatStreamResult {
                    stream,
                    account_id: account.id.clone(),
                    account_name: account.name.clone(),
                    provider_id: provider.id().to_string(),
                    upstream_model: upstream_model.to_string(),
                });
            }
            Err(err) => {
                tracing::warn!(provider = provider.id(), account = %account.name, error = %err, "chat open failed");
                if matches!(err, ProviderError::ChannelBlocked(_)) {
                    // The request itself was rejected before reaching a model.
                    // Retrying the identical payload on other accounts only
                    // multiplies risk-control hits, so stop here.
                    return Err(err);
                }
                match limit_from_error(&err) {
                    Some((duration, reason)) => limit_hint = Some((duration, reason)),
                    None => all_limited = false,
                }
                if is_account_model_denial(&err) {
                    record_account_model_denial(
                        &state.account_model_limits,
                        provider.id(),
                        &account.id,
                        upstream_model,
                        &err,
                    )
                    .await;
                }
                mark_failure(state, &account.id, &err);
                last_err = err;
            }
        }
    }
    if all_limited && covered_all {
        if let Some((duration, reason)) = limit_hint {
            record_limit_hint(
                &state.model_limits,
                provider.id(),
                upstream_model,
                duration,
                &reason,
            )
            .await;
        }
    }
    Err(last_err)
}

struct ChatStreamResult {
    stream: gateway_core::ChatStream,
    account_id: String,
    account_name: String,
    provider_id: String,
    upstream_model: String,
}

const SESSION_TTL_MS: i64 = 30 * 60 * 1000;
const CREDIT_FRESH_MS: i64 = 10 * 60 * 1000;

fn limit_key(provider: &str, upstream_model: &str) -> String {
    format!("{provider}\u{0}{upstream_model}")
}

fn limit_from_error(err: &ProviderError) -> Option<(i64, String)> {
    let reason = err.to_string();
    match err {
        // Only signals that apply to the upstream as a whole may become a
        // provider-wide model limit. `BadRequest` is account-specific (plan
        // gate / model permission): promoting it to a one-hour ban would stop
        // routing to every other account that can still serve the model.
        ProviderError::RateLimited { retry_after_ms, .. } => {
            Some(((*retry_after_ms).max(30_000), reason))
        }
        _ => None,
    }
}

async fn record_limit_hint(
    limits: &ModelLimits,
    provider: &str,
    upstream_model: &str,
    duration_ms: i64,
    reason: &str,
) {
    let key = limit_key(provider, upstream_model);
    let until = gateway_core::now_ms() + duration_ms;
    tracing::warn!(
        provider,
        upstream_model,
        until_ms = until,
        reason,
        "model time-window limit recorded"
    );
    limits.lock().await.insert(
        key,
        ModelLimit {
            until_ms: until,
            reason: reason.chars().take(300).collect(),
        },
    );
}

async fn note_model_limit(
    limits: &ModelLimits,
    provider: &str,
    upstream_model: &str,
    err: &ProviderError,
) {
    if let Some((duration_ms, reason)) = limit_from_error(err) {
        record_limit_hint(limits, provider, upstream_model, duration_ms, &reason).await;
    }
}

const ACCOUNT_MODEL_DENIAL_MS: i64 = 30 * 60 * 1000;

fn account_limit_key(provider: &str, account_id: &str, upstream_model: &str) -> String {
    format!("{provider}\u{0}{account_id}\u{0}{upstream_model}")
}

/// Whether an error means this particular account is not entitled to the
/// model (free plan / region restriction), as opposed to a bad client request
/// or a provider-wide rate limit. Such errors must stay account-scoped.
fn is_account_model_denial(err: &ProviderError) -> bool {
    let ProviderError::BadRequest(message) = err else {
        return false;
    };
    let lower = message.to_ascii_lowercase();
    let mentions_model = message.contains("模型") || lower.contains("model");
    let mentions_denial = message.contains("不可用")
        || message.contains("不支持")
        || message.contains("无权限")
        || message.contains("订阅")
        || message.contains("套餐")
        || lower.contains("pricingurl")
        || lower.contains("subscription")
        || lower.contains("not available")
        || lower.contains("not supported")
        || lower.contains("permission")
        || lower.contains("plan")
        || lower.contains("upgrade");
    (mentions_model && mentions_denial)
        || message.contains("订阅")
        || lower.contains("pricingurl")
        || lower.contains("upgrade your plan")
}

async fn record_account_model_denial(
    limits: &ModelLimits,
    provider: &str,
    account_id: &str,
    upstream_model: &str,
    err: &ProviderError,
) {
    let reason = err.to_string();
    tracing::warn!(
        provider,
        account_id,
        upstream_model,
        reason = %reason.chars().take(200).collect::<String>(),
        "account lacks access to model; skipping it for this model"
    );
    limits.lock().await.insert(
        account_limit_key(provider, account_id, upstream_model),
        ModelLimit {
            until_ms: gateway_core::now_ms() + ACCOUNT_MODEL_DENIAL_MS,
            reason: reason.chars().take(300).collect(),
        },
    );
}

fn session_key(headers: &HeaderMap, request: &Value, model: &str) -> String {
    let explicit = headers
        .get("x-session-id")
        .or_else(|| headers.get("x-conversation-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| {
            ["session_id", "conversation_id", "prompt_cache_key"]
                .iter()
                .find_map(|key| request.get(*key).and_then(Value::as_str))
                .map(str::to_string)
        });
    if let Some(id) = explicit.filter(|id| !id.trim().is_empty()) {
        return format!("{model}:explicit:{id}");
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    model.hash(&mut hasher);
    if let Some(user) = request.get("user").and_then(Value::as_str) {
        user.hash(&mut hasher);
    }
    if let Some(messages) = request.get("messages").and_then(Value::as_array) {
        // Hash only the opening system message and the first user message.
        // Later turns append messages, so hashing a fixed prefix keeps the
        // same conversation on the same model variant across requests.
        let mut has_system = false;
        let mut has_user = false;
        for message in messages {
            let role = message.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "system" && !has_system {
                has_system = true;
            } else if role == "user" && !has_user {
                has_user = true;
            } else {
                continue;
            }
            serde_json::to_string(message)
                .unwrap_or_default()
                .hash(&mut hasher);
            if has_user {
                break;
            }
        }
    }
    format!("{model}:h:{:x}", hasher.finish())
}

#[cfg(test)]
fn provider_credit_score(snapshot: &Option<CreditSnapshot>, provider: &str) -> f64 {
    provider_credit_score_for(snapshot, provider, &[])
}

fn provider_credit_score_for(
    snapshot: &Option<CreditSnapshot>,
    provider: &str,
    scope: &[String],
) -> f64 {
    let Some(snapshot) = snapshot else {
        return 0.0;
    };
    if gateway_core::now_ms() - snapshot.at > CREDIT_FRESH_MS {
        return 0.0;
    }
    snapshot
        .accounts
        .iter()
        .filter(|row| row.get("provider").and_then(Value::as_str) == Some(provider))
        .filter(|row| row.get("unit").and_then(Value::as_str) == Some("credits"))
        .filter(|row| {
            scope.is_empty()
                || row
                    .get("account_id")
                    .and_then(Value::as_str)
                    .map(|id| scope.iter().any(|scope_id| scope_id == id))
                    .unwrap_or(false)
        })
        .filter_map(|row| row.get("credits").and_then(Value::as_f64))
        .sum()
}

#[derive(Clone)]
struct RouteVariant {
    provider: String,
    upstream_model: String,
    /// Accounts whose discovered catalog includes this model. Empty = any
    /// account of the provider (provider-wide fallback/cache catalog).
    accounts: Vec<String>,
}

async fn order_route_variants(
    state: &AppState,
    variants: &[RouteVariant],
    session: &str,
) -> Result<Vec<RouteVariant>, (i64, String)> {
    let now = gateway_core::now_ms();
    let pin = {
        let mut pins = state.session_pins.lock().await;
        pins.retain(|_, pin| now - pin.at <= SESSION_TTL_MS);
        pins.get(session).cloned()
    };
    let credits = state.credits.lock().await.clone();
    let limits = {
        let mut limits = state.model_limits.lock().await;
        limits.retain(|_, limit| limit.until_ms > now);
        limits.clone()
    };

    let mut available: Vec<(usize, RouteVariant, f64, bool)> = Vec::new();
    let mut earliest: Option<(i64, String)> = None;
    for (index, variant) in variants.iter().enumerate() {
        let provider = &variant.provider;
        let upstream = &variant.upstream_model;
        if let Some(limit) = limits.get(&limit_key(provider, upstream)) {
            let entry = (limit.until_ms, limit.reason.clone());
            if earliest
                .as_ref()
                .map(|(t, _)| limit.until_ms < *t)
                .unwrap_or(true)
            {
                earliest = Some(entry);
            }
            continue;
        }
        let pinned = pin
            .as_ref()
            .map(|p| p.provider == *provider && p.upstream_model == *upstream)
            .unwrap_or(false);
        let score = provider_credit_score_for(&credits, provider, &variant.accounts);
        available.push((index, variant.clone(), score, pinned));
    }
    if available.is_empty() {
        return Err(earliest.unwrap_or((now + 60_000, "所有提供商当前不可用".into())));
    }
    available.sort_by(|a, b| {
        b.3.cmp(&a.3)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(available.into_iter().map(|(_, variant, _, _)| variant).collect())
}

/// Provider-level ordering kept for tests and callers that do not care about
/// per-account model scopes.
#[cfg(test)]
async fn order_variants(
    state: &AppState,
    variants: &[(String, String)],
    session: &str,
) -> Result<Vec<(String, String)>, (i64, String)> {
    let routes: Vec<RouteVariant> = variants
        .iter()
        .map(|(provider, upstream)| RouteVariant {
            provider: provider.clone(),
            upstream_model: upstream.clone(),
            accounts: Vec::new(),
        })
        .collect();
    let ordered = order_route_variants(state, &routes, session).await?;
    Ok(ordered
        .into_iter()
        .map(|variant| (variant.provider, variant.upstream_model))
        .collect())
}

/// Names of accounts currently withheld because their balance reached the
/// configured reserve, for a more useful "no account" error.
async fn reserve_blocked_names(state: &AppState, provider: &str) -> Vec<String> {
    let accounts: Vec<Account> = {
        let store = state.store.read().unwrap();
        store
            .data
            .accounts
            .iter()
            .filter(|account| account.provider == provider && account.enabled)
            .cloned()
            .collect()
    };
    let snapshot = state.credits.lock().await.clone();
    accounts
        .into_iter()
        .filter(|account| below_reserve(account, snapshot.as_ref()))
        .map(|account| account.name)
        .collect()
}

async fn pin_session(
    state: &AppState,
    session: &str,
    provider: &str,
    upstream_model: &str,
    account_id: &str,
) {
    state.session_pins.lock().await.insert(
        session.to_string(),
        SessionPin {
            provider: provider.to_string(),
            upstream_model: upstream_model.to_string(),
            account_id: Some(account_id.to_string()),
            at: gateway_core::now_ms(),
        },
    );
}

async fn pinned_account_for(
    state: &AppState,
    session: &str,
    provider: &str,
    upstream_model: &str,
) -> Option<String> {
    let now = gateway_core::now_ms();
    let mut pins = state.session_pins.lock().await;
    pins.retain(|_, pin| now - pin.at <= SESSION_TTL_MS);
    pins.get(session)
        .filter(|pin| pin.provider == provider && pin.upstream_model == upstream_model)
        .and_then(|pin| pin.account_id.clone())
}

fn base_log(model: &str, stream: bool) -> RequestLog {
    RequestLog {
        id: 0,
        at: 0,
        model: model.to_string(),
        upstream_model: None,
        provider: None,
        account: None,
        stream,
        status: "error".into(),
        http_status: 500,
        duration_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        cached_tokens: 0,
        credits: None,
        error: None,
    }
}

fn finish_chat_log(
    state: &AppState,
    mut log: RequestLog,
    started: std::time::Instant,
    status: &str,
    http_status: u16,
    usage: Option<&Value>,
    error: Option<String>,
) {
    log.status = status.into();
    log.http_status = http_status;
    log.duration_ms = started.elapsed().as_millis() as i64;
    if let Some(usage) = usage {
        let (prompt, completion, total) = usage_tokens(usage);
        log.prompt_tokens = prompt;
        log.completion_tokens = completion;
        log.total_tokens = total;
        log.cached_tokens = usage_cached_tokens(usage);
        log.credits = usage_credits(usage);
    }
    log.error = error;
    state.stats.record(log);
}

#[allow(clippy::too_many_arguments)]
async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Response {
    let started = std::time::Instant::now();
    let wants_stream = openai::wants_stream(&request);
    if !authorized(&headers, &state) {
        finish_chat_log(
            &state,
            base_log("-", wants_stream),
            started,
            "error",
            401,
            None,
            Some("无效的 API Key".into()),
        );
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    run_chat_inner(state, headers, request, None, started).await
}

#[allow(clippy::too_many_arguments)]
async fn responses_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let started = std::time::Instant::now();
    let wants_stream = openai::wants_stream(&body);
    if !authorized(&headers, &state) {
        finish_chat_log(
            &state,
            base_log("-", wants_stream),
            started,
            "error",
            401,
            None,
            Some("无效的 API Key".into()),
        );
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let chat_request = match responses_api::request_to_chat(&body) {
        Ok(request) => request,
        Err(message) => {
            let model = body.get("model").and_then(Value::as_str).unwrap_or("-");
            finish_chat_log(
                &state,
                base_log(model, wants_stream),
                started,
                "error",
                400,
                None,
                Some(message.clone()),
            );
            return json_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };
    run_chat_inner(state, headers, chat_request, Some(body), started).await
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    request: Value,
    responses_request: Option<Value>,
    started: std::time::Instant,
) -> Response {
    let wants_stream = openai::wants_stream(&request);
    let Some(model_id) = request.get("model").and_then(Value::as_str) else {
        finish_chat_log(
            &state,
            base_log("-", wants_stream),
            started,
            "error",
            400,
            None,
            Some("缺少 model 字段".into()),
        );
        return json_error(
            StatusCode::BAD_REQUEST,
            "缺少 model 字段",
            "invalid_request_error",
        );
    };
    if request
        .get("messages")
        .and_then(Value::as_array)
        .map(|m| m.is_empty())
        .unwrap_or(true)
    {
        finish_chat_log(
            &state,
            base_log(model_id, wants_stream),
            started,
            "error",
            400,
            None,
            Some("messages 不能为空".into()),
        );
        return json_error(
            StatusCode::BAD_REQUEST,
            "messages 不能为空",
            "invalid_request_error",
        );
    }
    struct RoutePlan {
        variants: Vec<RouteVariant>,
    }
    let plan = {
        let registry = state.registry.read().unwrap();
        registry
            .resolve(model_id)
            .map(|(_entry, variants)| RoutePlan {
                variants: variants
                    .into_iter()
                    .map(|v| RouteVariant {
                        provider: v.provider.clone(),
                        upstream_model: v.model.upstream_id.clone(),
                        accounts: v.accounts.clone(),
                    })
                    .collect(),
            })
    };
    let Some(plan) = plan else {
        let msg = format!("未知模型: {model_id}");
        finish_chat_log(
            &state,
            base_log(model_id, wants_stream),
            started,
            "error",
            404,
            None,
            Some(msg.clone()),
        );
        return json_error(
            StatusCode::NOT_FOUND,
            format!("{msg}。请调用 /v1/models 查看可用模型"),
            "model_not_found",
        );
    };

    let session = session_key(&headers, &request, model_id);
    let ordered = match order_route_variants(&state, &plan.variants, &session).await {
        Ok(variants) => variants,
        Err((until, reason)) => {
            let when = chrono::DateTime::from_timestamp_millis(until)
                .map(|dt| {
                    dt.with_timezone(&chrono::Local)
                        .format("%Y-%m-%d %H:%M:%S")
                        .to_string()
                })
                .unwrap_or_else(|| until.to_string());
            let msg = format!("模型 {model_id} 处于时段限额：{reason}；最早恢复 {when}");
            let mut log = base_log(model_id, wants_stream);
            log.provider = plan.variants.first().map(|v| v.provider.clone());
            finish_chat_log(&state, log, started, "error", 429, None, Some(msg.clone()));
            return json_error(StatusCode::TOO_MANY_REQUESTS, msg, "rate_limit_error");
        }
    };

    let mut stream_result: Option<ChatStreamResult> = None;
    let mut last_err: Option<ProviderError> = None;
    let mut unavailable: Vec<String> = Vec::new();
    for variant in &ordered {
        let variant_provider = &variant.provider;
        let upstream_model = &variant.upstream_model;
        let Some(provider) = state.provider(variant_provider) else {
            unavailable.push(format!("{variant_provider}: 未加载"));
            continue;
        };
        let provider_enabled = state
            .store
            .read()
            .unwrap()
            .provider_settings(variant_provider)
            .enabled;
        if !provider_enabled {
            unavailable.push(format!("{variant_provider}: 已停用"));
            continue;
        }
        let preferred_account =
            pinned_account_for(&state, &session, variant_provider, upstream_model).await;
        let accounts = ordered_candidates_for_session(
            &state,
            variant_provider,
            upstream_model,
            &variant.accounts,
            preferred_account.as_deref(),
        )
        .await;
        if accounts.is_empty() {
            let blocked = reserve_blocked_names(&state, variant_provider).await;
            if blocked.is_empty() {
                unavailable.push(format!("{variant_provider}: 无可用账号"));
            } else {
                unavailable.push(format!(
                    "{variant_provider}: 余额已达保留积分（{}）",
                    blocked.join("、")
                ));
            }
            continue;
        }
        match open_stream(&state, provider, accounts, &request, upstream_model).await {
            Ok(result) => {
                stream_result = Some(result);
                break;
            }
            Err(err) => {
                tracing::warn!(provider = %variant_provider, model = %upstream_model, error = %err, "model variant failed");
                last_err = Some(err);
            }
        }
    }
    let Some(stream_result) = stream_result else {
        if let Some(err) = last_err {
            let http = err.http_status();
            let mut log = base_log(model_id, wants_stream);
            log.provider = plan.variants.first().map(|v| v.provider.clone());
            finish_chat_log(
                &state,
                log,
                started,
                "error",
                http,
                None,
                Some(err.to_string()),
            );
            return provider_error_response(&err);
        }
        let msg = format!("模型 {model_id} 暂不可用：{}", unavailable.join("；"));
        let mut log = base_log(model_id, wants_stream);
        log.provider = plan.variants.first().map(|v| v.provider.clone());
        finish_chat_log(&state, log, started, "error", 503, None, Some(msg.clone()));
        return json_error(StatusCode::SERVICE_UNAVAILABLE, msg, "no_account");
    };

    pin_session(
        &state,
        &session,
        &stream_result.provider_id,
        &stream_result.upstream_model,
        &stream_result.account_id,
    )
    .await;

    let id = if responses_request.is_some() {
        responses_api::new_response_id()
    } else {
        openai::new_completion_id()
    };
    let created = chrono::Utc::now().timestamp();
    let model_name = model_id.to_string();
    let include_usage = openai::stream_include_usage(&request);
    let mut log = base_log(model_id, wants_stream);
    log.provider = Some(stream_result.provider_id.clone());
    log.account = Some(stream_result.account_name.clone());
    log.upstream_model = Some(stream_result.upstream_model.clone());

    if wants_stream {
        if let Some(responses_request) = responses_request {
            return responses_sse_response(
                stream_result.stream,
                id,
                created,
                responses_request,
                state.stats.clone(),
                state.model_limits.clone(),
                log,
                started,
            );
        }
        return sse_response(
            stream_result.stream,
            id,
            created,
            model_name,
            include_usage,
            state.stats.clone(),
            state.model_limits.clone(),
            log,
            started,
        );
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Value> = None;
    let mut stream = stream_result.stream;
    while let Some(item) = stream.next().await {
        match item {
            Ok(delta) => {
                if let Some(c) = delta.content {
                    content.push_str(&c);
                }
                if let Some(r) = delta.reasoning_content {
                    reasoning.push_str(&r);
                }
                if let Some(calls) = delta.tool_calls {
                    merge_tool_calls(&mut tool_calls, calls);
                }
                if delta.finish_reason.is_some() {
                    finish_reason = delta.finish_reason;
                }
                if delta.usage.is_some() {
                    usage = delta.usage;
                }
            }
            Err(err) => {
                if is_account_model_denial(&err) {
                    record_account_model_denial(
                        &state.account_model_limits,
                        &stream_result.provider_id,
                        &stream_result.account_id,
                        &stream_result.upstream_model,
                        &err,
                    )
                    .await;
                }
                mark_failure(&state, &stream_result.account_id, &err);
                note_model_limit(
                    &state.model_limits,
                    &stream_result.provider_id,
                    &stream_result.upstream_model,
                    &err,
                )
                .await;
                let http = err.http_status();
                finish_chat_log(
                    &state,
                    log,
                    started,
                    "error",
                    http,
                    None,
                    Some(err.to_string()),
                );
                return provider_error_response(&err);
            }
        }
    }
    let finish = finish_reason.unwrap_or_else(|| {
        if tool_calls.is_empty() {
            "stop".into()
        } else {
            "tool_calls".into()
        }
    });
    let calls = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls.as_slice())
    };
    if let Some(responses_request) = responses_request.as_ref() {
        let (status, incomplete) = match finish.as_str() {
            "length" => ("incomplete", Some(json!({"reason": "max_output_tokens"}))),
            "content_filter" => ("incomplete", Some(json!({"reason": "content_filter"}))),
            _ => ("completed", None),
        };
        let output =
            responses_api::output_items_from_chat(responses_request, &content, &reasoning, calls);
        let raw_usage = usage.clone().unwrap_or_else(openai::zero_usage);
        finish_chat_log(&state, log, started, "success", 200, usage.as_ref(), None);
        return Json(responses_api::response_object(
            &id,
            created,
            responses_request,
            status,
            output,
            Some(&raw_usage),
            incomplete.as_ref(),
            None,
        ))
        .into_response();
    }
    finish_chat_log(&state, log, started, "success", 200, usage.as_ref(), None);
    Json(openai::completion_response(
        &id,
        created,
        &model_name,
        &content,
        Some(&reasoning),
        calls,
        &finish,
        usage.unwrap_or_else(openai::zero_usage),
    ))
    .into_response()
}

fn merge_tool_calls(buffer: &mut Vec<Value>, incoming: Vec<Value>) {
    for call in incoming {
        let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
        while buffer.len() <= index {
            buffer.push(
                json!({"id": "", "type": "function", "function": {"name": "", "arguments": ""}}),
            );
        }
        let slot = &mut buffer[index];
        if let Some(id) = call.get("id").and_then(Value::as_str) {
            if !id.is_empty() {
                slot["id"] = Value::String(id.into());
            }
        }
        if let Some(t) = call.get("type").and_then(Value::as_str) {
            slot["type"] = Value::String(t.into());
        }
        if let Some(function) = call.get("function") {
            if let Some(name) = function.get("name").and_then(Value::as_str) {
                if !name.is_empty() {
                    slot["function"]["name"] = Value::String(name.into());
                }
            }
            if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                let current = slot["function"]["arguments"].as_str().unwrap_or("");
                slot["function"]["arguments"] = Value::String(format!("{current}{args}"));
            }
        }
    }
    for call in buffer.iter_mut() {
        call.as_object_mut().map(|o| o.remove("index"));
    }
}

#[allow(clippy::too_many_arguments)]
fn sse_response(
    stream: gateway_core::ChatStream,
    id: String,
    created: i64,
    model: String,
    include_usage: bool,
    stats: Arc<StatsStore>,
    limits: ModelLimits,
    mut log: RequestLog,
    started: std::time::Instant,
) -> Response {
    let limit_provider = log.provider.clone().unwrap_or_default();
    let limit_upstream = log.upstream_model.clone().unwrap_or_default();
    let body_stream = async_stream::stream! {
        let mut sent_role = false;
        let mut finish_sent = false;
        let mut usage: Option<Value> = None;
        let mut stream_error: Option<String> = None;

        let mut stream = stream;
        while let Some(item) = stream.next().await {
            match item {
                Ok(mut delta) => {
                    if !sent_role {
                        if delta.role.is_none() {
                            delta.role = Some("assistant".into());
                        }
                        sent_role = true;
                    }
                    if delta.usage.is_some() {
                        usage = delta.usage.take();
                    }
                    if delta.finish_reason.is_some() {
                        let reason = delta.finish_reason.clone();
                        delta.finish_reason = None;
                        if !delta.is_empty() {
                            let chunk = openai::delta_chunk(&id, created, &model, &delta, None);
                            yield Ok::<Bytes, std::convert::Infallible>(Bytes::from(format!("data: {chunk}\n\n")));
                        }
                        let empty = ChatDelta::default();
                        let chunk = openai::delta_chunk(&id, created, &model, &empty, reason.as_deref());
                        yield Ok(Bytes::from(format!("data: {chunk}\n\n")));
                        finish_sent = true;
                        continue;
                    }
                    if delta.is_empty() {
                        continue;
                    }
                    let chunk = openai::delta_chunk(&id, created, &model, &delta, None);
                    yield Ok(Bytes::from(format!("data: {chunk}\n\n")));
                }
                Err(err) => {
                    if !limit_provider.is_empty() && !limit_upstream.is_empty() {
                        note_model_limit(&limits, &limit_provider, &limit_upstream, &err).await;
                    }
                    stream_error = Some(err.to_string());
                    let payload = openai::error_body(err.to_string(), "upstream_error", None);
                    yield Ok(Bytes::from(format!("data: {payload}\n\n")));
                    break;
                }
            }
        }
        if !finish_sent {
            let chunk = openai::delta_chunk(&id, created, &model, &ChatDelta::default(), Some("stop"));
            yield Ok(Bytes::from(format!("data: {chunk}\n\n")));
        }
        if include_usage {
            if let Some(usage) = usage.as_ref() {
                let chunk = openai::usage_chunk(&id, created, &model, usage.clone());
                yield Ok(Bytes::from(format!("data: {chunk}\n\n")));
            }
        }
        log.status = if stream_error.is_some() { "error".into() } else { "success".into() };
        log.http_status = if stream_error.is_some() { 502 } else { 200 };
        log.duration_ms = started.elapsed().as_millis() as i64;
        if let Some(usage) = usage.as_ref() {
            let (prompt, completion, total) = usage_tokens(usage);
            log.prompt_tokens = prompt;
            log.completion_tokens = completion;
            log.total_tokens = total;
            log.cached_tokens = usage_cached_tokens(usage);
            log.credits = usage_credits(usage);
        }
        log.error = stream_error;
        stats.record(log);
        yield Ok(Bytes::from("data: [DONE]\n\n"));
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(axum::body::Body::from_stream(body_stream))
        .unwrap()
}

enum ResponsesStreamKind {
    Reasoning {
        text: String,
    },
    Message {
        text: String,
    },
    Function {
        call_id: String,
        name: String,
        arguments: String,
        custom: bool,
    },
}

struct ResponsesStreamItem {
    output_index: usize,
    item_id: String,
    kind: ResponsesStreamKind,
}

#[allow(clippy::too_many_arguments)]
fn responses_sse_response(
    stream: gateway_core::ChatStream,
    id: String,
    created: i64,
    request: Value,
    stats: Arc<StatsStore>,
    limits: ModelLimits,
    mut log: RequestLog,
    started: std::time::Instant,
) -> Response {
    let limit_provider = log.provider.clone().unwrap_or_default();
    let limit_upstream = log.upstream_model.clone().unwrap_or_default();
    let body_stream = async_stream::stream! {
        macro_rules! emit_event {
            ($seq:ident, $event:expr, $data:expr) => {{
                let payload = responses_api::sse_event($event, $seq, $data);
                $seq += 1;
                yield Ok::<Bytes, std::convert::Infallible>(Bytes::from(payload));
            }};
        }

        let custom_tools = responses_api::custom_tool_names(&request);
        let mut seq: u64 = 0;
        let initial = responses_api::response_object(
            &id,
            created,
            &request,
            "in_progress",
            Vec::new(),
            None,
            None,
            None,
        );
        emit_event!(seq, "response.created", json!({"response": initial.clone()}));
        emit_event!(seq, "response.in_progress", json!({"response": initial}));

        let mut items: Vec<ResponsesStreamItem> = Vec::new();
        let mut reasoning_idx: Option<usize> = None;
        let mut message_idx: Option<usize> = None;
        let mut tool_slots: Vec<Option<usize>> = Vec::new();
        let mut finish_reason: Option<String> = None;
        let mut usage: Option<Value> = None;
        let mut stream_error: Option<String> = None;
        let mut failed = false;

        let mut stream = stream;
        while let Some(item) = stream.next().await {
            match item {
                Ok(delta) => {
                    if delta.usage.is_some() {
                        usage = delta.usage;
                    }
                    if let Some(reason) = delta.finish_reason.filter(|r| !r.is_empty()) {
                        finish_reason = Some(reason);
                    }
                    if let Some(reasoning) = delta.reasoning_content.filter(|r| !r.is_empty()) {
                        let idx = match reasoning_idx {
                            Some(idx) => idx,
                            None => {
                                let output_index = items.len();
                                let item_id = responses_api::new_item_id("rs");
                                emit_event!(
                                    seq,
                                    "response.output_item.added",
                                    json!({
                                        "output_index": output_index,
                                        "item": {
                                            "id": item_id,
                                            "type": "reasoning",
                                            "summary": [],
                                        }
                                    })
                                );
                                emit_event!(
                                    seq,
                                    "response.reasoning_summary_part.added",
                                    json!({
                                        "item_id": item_id,
                                        "output_index": output_index,
                                        "summary_index": 0,
                                        "part": {"type": "summary_text", "text": ""},
                                    })
                                );
                                items.push(ResponsesStreamItem {
                                    output_index,
                                    item_id: item_id.clone(),
                                    kind: ResponsesStreamKind::Reasoning { text: String::new() },
                                });
                                let idx = items.len() - 1;
                                reasoning_idx = Some(idx);
                                idx
                            }
                        };
                        let (item_id, output_index) = {
                            let entry = &mut items[idx];
                            if let ResponsesStreamKind::Reasoning { text } = &mut entry.kind {
                                text.push_str(&reasoning);
                            }
                            (entry.item_id.clone(), entry.output_index)
                        };
                        emit_event!(
                            seq,
                            "response.reasoning_summary_text.delta",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "delta": reasoning,
                            })
                        );
                    }
                    if let Some(content) = delta.content.filter(|c| !c.is_empty()) {
                        let idx = match message_idx {
                            Some(idx) => idx,
                            None => {
                                let output_index = items.len();
                                let item_id = responses_api::new_item_id("msg");
                                emit_event!(
                                    seq,
                                    "response.output_item.added",
                                    json!({
                                        "output_index": output_index,
                                        "item": {
                                            "id": item_id,
                                            "type": "message",
                                            "status": "in_progress",
                                            "role": "assistant",
                                            "content": [],
                                        }
                                    })
                                );
                                emit_event!(
                                    seq,
                                    "response.content_part.added",
                                    json!({
                                        "item_id": item_id,
                                        "output_index": output_index,
                                        "content_index": 0,
                                        "part": {
                                            "type": "output_text",
                                            "text": "",
                                            "annotations": [],
                                        },
                                    })
                                );
                                items.push(ResponsesStreamItem {
                                    output_index,
                                    item_id: item_id.clone(),
                                    kind: ResponsesStreamKind::Message { text: String::new() },
                                });
                                let idx = items.len() - 1;
                                message_idx = Some(idx);
                                idx
                            }
                        };
                        let (item_id, output_index) = {
                            let entry = &mut items[idx];
                            if let ResponsesStreamKind::Message { text } = &mut entry.kind {
                                text.push_str(&content);
                            }
                            (entry.item_id.clone(), entry.output_index)
                        };
                        emit_event!(
                            seq,
                            "response.output_text.delta",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "delta": content,
                                "logprobs": [],
                            })
                        );
                    }
                    if let Some(calls) = delta.tool_calls {
                        for call in calls {
                            let index = call
                                .get("index")
                                .and_then(Value::as_u64)
                                .unwrap_or(0) as usize;
                            if tool_slots.len() <= index {
                                tool_slots.resize(index + 1, None);
                            }
                            let item_idx = match tool_slots[index] {
                                Some(idx) => idx,
                                None => {
                                    let call_id = call
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                        .map(str::to_string)
                                        .unwrap_or_else(responses_api::new_call_id);
                                    let name = call
                                        .pointer("/function/name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let custom = custom_tools.contains(&name);
                                    let output_index = items.len();
                                    let item_id = responses_api::new_item_id(if custom {
                                        "ctc"
                                    } else {
                                        "fc"
                                    });
                                    let added = if custom {
                                        json!({
                                            "id": item_id,
                                            "type": "custom_tool_call",
                                            "status": "in_progress",
                                            "call_id": call_id,
                                            "name": name,
                                            "input": "",
                                        })
                                    } else {
                                        json!({
                                            "id": item_id,
                                            "type": "function_call",
                                            "status": "in_progress",
                                            "call_id": call_id,
                                            "name": name,
                                            "arguments": "",
                                        })
                                    };
                                    emit_event!(
                                        seq,
                                        "response.output_item.added",
                                        json!({"output_index": output_index, "item": added})
                                    );
                                    items.push(ResponsesStreamItem {
                                        output_index,
                                        item_id: item_id.clone(),
                                        kind: ResponsesStreamKind::Function {
                                            call_id,
                                            name,
                                            arguments: String::new(),
                                            custom,
                                        },
                                    });
                                    let idx = items.len() - 1;
                                    tool_slots[index] = Some(idx);
                                    idx
                                }
                            };
                            let mut pending = None;
                            {
                                let entry = &mut items[item_idx];
                                if let ResponsesStreamKind::Function {
                                    name,
                                    arguments,
                                    custom,
                                    ..
                                } = &mut entry.kind
                                {
                                    if name.is_empty() {
                                        if let Some(incoming_name) = call
                                            .pointer("/function/name")
                                            .and_then(Value::as_str)
                                            .filter(|s| !s.is_empty())
                                        {
                                            *name = incoming_name.to_string();
                                        }
                                    }
                                    if let Some(args) = call
                                        .pointer("/function/arguments")
                                        .and_then(Value::as_str)
                                        .filter(|s| !s.is_empty())
                                    {
                                        arguments.push_str(args);
                                        if !*custom {
                                            pending = Some((
                                                entry.item_id.clone(),
                                                entry.output_index,
                                                args.to_string(),
                                            ));
                                        }
                                    }
                                }
                            }
                            if let Some((item_id, output_index, delta)) = pending {
                                emit_event!(
                                    seq,
                                    "response.function_call_arguments.delta",
                                    json!({
                                        "item_id": item_id,
                                        "output_index": output_index,
                                        "delta": delta,
                                    })
                                );
                            }
                        }
                    }
                }
                Err(err) => {
                    if !limit_provider.is_empty() && !limit_upstream.is_empty() {
                        note_model_limit(&limits, &limit_provider, &limit_upstream, &err).await;
                    }
                    let message = err.to_string();
                    let failed_response = responses_api::response_object(
                        &id,
                        created,
                        &request,
                        "failed",
                        Vec::new(),
                        None,
                        None,
                        Some(&json!({"code": "server_error", "message": message})),
                    );
                    emit_event!(
                        seq,
                        "response.failed",
                        json!({"response": failed_response})
                    );
                    stream_error = Some(message);
                    failed = true;
                    break;
                }
            }
        }

        if !failed {
            if items.is_empty() {
                let output_index = 0;
                let item_id = responses_api::new_item_id("msg");
                emit_event!(
                    seq,
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        }
                    })
                );
                emit_event!(
                    seq,
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {
                            "type": "output_text",
                            "text": "",
                            "annotations": [],
                        },
                    })
                );
                items.push(ResponsesStreamItem {
                    output_index,
                    item_id,
                    kind: ResponsesStreamKind::Message { text: String::new() },
                });
            }

            let mut output_items: Vec<Value> = Vec::new();
            for entry in items {
                let output_index = entry.output_index;
                let item_id = entry.item_id;
                match entry.kind {
                    ResponsesStreamKind::Reasoning { text } => {
                        emit_event!(
                            seq,
                            "response.reasoning_summary_text.done",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "text": text,
                            })
                        );
                        emit_event!(
                            seq,
                            "response.reasoning_summary_part.done",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "part": {"type": "summary_text", "text": text},
                            })
                        );
                        let done =
                            responses_api::reasoning_output_item(&item_id, &text, "completed");
                        emit_event!(
                            seq,
                            "response.output_item.done",
                            json!({"output_index": output_index, "item": done})
                        );
                        output_items.push(done);
                    }
                    ResponsesStreamKind::Message { text } => {
                        emit_event!(
                            seq,
                            "response.output_text.done",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "text": text,
                                "logprobs": [],
                            })
                        );
                        emit_event!(
                            seq,
                            "response.content_part.done",
                            json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": {
                                    "type": "output_text",
                                    "text": text,
                                    "annotations": [],
                                },
                            })
                        );
                        let done =
                            responses_api::message_output_item(&item_id, &text, "completed");
                        emit_event!(
                            seq,
                            "response.output_item.done",
                            json!({"output_index": output_index, "item": done})
                        );
                        output_items.push(done);
                    }
                    ResponsesStreamKind::Function {
                        call_id,
                        name,
                        arguments,
                        custom,
                    } => {
                        let done = if custom {
                            let input = responses_api::custom_tool_input(&arguments);
                            if !input.is_empty() {
                                emit_event!(
                                    seq,
                                    "response.custom_tool_call_input.delta",
                                    json!({
                                        "item_id": item_id,
                                        "output_index": output_index,
                                        "delta": input,
                                    })
                                );
                            }
                            emit_event!(
                                seq,
                                "response.custom_tool_call_input.done",
                                json!({
                                    "item_id": item_id,
                                    "output_index": output_index,
                                    "input": input,
                                })
                            );
                            responses_api::custom_tool_call_output_item(
                                &item_id,
                                &call_id,
                                &name,
                                &input,
                                "completed",
                            )
                        } else {
                            emit_event!(
                                seq,
                                "response.function_call_arguments.done",
                                json!({
                                    "item_id": item_id,
                                    "output_index": output_index,
                                    "arguments": arguments,
                                })
                            );
                            responses_api::function_call_output_item(
                                &item_id,
                                &call_id,
                                &name,
                                &arguments,
                                "completed",
                            )
                        };
                        emit_event!(
                            seq,
                            "response.output_item.done",
                            json!({"output_index": output_index, "item": done})
                        );
                        output_items.push(done);
                    }
                }
            }

            let (status, incomplete) = match finish_reason.as_deref() {
                Some("length") => ("incomplete", Some(json!({"reason": "max_output_tokens"}))),
                Some("content_filter") => ("incomplete", Some(json!({"reason": "content_filter"}))),
                _ => ("completed", None),
            };
            let raw_usage = usage.clone().unwrap_or_else(openai::zero_usage);
            let response = responses_api::response_object(
                &id,
                created,
                &request,
                status,
                output_items,
                Some(&raw_usage),
                incomplete.as_ref(),
                None,
            );
            let event = if status == "completed" {
                "response.completed"
            } else {
                "response.incomplete"
            };
            emit_event!(seq, event, json!({"response": response}));
        }
        let _ = seq;

        log.status = if stream_error.is_some() {
            "error".into()
        } else {
            "success".into()
        };
        log.http_status = if stream_error.is_some() { 502 } else { 200 };
        log.duration_ms = started.elapsed().as_millis() as i64;
        if let Some(usage) = usage.as_ref() {
            let (prompt, completion, total) = usage_tokens(usage);
            log.prompt_tokens = prompt;
            log.completion_tokens = completion;
            log.total_tokens = total;
            log.cached_tokens = usage_cached_tokens(usage);
            log.credits = usage_credits(usage);
        }
        log.error = stream_error;
        stats.record(log);
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(axum::body::Body::from_stream(body_stream))
        .unwrap()
}

// ---------------------------------------------------------------------------
// Admin API
// ---------------------------------------------------------------------------

fn account_json(state: &AppState, account: &Account) -> Value {
    let now = gateway_core::now_ms();
    let status = if !account.enabled {
        "disabled"
    } else if account.cooldown_until.map(|t| t > now).unwrap_or(false) {
        "cooldown"
    } else {
        "active"
    };
    let provider_name = state
        .provider(&account.provider)
        .map(|p| p.name().to_string())
        .unwrap_or_else(|| account.provider.clone());
    let model_count = {
        let registry = state.registry.read().unwrap();
        registry
            .entries()
            .iter()
            .filter(|entry| {
                entry.variants.iter().any(|variant| {
                    variant.provider == account.provider
                        && (variant.accounts.is_empty()
                            || variant.accounts.iter().any(|id| id == &account.id))
                })
            })
            .count()
    };
    json!({
        "id": account.id,
        "provider": account.provider,
        "provider_name": provider_name,
        "name": account.name,
        "credential_hint": account.credential_hint(),
        "region": account.region,
        "base_url": account.base_url,
        "model_count": model_count,
        "enabled": account.enabled,
        "status": status,
        "cooldown_until": account.cooldown_until,
        "disabled_reason": account.disabled_reason,
        "last_error": account.last_error,
        "last_checkin": account.last_checkin,
        "reserve_credits": account.reserve_credits,
        "created_at": account.created_at,
        "expires_at": account.expires_at,
        "remote_id": account.remote_id,
        "has_refresh_token": account.refresh_token.is_some(),
        "needs_relogin": account.refresh_rejected_at.is_some(),
    })
}

async fn admin_overview(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let registry = state.registry.read().unwrap();
    let store = state.store.read().unwrap();
    let accounts = store.data.accounts.len();
    let active = store
        .data
        .accounts
        .iter()
        .filter(|a| a.available(gateway_core::now_ms()))
        .count();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_seconds": (gateway_core::now_ms() - state.started_at) / 1000,
        "accounts": accounts,
        "active_accounts": active,
        "models": registry.entries().len(),
        "providers": state.providers.iter().map(|p| p.id()).collect::<Vec<_>>(),
        "models_used_fallback": registry.used_fallback,
        "models_refreshed_at": registry.refreshed_at(),
    }))
    .into_response()
}

async fn admin_stats(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let totals = state.stats.totals();
    let log_total = state.stats.total_logs();
    let now = gateway_core::now_ms();
    let cached = state.credits.lock().await.clone();
    let credits = match cached {
        Some(snapshot) if now - snapshot.at < 60_000 => snapshot,
        _ => {
            let snapshot = fetch_credits(&state).await;
            *state.credits.lock().await = Some(snapshot.clone());
            snapshot
        }
    };
    Json(json!({
        "totals": totals,
        "log_total": log_total,
        "credits": {
            "total": credits.total,
            "monthly_quota": credits.monthly_quota,
            "total_quota": credits.total_quota,
            "unit": credits.unit,
            "units": credits.units,
            "accounts": credits.accounts,
            "at": credits.at,
        },
    }))
    .into_response()
}

#[derive(serde::Deserialize)]
struct LogQuery {
    page: Option<usize>,
    page_size: Option<usize>,
}

async fn admin_logs(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<LogQuery>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let page = query.page.unwrap_or(1).max(1);
    let page_size = query.page_size.unwrap_or(10).clamp(1, 50);
    let (total, logs) = state.stats.page(page, page_size);
    let pages = total.div_ceil(page_size).max(1);
    Json(json!({
        "logs": logs,
        "page": page,
        "page_size": page_size,
        "total": total,
        "pages": pages,
    }))
    .into_response()
}

async fn fetch_credits(state: &Arc<AppState>) -> CreditSnapshot {
    let accounts: Vec<(Account, OwnedView, Arc<dyn Provider>)> = {
        let store = state.store.read().unwrap();
        store
            .data
            .accounts
            .iter()
            .filter_map(|account| {
                let settings = store.provider_settings(&account.provider);
                if !account.enabled || !settings.enabled {
                    return None;
                }
                let provider = state.provider(&account.provider)?;
                Some((
                    account.clone(),
                    view_owned(account_view(&store, account)),
                    provider,
                ))
            })
            .collect()
    };
    let tasks = accounts.into_iter().map(|(account, mut view, provider)| {
        let client = state.client.clone();
        let state = state.clone();
        async move {
            if let Some(current) = prepare_account(&state, &provider, &account.id).await {
                view = owned_view_for(&state, &current);
            }
            let failed_credential = view.credential.clone();
            let mut result = provider.balance(&client, &view.as_view()).await;
            if let Err(original) = result {
                if matches!(&original, ProviderError::Auth(_)) {
                    result = match refresh_after_auth(
                        &state,
                        &provider,
                        &account.id,
                        &failed_credential,
                    )
                    .await
                    {
                        Ok(Some(updated)) => {
                            view = owned_view_for(&state, &updated);
                            provider.balance(&client, &view.as_view()).await
                        }
                        Ok(None) => Err(original),
                        Err(err) => Err(merge_refresh_error(original, err)),
                    };
                } else {
                    result = Err(original);
                }
            }
            let (credits, unit, monthly, total, error) = match result {
                Ok(Some(balance)) => (
                    Some(balance.amount),
                    Some(balance.unit),
                    balance.monthly_quota,
                    balance.total_quota,
                    None,
                ),
                Ok(None) => (None, None, None, None, None),
                Err(err) => (None, None, None, None, Some(err.to_string())),
            };
            json!({
                "provider": account.provider,
                "account_id": account.id,
                "name": account.name,
                "credits": credits,
                "unit": unit,
                "monthly_quota": monthly,
                "total_quota": total,
                "error": error,
            })
        }
    });
    let rows: Vec<Value> = join_all(tasks).await;
    let mut total = 0.0;
    let mut monthly = 0.0;
    let mut quota = 0.0;
    let mut monthly_found = false;
    let mut quota_found = false;
    let mut units = std::collections::BTreeSet::new();
    for row in &rows {
        if let Some(n) = row.get("credits").and_then(Value::as_f64) {
            total += n;
            if let Some(unit) = row.get("unit").and_then(Value::as_str) {
                units.insert(unit.to_string());
            }
        }
        if let Some(n) = row.get("monthly_quota").and_then(Value::as_f64) {
            monthly += n;
            monthly_found = true;
        }
        if let Some(n) = row.get("total_quota").and_then(Value::as_f64) {
            quota += n;
            quota_found = true;
        }
    }
    let units: Vec<String> = units.into_iter().collect();
    let unit = if units.len() == 1 {
        units.first().cloned()
    } else {
        None
    };
    CreditSnapshot {
        at: gateway_core::now_ms(),
        total: if units.len() <= 1 && !units.is_empty() {
            Some(total)
        } else {
            None
        },
        monthly_quota: if units.len() <= 1 && monthly_found {
            Some(monthly)
        } else {
            None
        },
        total_quota: if units.len() <= 1 && quota_found {
            Some(quota)
        } else {
            None
        },
        unit,
        units,
        accounts: rows,
    }
}

async fn admin_accounts(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let store = state.store.read().unwrap();
    let accounts: Vec<Value> = store
        .data
        .accounts
        .iter()
        .map(|a| account_json(&state, a))
        .collect();
    Json(json!({"accounts": accounts})).into_response()
}

async fn admin_patch_account(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    if body.get("credential").is_some() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "不支持手动设置凭证，请使用授权登录",
            "invalid_request_error",
        );
    }
    // `Some(None)` clears the reserve, `None` leaves it untouched.
    let reserve = match body.get("reserve_credits") {
        None => None,
        Some(Value::Null) => Some(None),
        Some(Value::String(s)) if s.trim().is_empty() => Some(None),
        Some(value) => {
            let parsed = value
                .as_f64()
                .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()));
            match parsed {
                Some(n) if n.is_finite() && n >= 0.0 => Some(Some(n)),
                _ => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "reserve_credits 必须是 ≥ 0 的数字",
                        "invalid_request_error",
                    )
                }
            }
        }
    };
    {
        let mut store = state.store.write().unwrap();
        let Some(account) = store.data.accounts.iter_mut().find(|a| a.id == id) else {
            return json_error(StatusCode::NOT_FOUND, "账号不存在", "not_found");
        };
        if let Some(name) = body.get("name").and_then(Value::as_str) {
            account.name = name.to_string();
        }
        let old_region = account.region.clone();
        let old_base = account.base_url.clone();
        if let Some(region) = body.get("region") {
            account.region = region
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }
        if let Some(base) = body.get("base_url") {
            account.base_url = base.as_str().filter(|s| !s.is_empty()).map(str::to_string);
        }
        if let Some(reserve) = reserve {
            account.reserve_credits = reserve;
        }
        if let Some(enabled) = body.get("enabled").and_then(Value::as_bool) {
            account.enabled = enabled;
            if enabled {
                account.cooldown_until = None;
                account.disabled_reason = None;
                account.last_error = None;
            }
        }
        // The cached catalog belongs to the previous upstream/realm.
        if old_region != account.region || old_base != account.base_url {
            let provider = account.provider.clone();
            let account_id = account.id.clone();
            store.data.model_cache.remove(&provider);
            store.data.account_model_cache.remove(&account_id);
        }
        let _ = store.save();
    }
    spawn_registry_refresh(state.clone());
    Json(json!({"ok": true})).into_response()
}

async fn admin_delete_account(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let removed = {
        let mut store = state.store.write().unwrap();
        store.remove_account(&id).unwrap_or(false)
    };
    if removed {
        spawn_registry_refresh(state.clone());
        Json(json!({"ok": true})).into_response()
    } else {
        json_error(StatusCode::NOT_FOUND, "账号不存在", "not_found")
    }
}

async fn admin_test_account(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let (provider, mut view, account) = {
        let store = state.store.read().unwrap();
        let Some(account) = store.account(&id).cloned() else {
            return json_error(StatusCode::NOT_FOUND, "账号不存在", "not_found");
        };
        let Some(provider) = state.provider(&account.provider) else {
            return json_error(
                StatusCode::BAD_REQUEST,
                "提供商未加载",
                "invalid_request_error",
            );
        };
        let view = view_owned(account_view(&store, &account));
        (provider, view, account)
    };
    if let Some(current) = prepare_account(&state, &provider, &account.id).await {
        view = owned_view_for(&state, &current);
    }
    let failed_credential = view.credential.clone();
    let mut result = provider.validate(&state.client, &view.as_view()).await;
    if let Err(original) = result {
        if matches!(&original, ProviderError::Auth(_)) {
            result = match refresh_after_auth(
                &state,
                &provider,
                &account.id,
                &failed_credential,
            )
            .await
            {
                Ok(Some(updated)) => {
                    view = owned_view_for(&state, &updated);
                    provider.validate(&state.client, &view.as_view()).await
                }
                Ok(None) => Err(original),
                Err(err) => Err(merge_refresh_error(original, err)),
            };
        } else {
            result = Err(original);
        }
    }
    match result {
        Ok(message) => {
            mark_success(&state, &account.id);
            Json(json!({"ok": true, "message": message})).into_response()
        }
        Err(err) => json_error(
            StatusCode::BAD_REQUEST,
            format!("测试失败: {err}"),
            "authentication_error",
        ),
    }
}

/// Owned copy of an [`AccountView`], needed when the store lock is released
/// before an await.
#[derive(Clone)]
struct OwnedView {
    id: String,
    name: String,
    credential: String,
    region: Option<String>,
    base_url: Option<String>,
    refresh_token: Option<String>,
    expires_at: Option<i64>,
}

impl OwnedView {
    fn as_view(&self) -> AccountView<'_> {
        AccountView {
            id: &self.id,
            name: &self.name,
            credential: &self.credential,
            region: self.region.as_deref(),
            base_url: self.base_url.as_deref(),
            refresh_token: self.refresh_token.as_deref(),
            expires_at: self.expires_at,
        }
    }
}

fn view_owned(view: AccountView<'_>) -> OwnedView {
    OwnedView {
        id: view.id.to_string(),
        name: view.name.to_string(),
        credential: view.credential.to_string(),
        region: view.region.map(str::to_string),
        base_url: view.base_url.map(str::to_string),
        refresh_token: view.refresh_token.map(str::to_string),
        expires_at: view.expires_at,
    }
}

struct LoginApplyOutcome {
    id: String,
    created: bool,
}

/// Apply a successful interactive login to the store.
///
/// A targeted re-login (`relogin_account_id`) always updates that exact
/// account, even if the upstream remote id changed; other account settings
/// such as `reserve_credits`, custom `name`, `base_url`, created time and
/// check-in history stay intact. Without a target, dedupe by stable upstream
/// identity, then by credential. NEVER by display name: fallback names collide
/// and would overwrite unrelated accounts.
fn apply_login_account(
    data: &mut gateway_core::StoreFile,
    provider_id: &str,
    display_name: &str,
    login: &gateway_core::LoginAccount,
    relogin_account_id: Option<&str>,
) -> LoginApplyOutcome {
    let targeted = relogin_account_id.and_then(|target| {
        data.accounts
            .iter()
            .position(|a| a.id == target && a.provider == provider_id)
    });
    let existing = targeted
        .or_else(|| {
            login
                .remote_id
                .as_deref()
                .filter(|id| !id.is_empty())
                .and_then(|remote| {
                    data.accounts.iter().position(|a| {
                        a.provider == provider_id && a.remote_id.as_deref() == Some(remote)
                    })
                })
        })
        .or_else(|| {
            data.accounts.iter().position(|a| {
                a.provider == provider_id && a.credential == login.credential
            })
        });
    match existing {
        Some(index) => {
            let a = &mut data.accounts[index];
            a.credential = login.credential.clone();
            a.refresh_token = login.refresh_token.clone();
            a.refresh_rejected_at = None;
            a.expires_at = login.expires_at;
            if let Some(remote_id) = login.remote_id.as_deref().filter(|id| !id.is_empty()) {
                a.remote_id = Some(remote_id.to_string());
            }
            a.region = login.region.clone().or_else(|| a.region.clone());
            a.base_url = login.base_url.clone().or_else(|| a.base_url.clone());
            a.enabled = true;
            a.cooldown_until = None;
            a.disabled_reason = None;
            a.last_error = None;
            LoginApplyOutcome {
                id: a.id.clone(),
                created: false,
            }
        }
        None => {
            let mut a = Account::new(provider_id, display_name, &login.credential);
            a.refresh_token = login.refresh_token.clone();
            a.expires_at = login.expires_at;
            a.remote_id = login.remote_id.clone();
            a.region = login.region.clone();
            a.base_url = login.base_url.clone();
            let id = a.id.clone();
            data.accounts.push(a);
            LoginApplyOutcome { id, created: true }
        }
    }
}

async fn admin_login_start(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let provider_id = body.get("provider").and_then(Value::as_str).unwrap_or("");
    let Some(provider) = state.provider(provider_id) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "未知提供商",
            "invalid_request_error",
        );
    };
    if !provider.supports_login() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "该提供商不支持浏览器登录",
            "invalid_request_error",
        );
    }
    let relogin_account_id = body
        .get("account_id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let mut region = body
        .get("region")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let mut name = body
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    if let Some(target_id) = relogin_account_id.as_deref() {
        let store = state.store.read().unwrap();
        let Some(account) = store.account(target_id) else {
            return json_error(StatusCode::NOT_FOUND, "账号不存在", "not_found");
        };
        if account.provider != provider_id {
            return json_error(
                StatusCode::BAD_REQUEST,
                "账号与提供商不匹配",
                "invalid_request_error",
            );
        }
        if region.is_none() {
            region = account.region.clone();
        }
        if name.is_none() {
            name = Some(account.name.clone());
        }
    }
    let base = state
        .store
        .read()
        .unwrap()
        .provider_settings(provider_id)
        .base_url;
    match provider
        .start_login(&state.client, region.as_deref(), base.as_deref())
        .await
    {
        Ok(start) => {
            let flow_id = format!("{}:{}", provider.id(), start.flow_id);
            state.logins.lock().await.insert(
                flow_id.clone(),
                PendingLogin {
                    name,
                    relogin_account_id,
                    started_at: gateway_core::now_ms(),
                },
            );
            Json(json!({
                "flow_id": flow_id,
                "url": start.url,
                "message": start.message,
                "provider": provider.id(),
                "expires_at": start.expires_at,
            }))
            .into_response()
        }
        Err(err) => provider_error_response(&err),
    }
}

async fn admin_login_poll(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(flow_id): Path<String>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let Some(pending) = state.logins.lock().await.get(&flow_id).cloned() else {
        return json_error(StatusCode::NOT_FOUND, "登录会话不存在或已结束", "not_found");
    };
    if gateway_core::now_ms() - pending.started_at > 10 * 60 * 1000 {
        state.logins.lock().await.remove(&flow_id);
        return Json(json!({"status": "expired", "message": "登录链接已过期，请重新获取"}))
            .into_response();
    }
    let Some((provider_id, provider_flow)) = flow_id.split_once(':') else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "无效的 flow_id",
            "invalid_request_error",
        );
    };
    let Some(provider) = state.provider(provider_id) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "未知提供商",
            "invalid_request_error",
        );
    };
    match provider.poll_login(&state.client, provider_flow).await {
        Ok(LoginPoll::Pending { message }) => {
            Json(json!({"status": "pending", "message": message})).into_response()
        }
        Ok(LoginPoll::Expired { message }) => {
            state.logins.lock().await.remove(&flow_id);
            Json(json!({"status": "expired", "message": message})).into_response()
        }
        Ok(LoginPoll::Failed { message }) => {
            state.logins.lock().await.remove(&flow_id);
            Json(json!({"status": "failed", "message": message})).into_response()
        }
        Ok(LoginPoll::Success(login)) => {
            state.logins.lock().await.remove(&flow_id);
            if login.credential.trim().is_empty() {
                return json_error(
                    StatusCode::BAD_GATEWAY,
                    "授权成功但未返回凭证",
                    "upstream_error",
                );
            }
            let (account, account_id, updated) = {
                let mut store = state.store.write().unwrap();
                let display_name = pending
                    .name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| {
                        if login.name.trim().is_empty() {
                            provider.name().to_string()
                        } else {
                            login.name.clone()
                        }
                    });
                let outcome = apply_login_account(
                    &mut store.data,
                    provider.id(),
                    &display_name,
                    &login,
                    pending.relogin_account_id.as_deref(),
                );
                if outcome.created {
                    // A new account may have a different plan/model catalog.
                    store.data.model_cache.remove(provider.id());
                } else {
                    // Re-login may reflect a plan change; refresh this account's
                    // catalog instead of trusting its old cached list.
                    store.data.account_model_cache.remove(&outcome.id);
                }
                if let Err(err) = store.save() {
                    return json_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("保存账号失败: {err}"),
                        "server_error",
                    );
                }
                let account = store
                    .account(&outcome.id)
                    .map(|a| account_json(&state, a))
                    .unwrap_or(Value::Null);
                (account, outcome.id, !outcome.created)
            };
            // Await the refresh so the login response already reflects the
            // new account's models (a background refresh races the UI reload).
            let registry = refresh_registry(&state).await;
            *state.registry.write().unwrap() = registry;
            Json(json!({
                "status": "success",
                "account_id": account_id,
                "account": account,
                "updated": updated,
            }))
            .into_response()
        }
        Err(err) => match err {
            // Transient upstream failures should not abort the user's login
            // window; keep the flow alive and retry on the next poll.
            ProviderError::Unavailable(message) => Json(json!({
                "status": "pending",
                "message": format!("授权轮询暂时失败，正在重试: {message}"),
            }))
            .into_response(),
            other => {
                state.logins.lock().await.remove(&flow_id);
                provider_error_response(&other)
            }
        },
    }
}

async fn admin_login_cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(flow_id): Path<String>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    state.logins.lock().await.remove(&flow_id);
    if let Some((provider_id, provider_flow)) = flow_id.split_once(':') {
        if let Some(provider) = state.provider(provider_id) {
            provider.cancel_login(provider_flow).await;
        }
    }
    Json(json!({"ok": true})).into_response()
}

async fn admin_checkin_account(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    match run_checkin(&state, Some(id), false).await {
        Ok(items) => Json(json!({"ok": true, "results": items})).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    }
}

async fn admin_checkin_all(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    match run_checkin(&state, None, false).await {
        Ok(items) => Json(json!({"ok": true, "results": items})).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    }
}

async fn run_checkin(
    state: &Arc<AppState>,
    account_id: Option<String>,
    only_auto_providers: bool,
) -> Result<Vec<Value>, String> {
    let accounts: Vec<Account> = {
        let store = state.store.read().unwrap();
        store
            .data
            .accounts
            .iter()
            .filter(|a| account_id.as_ref().map(|id| &a.id == id).unwrap_or(true))
            .filter(|a| a.enabled)
            .filter(|a| {
                if !only_auto_providers {
                    return true;
                }
                store
                    .data
                    .providers
                    .get(&a.provider)
                    .map(|p| p.enabled && p.auto_checkin)
                    .unwrap_or(false)
            })
            .cloned()
            .collect()
    };
    if let Some(id) = &account_id {
        if accounts.is_empty() {
            return Err(format!("账号 {id} 不存在或已停用"));
        }
    }
    let mut results = Vec::new();
    for account in accounts {
        let Some(provider) = state.provider(&account.provider) else {
            continue;
        };
        let mut view = {
            let store = state.store.read().unwrap();
            view_owned(account_view(&store, &account))
        };
        if let Some(current) = prepare_account(state, &provider, &account.id).await {
            view = owned_view_for(state, &current);
        }
        let failed_credential = view.credential.clone();
        let mut outcome = provider.checkin(&state.client, &view.as_view()).await;
        if let Err(original) = outcome {
            if matches!(&original, ProviderError::Auth(_)) {
                outcome = match refresh_after_auth(
                    state,
                    &provider,
                    &account.id,
                    &failed_credential,
                )
                .await
                {
                    Ok(Some(updated)) => {
                        view = owned_view_for(state, &updated);
                        provider.checkin(&state.client, &view.as_view()).await
                    }
                    Ok(None) => Err(original),
                    Err(err) => Err(merge_refresh_error(original, err)),
                };
            } else {
                outcome = Err(original);
            }
        }
        match outcome {
            Ok(outcome) => {
                let record = CheckinRecord {
                    date: gateway_core::today_local(),
                    status: outcome.status.clone(),
                    message: outcome.message.clone(),
                    reward: outcome.reward,
                    at: gateway_core::now_ms(),
                };
                {
                    let mut store = state.store.write().unwrap();
                    if let Some(a) = store.data.accounts.iter_mut().find(|a| a.id == account.id) {
                        a.last_checkin = Some(record);
                        // A successful/already/skipped check-in proves the
                        // credential works; drop the stale red error shown by
                        // the console (e.g. a previous 10001 misclassification).
                        a.last_error = None;
                        a.cooldown_until = None;
                    }
                    let _ = store.save();
                }
                results.push(json!({
                    "account_id": account.id,
                    "name": account.name,
                    "provider": account.provider,
                    "status": outcome.status,
                    "message": outcome.message,
                    "reward": outcome.reward,
                }));
            }
            Err(err) => {
                mark_failure(state, &account.id, &err);
                results.push(json!({
                    "account_id": account.id,
                    "name": account.name,
                    "provider": account.provider,
                    "status": "error",
                    "message": err.to_string(),
                }));
            }
        }
    }
    Ok(results)
}

async fn admin_providers(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let store = state.store.read().unwrap();
    let registry = state.registry.read().unwrap();
    let providers: Vec<Value> = state
        .providers
        .iter()
        .map(|p| {
            let settings = store.provider_settings(p.id());
            let account_count = store
                .data
                .accounts
                .iter()
                .filter(|a| a.provider == p.id())
                .count();
            let model_count = registry
                .entries()
                .iter()
                .filter(|e| e.variants.iter().any(|v| v.provider == p.id()))
                .count();
            json!({
                "id": p.id(),
                "name": p.name(),
                "default_base_url": p.default_base_url(),
                "supports_login": p.supports_login(),
                "enabled": settings.enabled,
                "auto_checkin": settings.auto_checkin,
                "base_url": settings.base_url,
                "account_count": account_count,
                "model_count": model_count,
                "models_source": registry.sources.get(p.id()).map(|s| s.source.clone()),
                "model_error": registry.sources.get(p.id()).and_then(|s| s.error.clone()),
            })
        })
        .collect();
    Json(json!({"providers": providers})).into_response()
}

async fn admin_patch_provider(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    if state.provider(&id).is_none() {
        return json_error(StatusCode::NOT_FOUND, "提供商不存在", "not_found");
    }
    {
        let mut store = state.store.write().unwrap();
        let old_base = store
            .data
            .providers
            .get(&id)
            .and_then(|p| p.base_url.clone());
        {
            let settings = store.data.providers.entry(id.clone()).or_default();
            if let Some(enabled) = body.get("enabled").and_then(Value::as_bool) {
                settings.enabled = enabled;
            }
            if let Some(auto) = body.get("auto_checkin").and_then(Value::as_bool) {
                settings.auto_checkin = auto;
            }
            if let Some(base) = body.get("base_url") {
                settings.base_url = base.as_str().filter(|s| !s.is_empty()).map(str::to_string);
            }
        }
        let new_base = store
            .data
            .providers
            .get(&id)
            .and_then(|p| p.base_url.clone());
        if old_base != new_base {
            // A cached catalog from the old Base URL must not leak into the
            // new upstream; refresh will repopulate it.
            store.data.model_cache.remove(&id);
        }
        let _ = store.save();
    }
    spawn_registry_refresh(state.clone());
    Json(json!({"ok": true})).into_response()
}

fn spawn_registry_refresh(state: Arc<AppState>) {
    tokio::spawn(async move {
        let registry = refresh_registry(&state).await;
        *state.registry.write().unwrap() = registry;
    });
}

async fn admin_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let accounts_snapshot: Vec<Account> = {
        let store = state.store.read().unwrap();
        store.data.accounts.clone()
    };
    let now = gateway_core::now_ms();
    let denials: HashMap<String, ModelLimit> = {
        let mut limits = state.account_model_limits.lock().await;
        limits.retain(|_, limit| limit.until_ms > now);
        limits.clone()
    };
    let account_availability = |variant: &gateway_core::registry::ModelVariant| -> (Vec<Value>, Vec<String>) {
        let mut ids: Vec<String> = if variant.accounts.is_empty() {
            accounts_snapshot
                .iter()
                .filter(|a| a.provider == variant.provider)
                .map(|a| a.id.clone())
                .collect()
        } else {
            variant.accounts.clone()
        };
        ids.retain(|id| accounts_snapshot.iter().any(|a| &a.id == id));
        let mut rows = Vec::new();
        let mut regions: Vec<String> = Vec::new();
        for id in ids {
            let Some(account) = accounts_snapshot.iter().find(|a| a.id == id) else {
                continue;
            };
            let denial = denials.get(&account_limit_key(
                &variant.provider,
                &account.id,
                &variant.model.upstream_id,
            ));
            if let Some(region) = account.region.as_deref().filter(|r| !r.is_empty()) {
                if !regions.iter().any(|r| r == region) {
                    regions.push(region.to_string());
                }
            }
            rows.push(json!({
                "id": account.id,
                "name": account.name,
                "region": account.region,
                "enabled": account.enabled,
                "available": account.enabled && denial.is_none(),
                "denied": denial.is_some(),
                "denied_reason": denial.map(|limit| limit.reason.clone()),
            }));
        }
        (rows, regions)
    };

    let registry = state.registry.read().unwrap();
    let models: Vec<Value> = registry
        .entries()
        .iter()
        .map(|e| {
            let variants: Vec<Value> = e
                .variants
                .iter()
                .map(|v| {
                    let (accounts, regions) = account_availability(v);
                    json!({
                        "provider": v.provider.clone(),
                        "upstream_id": v.model.upstream_id.clone(),
                        "id": v.model.id.clone(),
                        "scoped": !v.accounts.is_empty(),
                        "accounts": accounts,
                        "regions": regions,
                    })
                })
                .collect();
            json!({
                "id": e.exposed_id,
                "provider": e.variants.first().map(|v| v.provider.clone()).unwrap_or_default(),
                "providers": e.providers(),
                "upstream_id": e.variants.first().map(|v| v.model.upstream_id.clone()).unwrap_or_default(),
                "upstream_ids": e.variants.iter().map(|v| v.model.upstream_id.clone()).collect::<Vec<_>>(),
                "name": e.name,
                "context_length": e.context_length,
                "reasoning": e.reasoning,
                "vision": e.vision,
                "merged": e.variants.len() > 1,
                "variants": variants,
            })
        })
        .collect();
    Json(json!({
        "models": models,
        "refreshed_at": registry.refreshed_at(),
        "used_fallback": registry.used_fallback,
    }))
    .into_response()
}

async fn admin_refresh_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    let registry = refresh_registry(&state).await;
    let count = registry.entries().len();
    *state.registry.write().unwrap() = registry;
    Json(json!({"ok": true, "models": count})).into_response()
}

fn settings_json(state: &AppState) -> Value {
    let store = state.store.read().unwrap();
    let s = &store.data.settings;
    let chars: Vec<char> = s.api_key.chars().collect();
    let head: String = chars.iter().take(6).collect();
    let tail: String = chars.iter().skip(chars.len().saturating_sub(4)).collect();
    let masked = format!("{head}…{tail}");
    json!({
        "host": s.host,
        "port": s.port,
        "api_key_masked": masked,
        "auto_checkin": s.auto_checkin,
        "checkin_time": s.checkin_time,
        "request_timeout_secs": s.request_timeout_secs,
        "last_auto_checkin": store.data.last_auto_checkin,
    })
}

async fn admin_settings(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    Json(settings_json(&state)).into_response()
}

async fn admin_patch_settings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&headers, &state) {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "无效的 API Key",
            "authentication_error",
        );
    }
    {
        let mut store = state.store.write().unwrap();
        let s = &mut store.data.settings;
        if let Some(v) = body.get("auto_checkin").and_then(Value::as_bool) {
            s.auto_checkin = v;
        }
        if let Some(v) = body.get("checkin_time").and_then(Value::as_str) {
            if valid_hhmm(v) {
                s.checkin_time = v.to_string();
            } else {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "checkin_time 必须是 HH:MM",
                    "invalid_request_error",
                );
            }
        }
        if let Some(v) = body.get("request_timeout_secs").and_then(Value::as_u64) {
            s.request_timeout_secs = v.clamp(10, 3600);
        }
        let _ = store.save();
    }
    Json(settings_json(&state)).into_response()
}

fn valid_hhmm(value: &str) -> bool {
    let Some((h, m)) = value.split_once(':') else {
        return false;
    };
    matches!((h.parse::<u32>(), m.parse::<u32>()), (Ok(h), Ok(m)) if h < 24 && m < 60)
}

// ---------------------------------------------------------------------------
// Background scheduler
// ---------------------------------------------------------------------------

/// Proactively renew OAuth credentials that are near expiry, even when no
/// client traffic is hitting the account.
pub async fn refresh_expiring_accounts(state: &AppState) {
    let accounts: Vec<(String, Arc<dyn Provider>)> = {
        let store = state.store.read().unwrap();
        store
            .data
            .accounts
            .iter()
            .filter(|a| a.enabled)
            .filter_map(|a| Some((a.id.clone(), state.provider(&a.provider)?)))
            .collect()
    };
    for (account_id, provider) in accounts {
        if let Err(err) = refresh_account(state, &provider, &account_id, None).await {
            tracing::warn!(
                provider = provider.id(),
                account_id,
                error = %err,
                "OAuth 凭证自动续期失败"
            );
        }
    }
}

pub fn spawn_scheduler(state: Arc<AppState>) {
    // Prime balances shortly after startup so routing can use them.
    {
        let state = state.clone();
        tokio::spawn(async move {
            let snapshot = fetch_credits(&state).await;
            *state.credits.lock().await = Some(snapshot);
        });
    }
    tokio::spawn(async move {
        let mut last_model_refresh = 0i64;
        let mut last_credit_refresh = gateway_core::now_ms();
        let mut last_token_refresh = gateway_core::now_ms();
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            let now = chrono::Local::now();
            let auto = {
                let store = state.store.read().unwrap();
                store.data.settings.auto_checkin
            };
            if auto {
                let (due, done_today) = {
                    let store = state.store.read().unwrap();
                    let time = store.data.settings.checkin_time.clone();
                    let due = now.format("%H:%M").to_string() >= time;
                    let done = store.data.last_auto_checkin.as_deref()
                        == Some(gateway_core::today_local().as_str());
                    (due, done)
                };
                if due && !done_today {
                    tracing::info!("running scheduled check-in");
                    match run_checkin(&state, None, true).await {
                        Ok(results) => {
                            tracing::info!(count = results.len(), "scheduled check-in finished")
                        }
                        Err(e) => tracing::warn!(error = %e, "scheduled check-in failed"),
                    }
                    let mut store = state.store.write().unwrap();
                    store.data.last_auto_checkin = Some(gateway_core::today_local());
                    let _ = store.save();
                }
            }
            if gateway_core::now_ms() - last_token_refresh > 3_600_000 {
                last_token_refresh = gateway_core::now_ms();
                refresh_expiring_accounts(&state).await;
            }
            if gateway_core::now_ms() - last_model_refresh > 3_600_000 {
                last_model_refresh = gateway_core::now_ms();
                let registry = refresh_registry(&state).await;
                *state.registry.write().unwrap() = registry;
            }
            if gateway_core::now_ms() - last_credit_refresh > 300_000 {
                last_credit_refresh = gateway_core::now_ms();
                let snapshot = fetch_credits(&state).await;
                *state.credits.lock().await = Some(snapshot);
            }
        }
    });
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    use axum::http::HeaderValue;

    fn request(messages: Value) -> Value {
        serde_json::json!({"model": "glm-5.3", "messages": messages})
    }

    #[test]
    fn session_key_is_stable_across_appended_turns() {
        let headers = HeaderMap::new();
        let first = request(serde_json::json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"}
        ]));
        let later = request(serde_json::json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "again"}
        ]));
        let other = request(serde_json::json!([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "different"}
        ]));
        let key = session_key(&headers, &first, "glm-5.3");
        assert_eq!(key, session_key(&headers, &later, "glm-5.3"));
        assert_ne!(key, session_key(&headers, &other, "glm-5.3"));
    }

    #[test]
    fn explicit_session_header_wins() {
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static("abc"));
        let key = session_key(&headers, &request(serde_json::json!([])), "glm-5.3");
        assert_eq!(key, "glm-5.3:explicit:abc");
    }

    #[test]
    fn records_model_time_window_limits() {
        let err = ProviderError::RateLimited {
            message: "slow down".into(),
            retry_after_ms: 120_000,
        };
        assert_eq!(limit_from_error(&err).unwrap().0, 120_000);
        // Plan gates and other per-account rejections must not ban the model
        // for every account of the provider.
        let err = ProviderError::BadRequest("daily limit exceeded".into());
        assert!(limit_from_error(&err).is_none());
        let err = ProviderError::BadRequest("该模型当前不可用或需要订阅".into());
        assert!(limit_from_error(&err).is_none());
    }

    fn snapshot_with(account_id: &str, credits: f64, at: i64) -> CreditSnapshot {
        CreditSnapshot {
            at,
            total: Some(credits),
            monthly_quota: None,
            total_quota: None,
            unit: Some("credits".into()),
            units: vec!["credits".into()],
            accounts: vec![serde_json::json!({
                "account_id": account_id,
                "credits": credits,
                "unit": "credits",
            })],
        }
    }

    #[test]
    fn reserve_blocks_at_or_below_threshold_only() {
        let now = gateway_core::now_ms();
        let mut account = Account::new("qoder", "a", "dt");
        account.id = "a1".into();

        // No reserve configured: never blocked, even at zero balance.
        assert!(!below_reserve(
            &account,
            Some(&snapshot_with("a1", 0.0, now))
        ));

        account.reserve_credits = Some(5.0);
        assert!(!below_reserve(
            &account,
            Some(&snapshot_with("a1", 5.01, now))
        ));
        assert!(below_reserve(
            &account,
            Some(&snapshot_with("a1", 5.0, now))
        ));
        assert!(below_reserve(
            &account,
            Some(&snapshot_with("a1", 0.0, now))
        ));

        // Unknown or stale balances never block.
        assert!(!below_reserve(&account, None));
        assert!(!below_reserve(
            &account,
            Some(&snapshot_with("a1", 1.0, now - CREDIT_FRESH_MS - 1))
        ));
        assert!(!below_reserve(
            &account,
            Some(&snapshot_with("other", 1.0, now))
        ));

        // 0 explicitly means "no guard".
        account.reserve_credits = Some(0.0);
        assert!(!below_reserve(
            &account,
            Some(&snapshot_with("a1", 0.0, now))
        ));
    }

    #[tokio::test]
    async fn reserve_filters_candidates_and_reports_blocked_names() {
        let dir = std::env::temp_dir().join(format!(
            "apip-reserve-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let state = routing_state(&dir);

        let mut low = Account::new("fake", "low", "x");
        low.reserve_credits = Some(10.0);
        let low_id = low.id.clone();
        let mut high = Account::new("fake", "high", "y");
        high.reserve_credits = Some(10.0);
        let high_id = high.id.clone();
        {
            let mut store = state.store.write().unwrap();
            store.data.accounts = vec![low, high];
        }
        *state.credits.lock().await = Some(CreditSnapshot {
            at: gateway_core::now_ms(),
            total: Some(21.0),
            monthly_quota: None,
            total_quota: None,
            unit: Some("credits".into()),
            units: vec!["credits".into()],
            accounts: vec![
                serde_json::json!({"account_id": low_id, "credits": 10.0}),
                serde_json::json!({"account_id": high_id, "credits": 11.0}),
            ],
        });

        let candidates = ordered_candidates(&state, "fake").await;
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].id, high_id);
        assert_eq!(reserve_blocked_names(&state, "fake").await, vec!["low"]);
    }

    #[test]
    fn targeted_relogin_updates_in_place_and_preserves_configuration() {
        let mut data = gateway_core::StoreFile::default();
        let mut account = Account::new("fake", "自定义名称", "old-access");
        account.reserve_credits = Some(12.5);
        account.base_url = Some("https://custom.example".into());
        account.region = Some("cn".into());
        account.remote_id = Some("old-remote".into());
        account.refresh_token = Some("old-refresh".into());
        account.refresh_rejected_at = Some(123);
        account.enabled = false;
        account.cooldown_until = Some(456);
        account.disabled_reason = Some("auth".into());
        account.last_error = Some("refresh rejected".into());
        account.last_checkin = Some(CheckinRecord {
            date: "2026-01-01".into(),
            status: "success".into(),
            message: "已签到".into(),
            reward: Some(1.0),
            at: 789,
        });
        let original_created_at = account.created_at;
        let id = account.id.clone();
        data.accounts.push(account);

        let login = gateway_core::LoginAccount {
            name: "上游新昵称".into(),
            remote_id: Some("new-remote".into()),
            credential: "new-access".into(),
            refresh_token: Some("new-refresh".into()),
            expires_at: Some(9999),
            region: Some("cn".into()),
            base_url: None,
        };
        let outcome = apply_login_account(&mut data, "fake", "上游新昵称", &login, Some(&id));

        assert_eq!(outcome.id, id);
        assert!(!outcome.created);
        assert_eq!(data.accounts.len(), 1);
        let updated = &data.accounts[0];
        assert_eq!(updated.id, id);
        assert_eq!(updated.name, "自定义名称");
        assert_eq!(updated.reserve_credits, Some(12.5));
        assert_eq!(updated.base_url.as_deref(), Some("https://custom.example"));
        assert_eq!(updated.region.as_deref(), Some("cn"));
        assert_eq!(updated.created_at, original_created_at);
        assert_eq!(updated.last_checkin.as_ref().unwrap().message, "已签到");
        assert_eq!(updated.credential, "new-access");
        assert_eq!(updated.refresh_token.as_deref(), Some("new-refresh"));
        assert_eq!(updated.expires_at, Some(9999));
        assert_eq!(updated.remote_id.as_deref(), Some("new-remote"));
        assert!(updated.refresh_rejected_at.is_none());
        assert!(updated.enabled);
        assert!(updated.cooldown_until.is_none());
        assert!(updated.disabled_reason.is_none());
        assert!(updated.last_error.is_none());
    }

    #[test]
    fn login_without_target_dedupes_and_preserves_reserve() {
        let mut data = gateway_core::StoreFile::default();
        let mut account = Account::new("fake", "keep-name", "old-access");
        account.remote_id = Some("uid-1".into());
        account.reserve_credits = Some(5.0);
        let id = account.id.clone();
        data.accounts.push(account);

        let login = gateway_core::LoginAccount {
            name: "ignored".into(),
            remote_id: Some("uid-1".into()),
            credential: "new-access".into(),
            refresh_token: Some("new-refresh".into()),
            expires_at: None,
            region: Some("global".into()),
            base_url: None,
        };
        let outcome = apply_login_account(&mut data, "fake", "ignored", &login, None);
        assert_eq!(outcome.id, id);
        assert!(!outcome.created);
        assert_eq!(data.accounts.len(), 1);
        assert_eq!(data.accounts[0].reserve_credits, Some(5.0));
        assert_eq!(data.accounts[0].name, "keep-name");

        // Missing/deleted target falls back to normal dedupe/create.
        let login2 = gateway_core::LoginAccount {
            name: "上游昵称".into(),
            remote_id: Some("uid-2".into()),
            credential: "another-access".into(),
            refresh_token: None,
            expires_at: None,
            region: Some("cn".into()),
            base_url: Some("https://new.example".into()),
        };
        let outcome = apply_login_account(&mut data, "fake", "上游昵称", &login2, Some("gone"));
        assert!(outcome.created);
        assert_eq!(data.accounts.len(), 2);
        assert_eq!(
            data.accounts[1].base_url.as_deref(),
            Some("https://new.example")
        );
    }

    #[tokio::test]
    async fn session_pinned_account_is_preferred_and_kept() {
        let dir = std::env::temp_dir().join(format!(
            "apip-session-pin-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let state = routing_state(&dir);
        let first = Account::new("fake", "first", "x");
        let first_id = first.id.clone();
        let second = Account::new("fake", "second", "y");
        let second_id = second.id.clone();
        {
            let mut store = state.store.write().unwrap();
            store.data.accounts = vec![first, second];
        }

        // Without a pin, the pool still round-robins between accounts.
        let a = ordered_candidates(&state, "fake").await;
        let b = ordered_candidates(&state, "fake").await;
        assert_ne!(a[0].id, b[0].id);

        // A pinned account stays first on every turn of the session.
        for _ in 0..4 {
            let ordered = ordered_candidates_for_session(
                &state,
                "fake",
                "glm-5.3",
                &[],
                Some(&second_id),
            )
            .await;
            assert_eq!(ordered[0].id, second_id);
            assert_eq!(ordered.len(), 2);
        }

        // If the pinned account is no longer eligible (model scope excludes
        // it), routing falls back to the remaining eligible account.
        let ordered = ordered_candidates_for_session(
            &state,
            "fake",
            "glm-5.3",
            std::slice::from_ref(&first_id),
            Some(&second_id),
        )
        .await;
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0].id, first_id);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn credit_score_ignores_other_units() {
        let snapshot = Some(CreditSnapshot {
            at: gateway_core::now_ms(),
            total: Some(150.0),
            monthly_quota: None,
            total_quota: None,
            unit: Some("credits".into()),
            units: vec!["credits".into()],
            accounts: vec![
                serde_json::json!({"provider":"qoder","credits":100.0,"unit":"credits"}),
                serde_json::json!({"provider":"qoder","credits":50.0,"unit":"tokens"}),
                serde_json::json!({"provider":"workbuddy","credits":0.0,"unit":"credits"}),
            ],
        });
        assert_eq!(provider_credit_score(&snapshot, "qoder"), 100.0);
        assert_eq!(provider_credit_score(&snapshot, "workbuddy"), 0.0);
        assert_eq!(provider_credit_score(&None, "qoder"), 0.0);
    }
    fn routing_state(dir: &std::path::Path) -> AppState {
        let store = Store::load(dir, &[]).unwrap();
        AppState {
            store: Arc::new(RwLock::new(store)),
            providers: Vec::new(),
            registry: Arc::new(RwLock::new(ModelRegistry::default())),
            client: reqwest::Client::new(),
            started_at: gateway_core::now_ms(),
            cursors: tokio::sync::Mutex::new(HashMap::new()),
            logins: tokio::sync::Mutex::new(HashMap::new()),
            stats: Arc::new(StatsStore::load(dir)),
            credits: tokio::sync::Mutex::new(None),
            model_limits: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            account_model_limits: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            session_pins: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            refresh_locks: tokio::sync::Mutex::new(HashMap::new()),
        }
    }

    #[tokio::test]
    async fn routing_prefers_credits_then_session_pin_then_limits() {
        let dir = std::env::temp_dir().join(format!(
            "apip-routing-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let state = routing_state(&dir);
        let variants = vec![
            ("workbuddy".to_string(), "glm-5.3".to_string()),
            ("qoder".to_string(), "gmodel".to_string()),
        ];
        *state.credits.lock().await = Some(CreditSnapshot {
            at: gateway_core::now_ms(),
            total: Some(100.0),
            monthly_quota: None,
            total_quota: None,
            unit: Some("credits".into()),
            units: vec!["credits".into()],
            accounts: vec![
                serde_json::json!({"provider":"workbuddy","credits":0.0,"unit":"credits"}),
                serde_json::json!({"provider":"qoder","credits":100.0,"unit":"credits"}),
            ],
        });

        let ordered = order_variants(&state, &variants, "session-a")
            .await
            .unwrap();
        assert_eq!(ordered[0].0, "qoder");

        state.session_pins.lock().await.insert(
            "session-a".into(),
            SessionPin {
                provider: "workbuddy".into(),
                upstream_model: "glm-5.3".into(),
                account_id: None,
                at: gateway_core::now_ms(),
            },
        );
        let ordered = order_variants(&state, &variants, "session-a")
            .await
            .unwrap();
        assert_eq!(ordered[0].0, "workbuddy");

        state.model_limits.lock().await.insert(
            limit_key("workbuddy", "glm-5.3"),
            ModelLimit {
                until_ms: gateway_core::now_ms() + 60_000,
                reason: "daily limit".into(),
            },
        );
        let ordered = order_variants(&state, &variants, "session-a")
            .await
            .unwrap();
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0].0, "qoder");

        state.model_limits.lock().await.insert(
            limit_key("qoder", "gmodel"),
            ModelLimit {
                until_ms: gateway_core::now_ms() + 60_000,
                reason: "quota".into(),
            },
        );
        assert!(order_variants(&state, &variants, "session-a")
            .await
            .is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
    struct FakeProvider;

    #[async_trait::async_trait]
    impl Provider for FakeProvider {
        fn id(&self) -> &'static str {
            "fake"
        }
        fn name(&self) -> &'static str {
            "Fake"
        }
        fn default_base_url(&self) -> &'static str {
            "http://localhost"
        }
        fn fallback_models(&self) -> Vec<RemoteModel> {
            Vec::new()
        }
        async fn models(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<Vec<RemoteModel>, ProviderError> {
            Ok(Vec::new())
        }
        async fn chat(
            &self,
            _client: &reqwest::Client,
            account: &gateway_core::AccountView<'_>,
            _request: &Value,
            _upstream_model: &str,
        ) -> Result<gateway_core::ChatStream, ProviderError> {
            if account.credential == "bad" {
                Err(ProviderError::RateLimited {
                    message: "per-account limit".into(),
                    retry_after_ms: 60_000,
                })
            } else if account.credential == "plan" {
                Err(ProviderError::BadRequest(
                    "该模型当前不可用或需要订阅".into(),
                ))
            } else {
                Ok(Box::pin(futures::stream::empty()))
            }
        }
        async fn checkin(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<gateway_core::CheckinOutcome, ProviderError> {
            Ok(gateway_core::CheckinOutcome {
                status: "skipped".into(),
                message: "test".into(),
                reward: None,
            })
        }
    }

    #[tokio::test]
    async fn per_account_limit_does_not_poison_provider_when_next_account_succeeds() {
        let dir = std::env::temp_dir().join(format!(
            "apip-limit-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut base = routing_state(&dir);
        let provider: Arc<dyn Provider> = Arc::new(FakeProvider);
        base.providers = vec![provider.clone()];
        let state = Arc::new(base);
        let accounts = vec![
            Account::new("fake", "bad", "bad"),
            Account::new("fake", "good", "good"),
        ];
        let result = open_stream(
            &state,
            provider.clone(),
            accounts,
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_ok());
        assert!(state.model_limits.lock().await.is_empty());

        let plan_then_good = vec![
            Account::new("fake", "plan", "plan"),
            Account::new("fake", "good2", "good"),
        ];
        let result = open_stream(
            &state,
            provider.clone(),
            plan_then_good,
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_ok());
        assert!(state.model_limits.lock().await.is_empty());

        let all_bad = vec![
            Account::new("fake", "bad", "bad"),
            Account::new("fake", "bad2", "bad"),
        ];
        let result = open_stream(
            &state,
            provider.clone(),
            all_bad,
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_err());
        assert!(state
            .model_limits
            .lock()
            .await
            .contains_key(&limit_key("fake", "m")));

        state.model_limits.lock().await.clear();
        // One account is rate-limited, another only plan-gated: the provider
        // must stay eligible because the plan gate is account-specific.
        let mixed = vec![
            Account::new("fake", "bad3", "bad"),
            Account::new("fake", "plan3", "plan"),
        ];
        let result =
            open_stream(&state, provider.clone(), mixed, &serde_json::json!({}), "m").await;
        assert!(result.is_err());
        assert!(state.model_limits.lock().await.is_empty());

        state.model_limits.lock().await.clear();
        let all_plan = vec![
            Account::new("fake", "plan", "plan"),
            Account::new("fake", "plan2", "plan"),
        ];
        let result = open_stream(&state, provider, all_plan, &serde_json::json!({}), "m").await;
        assert!(result.is_err());
        // Plan gates are account-specific: another account (or one added
        // later) may still serve the model, so no provider-wide ban.
        assert!(state.model_limits.lock().await.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn responses_stream_emits_responses_events() {
        let dir = std::env::temp_dir().join(format!(
            "apip-responses-stream-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let stats = Arc::new(StatsStore::load(&dir));
        let deltas = vec![
            Ok(ChatDelta {
                reasoning_content: Some("think".into()),
                ..Default::default()
            }),
            Ok(ChatDelta {
                content: Some("hi".into()),
                ..Default::default()
            }),
            Ok(ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{\"a\":"}
                })]),
                ..Default::default()
            }),
            Ok(ChatDelta {
                tool_calls: Some(vec![json!({
                    "index": 0,
                    "function": {"arguments": "1}"}
                })]),
                ..Default::default()
            }),
            Ok(ChatDelta {
                finish_reason: Some("tool_calls".into()),
                usage: Some(json!({
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                })),
                ..Default::default()
            }),
        ];
        let response = responses_sse_response(
            Box::pin(futures::stream::iter(deltas)),
            "resp_test".into(),
            1,
            json!({"model": "m", "input": "hi"}),
            stats,
            Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            base_log("m", true),
            std::time::Instant::now(),
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&body);
        for event in [
            "event: response.created",
            "event: response.reasoning_summary_text.delta",
            "event: response.output_text.delta",
            "event: response.function_call_arguments.delta",
            "event: response.output_item.done",
            "event: response.completed",
        ] {
            assert!(text.contains(event), "missing {event} in {text}");
        }
        assert!(!text.contains("data: [DONE]"));
        let completed = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .find(|event| event["type"] == "response.completed")
            .unwrap();
        let response = &completed["response"];
        assert_eq!(response["status"], "completed");
        assert_eq!(response["output"].as_array().unwrap().len(), 3);
        assert_eq!(response["output"][0]["type"], "reasoning");
        assert_eq!(response["output"][1]["type"], "message");
        assert_eq!(response["output"][2]["type"], "function_call");
        assert_eq!(response["output"][2]["arguments"], "{\"a\":1}");
        assert_eq!(response["usage"]["total_tokens"], 5);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn provider_limit_requires_every_enabled_account_to_be_attempted() {
        let dir = std::env::temp_dir().join(format!(
            "apip-coverage-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut base = routing_state(&dir);
        let provider: Arc<dyn Provider> = Arc::new(FakeProvider);
        base.providers = vec![provider.clone()];
        let state = Arc::new(base);

        let mut cooling = Account::new("fake", "cooling", "good");
        cooling.cooldown_until = Some(gateway_core::now_ms() + 60_000);
        let bad1 = Account::new("fake", "bad1", "bad");
        let bad2 = Account::new("fake", "bad2", "bad");
        {
            let mut store = state.store.write().unwrap();
            store.data.accounts.push(cooling);
            store.data.accounts.push(bad1.clone());
            store.data.accounts.push(bad2.clone());
        }

        // The cooling account is enabled but was not attempted; a limit from
        // the available accounts must not cover it.
        let attempted = vec![bad1.clone(), bad2.clone()];
        let result = open_stream(
            &state,
            provider.clone(),
            attempted,
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_err());
        assert!(state.model_limits.lock().await.is_empty());

        // Disable the cooling account: now the same attempt covers every
        // enabled account, so the provider-wide limit is justified.
        let cooling_id = state.store.read().unwrap().data.accounts[0].id.clone();
        state
            .store
            .write()
            .unwrap()
            .data
            .accounts
            .iter_mut()
            .find(|a| a.id == cooling_id)
            .unwrap()
            .enabled = false;
        let result = open_stream(
            &state,
            provider,
            vec![bad1, bad2],
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_err());
        assert!(state
            .model_limits
            .lock()
            .await
            .contains_key(&limit_key("fake", "m")));
        let _ = std::fs::remove_dir_all(dir);
    }
    struct RegionCatalogProvider;

    #[async_trait::async_trait]
    impl Provider for RegionCatalogProvider {
        fn id(&self) -> &'static str {
            "fake"
        }
        fn name(&self) -> &'static str {
            "Region Catalog"
        }
        fn default_base_url(&self) -> &'static str {
            "http://localhost"
        }
        fn fallback_models(&self) -> Vec<RemoteModel> {
            Vec::new()
        }
        async fn models(
            &self,
            _client: &reqwest::Client,
            account: &gateway_core::AccountView<'_>,
        ) -> Result<Vec<RemoteModel>, ProviderError> {
            if account.region == Some("cn") {
                Ok(vec![
                    RemoteModel::simple("kimi-k3.1-pro"),
                    RemoteModel::simple("glm-5.3"),
                ])
            } else {
                Ok(vec![RemoteModel::simple("glm-5.3")])
            }
        }
        async fn chat(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
            _request: &Value,
            _upstream_model: &str,
        ) -> Result<gateway_core::ChatStream, ProviderError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        async fn checkin(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<gateway_core::CheckinOutcome, ProviderError> {
            Ok(gateway_core::CheckinOutcome {
                status: "skipped".into(),
                message: "test".into(),
                reward: None,
            })
        }
    }

    #[tokio::test]
    async fn per_account_catalogs_drive_model_scope_and_routing() {
        let dir = std::env::temp_dir().join(format!(
            "apip-scope-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut base = routing_state(&dir);
        let provider: Arc<dyn Provider> = Arc::new(RegionCatalogProvider);
        base.providers = vec![provider];
        let mut cn = Account::new("fake", "CN", "cn-cred");
        cn.region = Some("cn".into());
        let cn_id = cn.id.clone();
        let mut global = Account::new("fake", "Global", "global-cred");
        global.region = Some("global".into());
        let global_id = global.id.clone();
        {
            let mut store = base.store.write().unwrap();
            store.data.accounts.push(cn);
            store.data.accounts.push(global);
        }
        let state = Arc::new(base);

        let registry = refresh_registry(&state).await;
        let (_, kimi) = registry.resolve("Kimi-K3.1-Pro").unwrap();
        let kimi_scope = kimi[0].accounts.clone();
        assert_eq!(kimi_scope, vec![cn_id.clone()]);
        let (_, glm) = registry.resolve("GLM-5.3").unwrap();
        assert_eq!(glm[0].accounts.len(), 2);
        assert!(glm[0].accounts.contains(&cn_id));
        assert!(glm[0].accounts.contains(&global_id));

        // Routing with the model scope only considers the CN account.
        let candidates =
            ordered_candidates_for(&state, "fake", "kimi-k3.1-pro", &kimi_scope).await;
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].id, cn_id);

        // A runtime plan gate is remembered per account + model.
        record_account_model_denial(
            &state.account_model_limits,
            "fake",
            &cn_id,
            "kimi-k3.1-pro",
            &ProviderError::BadRequest("该模型当前不可用或需要订阅".into()),
        )
        .await;
        let candidates =
            ordered_candidates_for(&state, "fake", "kimi-k3.1-pro", &[cn_id]).await;
        assert!(candidates.is_empty());
        // Same account can still serve another model.
        let candidates =
            ordered_candidates_for(&state, "fake", "glm-5.3", &[global_id]).await;
        assert_eq!(candidates.len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn plan_gate_records_account_model_denial() {
        let dir = std::env::temp_dir().join(format!(
            "apip-account-denial-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut base = routing_state(&dir);
        let provider: Arc<dyn Provider> = Arc::new(FakeProvider);
        base.providers = vec![provider.clone()];
        let state = Arc::new(base);
        let plan = Account::new("fake", "plan", "plan");
        let plan_id = plan.id.clone();
        let good = Account::new("fake", "good", "good");
        let result = open_stream(
            &state,
            provider,
            vec![plan, good],
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_ok());
        assert!(state
            .account_model_limits
            .lock()
            .await
            .contains_key(&account_limit_key("fake", &plan_id, "m")));
        assert!(state.model_limits.lock().await.is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[derive(Default)]
    struct RefreshProvider {
        refreshes: std::sync::atomic::AtomicUsize,
    }

    impl RefreshProvider {
        fn calls(&self) -> usize {
            self.refreshes.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl Provider for RefreshProvider {
        fn id(&self) -> &'static str {
            "fake"
        }
        fn name(&self) -> &'static str {
            "Fake"
        }
        fn default_base_url(&self) -> &'static str {
            "http://localhost"
        }
        fn fallback_models(&self) -> Vec<RemoteModel> {
            Vec::new()
        }
        fn credential_needs_refresh(&self, account: &gateway_core::AccountView<'_>) -> bool {
            account.credential == "due"
        }
        async fn refresh_credential(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<Option<gateway_core::RefreshedCredential>, ProviderError> {
            self.refreshes
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Some(gateway_core::RefreshedCredential {
                credential: "fresh".into(),
                refresh_token: Some("rt2".into()),
                expires_at: Some(gateway_core::now_ms() + 86_400_000),
            }))
        }
        async fn models(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<Vec<RemoteModel>, ProviderError> {
            Ok(Vec::new())
        }
        async fn chat(
            &self,
            _client: &reqwest::Client,
            account: &gateway_core::AccountView<'_>,
            _request: &Value,
            _upstream_model: &str,
        ) -> Result<gateway_core::ChatStream, ProviderError> {
            if account.credential == "fresh" {
                Ok(Box::pin(futures::stream::empty()))
            } else {
                Err(ProviderError::Auth("token expired".into()))
            }
        }
        async fn checkin(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<gateway_core::CheckinOutcome, ProviderError> {
            Ok(gateway_core::CheckinOutcome {
                status: "skipped".into(),
                message: "test".into(),
                reward: None,
            })
        }
    }

    #[tokio::test]
    async fn auth_failure_refreshes_token_and_retries_once() {
        let dir = std::env::temp_dir().join(format!(
            "apip-refresh-auth-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let provider_impl = Arc::new(RefreshProvider::default());
        let provider: Arc<dyn Provider> = provider_impl.clone();
        let mut base = routing_state(&dir);
        base.providers = vec![provider.clone()];
        let state = Arc::new(base);
        let mut account = Account::new("fake", "acc", "stale");
        account.refresh_token = Some("rt1".into());
        let account_id = account.id.clone();
        state
            .store
            .write()
            .unwrap()
            .data
            .accounts
            .push(account.clone());

        let result = open_stream(
            &state,
            provider.clone(),
            vec![account],
            &serde_json::json!({}),
            "m",
        )
        .await;
        assert!(result.is_ok());
        assert_eq!(provider_impl.calls(), 1);
        {
            let store = state.store.read().unwrap();
            let stored = store.account(&account_id).unwrap();
            assert_eq!(stored.credential, "fresh");
            assert_eq!(stored.refresh_token.as_deref(), Some("rt2"));
        }
        let saved = std::fs::read_to_string(dir.join("data.json")).unwrap();
        assert!(saved.contains("\"fresh\""));
        assert!(saved.contains("\"rt2\""));

        // A second request that raced with the refresh reuses the new token
        // instead of rotating the refresh token again.
        let current = refresh_account(&state, &provider, &account_id, Some("stale"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(current.credential, "fresh");
        assert_eq!(provider_impl.calls(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn proactive_refresh_persists_rotated_credentials() {
        let dir = std::env::temp_dir().join(format!(
            "apip-refresh-proactive-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let provider_impl = Arc::new(RefreshProvider::default());
        let provider: Arc<dyn Provider> = provider_impl.clone();
        let mut base = routing_state(&dir);
        base.providers = vec![provider.clone()];
        let state = Arc::new(base);
        let mut account = Account::new("fake", "acc", "due");
        account.refresh_token = Some("rt1".into());
        let account_id = account.id.clone();
        state
            .store
            .write()
            .unwrap()
            .data
            .accounts
            .push(account);

        let updated = refresh_account(&state, &provider, &account_id, None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(updated.credential, "fresh");
        assert_eq!(updated.refresh_token.as_deref(), Some("rt2"));
        assert_eq!(provider_impl.calls(), 1);

        // Already fresh: the next scheduler pass is a no-op.
        assert!(refresh_account(&state, &provider, &account_id, None)
            .await
            .unwrap()
            .is_none());
        assert_eq!(provider_impl.calls(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    struct RejectingProvider {
        calls: std::sync::atomic::AtomicUsize,
        error: fn() -> ProviderError,
    }

    #[async_trait::async_trait]
    impl Provider for RejectingProvider {
        fn id(&self) -> &'static str {
            "fake"
        }
        fn name(&self) -> &'static str {
            "Fake"
        }
        fn default_base_url(&self) -> &'static str {
            "http://localhost"
        }
        fn fallback_models(&self) -> Vec<RemoteModel> {
            Vec::new()
        }
        fn credential_needs_refresh(&self, _account: &gateway_core::AccountView<'_>) -> bool {
            true
        }
        async fn refresh_credential(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<Option<gateway_core::RefreshedCredential>, ProviderError> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err((self.error)())
        }
        async fn models(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<Vec<RemoteModel>, ProviderError> {
            Ok(Vec::new())
        }
        async fn chat(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
            _request: &Value,
            _upstream_model: &str,
        ) -> Result<gateway_core::ChatStream, ProviderError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        async fn checkin(
            &self,
            _client: &reqwest::Client,
            _account: &gateway_core::AccountView<'_>,
        ) -> Result<gateway_core::CheckinOutcome, ProviderError> {
            Ok(gateway_core::CheckinOutcome {
                status: "skipped".into(),
                message: "test".into(),
                reward: None,
            })
        }
    }

    #[tokio::test]
    async fn rejected_or_uncertain_refresh_is_not_replayed() {
        for (make_error, expected_auth) in [
            (
                (|| ProviderError::Auth("12153 refresh token revoked".into()))
                    as fn() -> ProviderError,
                true,
            ),
            (
                (|| ProviderError::RefreshUncertain("timeout after send".into()))
                    as fn() -> ProviderError,
                false,
            ),
        ] {
            let dir = std::env::temp_dir().join(format!(
                "apip-refresh-block-test-{}-{}",
                std::process::id(),
                gateway_core::now_ms()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let provider_impl = Arc::new(RejectingProvider {
                calls: std::sync::atomic::AtomicUsize::new(0),
                error: make_error,
            });
            let provider: Arc<dyn Provider> = provider_impl.clone();
            let mut base = routing_state(&dir);
            base.providers = vec![provider.clone()];
            let state = Arc::new(base);
            let mut account = Account::new("fake", "acc", "old-access");
            account.refresh_token = Some("old-refresh".into());
            let account_id = account.id.clone();
            state
                .store
                .write()
                .unwrap()
                .data
                .accounts
                .push(account);

            let err = refresh_account(&state, &provider, &account_id, None)
                .await
                .unwrap_err();
            assert_eq!(matches!(err, ProviderError::Auth(_)), expected_auth);
            assert_eq!(provider_impl.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            {
                let store = state.store.read().unwrap();
                let stored = store.account(&account_id).unwrap();
                assert!(stored.refresh_rejected_at.is_some());
                assert!(stored
                    .last_error
                    .as_deref()
                    .unwrap_or("")
                    .contains("重新授权"));
            }
            // A dead/unknown one-shot refresh token must never be replayed by
            // later scheduler or request-path passes.
            assert!(refresh_account(&state, &provider, &account_id, None)
                .await
                .unwrap()
                .is_none());
            assert!(refresh_account(&state, &provider, &account_id, Some("old-access"))
                .await
                .unwrap()
                .is_none());
            assert_eq!(provider_impl.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

            // Re-login clears the block and restores auto-refresh.
            {
                let mut store = state.store.write().unwrap();
                let stored = store
                    .data
                    .accounts
                    .iter_mut()
                    .find(|a| a.id == account_id)
                    .unwrap();
                stored.refresh_rejected_at = None;
                stored.credential = "new-access".into();
                store.save().unwrap();
            }
            assert!(refresh_account(&state, &provider, &account_id, None)
                .await
                .is_err());
            assert_eq!(provider_impl.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[tokio::test]
    async fn adopts_credentials_rotated_by_another_writer() {
        let dir = std::env::temp_dir().join(format!(
            "apip-refresh-adopt-test-{}-{}",
            std::process::id(),
            gateway_core::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let provider_impl = Arc::new(RefreshProvider::default());
        let provider: Arc<dyn Provider> = provider_impl.clone();
        let mut base = routing_state(&dir);
        base.providers = vec![provider.clone()];
        let state = Arc::new(base);
        let mut account = Account::new("fake", "acc", "due");
        account.refresh_token = Some("rt-old".into());
        let account_id = account.id.clone();
        state
            .store
            .write()
            .unwrap()
            .data
            .accounts
            .push(account.clone());

        // Simulate another process rotating the credentials in data.json.
        let mut disk = state.store.read().unwrap().data.clone();
        let entry = disk
            .accounts
            .iter_mut()
            .find(|a| a.id == account_id)
            .unwrap();
        entry.credential = "disk-access".into();
        entry.refresh_token = Some("disk-rt".into());
        entry.expires_at = Some(gateway_core::now_ms() + 86_400_000);
        std::fs::write(
            dir.join("data.json"),
            serde_json::to_vec_pretty(&disk).unwrap(),
        )
        .unwrap();

        let adopted = refresh_account(&state, &provider, &account_id, Some("due"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(adopted.credential, "disk-access");
        assert_eq!(adopted.refresh_token.as_deref(), Some("disk-rt"));
        assert_eq!(provider_impl.calls(), 0);
        let _ = std::fs::remove_dir_all(dir);
    }

}
