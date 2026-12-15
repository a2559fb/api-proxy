//! OpenAI Responses API translation helpers.
//!
//! The gateway's providers speak Chat Completions internally. Requests made
//! with the Responses wire format are normalized into a Chat Completions
//! request, routed through the same account pool/model registry, and the
//! resulting stream is translated back into Responses objects and SSE events.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Map, Value};

/// Tool names declared with `type: "custom"` in the Responses request. The
/// gateway exposes them as single-string-argument function tools upstream, then
/// translates the call back to a `custom_tool_call` output item.
pub fn custom_tool_names(request: &Value) -> HashSet<String> {
    request
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter(|tool| tool.get("type").and_then(Value::as_str) == Some("custom"))
                .filter_map(|tool| tool.get("name").and_then(Value::as_str))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn text_of_parts(parts: &[Value]) -> String {
    parts
        .iter()
        .filter_map(|part| {
            part.as_str()
                .or_else(|| part.get("text").and_then(Value::as_str))
                .or_else(|| part.get("refusal").and_then(Value::as_str))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn instructions_text(value: &Value) -> Option<String> {
    match value {
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Array(parts) => {
            let text = text_of_parts(parts);
            if text.trim().is_empty() {
                None
            } else {
                Some(text)
            }
        }
        _ => None,
    }
}

fn image_part(part: &Value) -> Option<Value> {
    let raw = part.get("image_url")?;
    let (url, detail) = match raw {
        Value::String(url) => (url.clone(), part.get("detail").and_then(Value::as_str)),
        Value::Object(obj) => (
            obj.get("url").and_then(Value::as_str)?.to_string(),
            obj.get("detail")
                .and_then(Value::as_str)
                .or_else(|| part.get("detail").and_then(Value::as_str)),
        ),
        _ => return None,
    };
    let mut image = Map::new();
    image.insert("url".into(), Value::String(url));
    if let Some(detail) = detail {
        image.insert("detail".into(), Value::String(detail.to_string()));
    }
    Some(json!({"type": "image_url", "image_url": Value::Object(image)}))
}

/// Convert a Responses `content` value (string or content parts) into a Chat
/// Completions `content` value (string when text-only, parts when images are
/// present).
fn content_to_chat(content: &Value) -> Value {
    match content {
        Value::String(s) => Value::String(s.clone()),
        Value::Array(parts) => {
            let mut has_image = false;
            let mut chat_parts = Vec::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    chat_parts.push(json!({"type": "text", "text": text}));
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "input_image" | "image_url" => {
                        if let Some(image) = image_part(part) {
                            has_image = true;
                            chat_parts.push(image);
                        }
                    }
                    "input_text" | "output_text" | "text" | "summary_text" => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            chat_parts.push(json!({"type": "text", "text": text}));
                        }
                    }
                    "refusal" => {
                        if let Some(text) = part.get("refusal").and_then(Value::as_str) {
                            chat_parts.push(json!({"type": "text", "text": text}));
                        }
                    }
                    _ => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            chat_parts.push(json!({"type": "text", "text": text}));
                        }
                    }
                }
            }
            if has_image {
                Value::Array(chat_parts)
            } else {
                let text = chat_parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n");
                Value::String(text)
            }
        }
        Value::Null => Value::String(String::new()),
        other => Value::String(other.to_string()),
    }
}

fn output_string(output: &Value) -> String {
    match output {
        Value::String(s) => s.clone(),
        Value::Array(_) => {
            let converted = content_to_chat(output);
            match converted {
                Value::String(s) => s,
                other => other.to_string(),
            }
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn call_id(value: &Value) -> String {
    ["call_id", "id"]
        .iter()
        .find_map(|key| value.get(*key).and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(new_call_id)
}

fn tool_arguments(value: &Value) -> String {
    match value.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn push_assistant_tool_call(messages: &mut Vec<Value>, call_id: &str, name: &str, arguments: &str) {
    let call = json!({
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    });
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("assistant") {
            if !last.get("tool_calls").map(Value::is_array).unwrap_or(false) {
                last["tool_calls"] = json!([]);
                if last.get("content").is_none() {
                    last["content"] = Value::Null;
                }
            }
            if let Some(calls) = last.get_mut("tool_calls").and_then(Value::as_array_mut) {
                calls.push(call);
                return;
            }
        }
    }
    messages.push(json!({
        "role": "assistant",
        "content": Value::Null,
        "tool_calls": [call],
    }));
}

fn push_tool_output(
    messages: &mut Vec<Value>,
    call_id: &str,
    output: &Value,
    names: &HashMap<String, String>,
) {
    let mut tool = Map::new();
    tool.insert("role".into(), Value::String("tool".into()));
    tool.insert("tool_call_id".into(), Value::String(call_id.to_string()));
    tool.insert("content".into(), Value::String(output_string(output)));
    if let Some(name) = names.get(call_id) {
        tool.insert("name".into(), Value::String(name.clone()));
    }
    messages.push(Value::Object(tool));
}

fn convert_tools(request: &Value) -> Vec<Value> {
    let Some(tools) = request.get("tools").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for tool in tools {
        match tool.get("type").and_then(Value::as_str) {
            Some("function") => {
                // Also accept a Chat Completions-style nested function object.
                if let Some(function) = tool.get("function") {
                    out.push(json!({"type": "function", "function": function}));
                    continue;
                }
                let Some(name) = tool.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let mut function = Map::new();
                function.insert("name".into(), Value::String(name.to_string()));
                if let Some(description) = tool.get("description").and_then(Value::as_str) {
                    function.insert("description".into(), Value::String(description.to_string()));
                }
                if let Some(parameters) = tool.get("parameters") {
                    if !parameters.is_null() {
                        function.insert("parameters".into(), parameters.clone());
                    }
                }
                if let Some(strict) = tool.get("strict").and_then(Value::as_bool) {
                    function.insert("strict".into(), Value::Bool(strict));
                }
                out.push(json!({"type": "function", "function": Value::Object(function)}));
            }
            Some("custom") => {
                let Some(name) = tool.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let description = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("The full input for this tool");
                let parameters = json!({
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": description,
                        }
                    },
                    "required": ["input"],
                    "additionalProperties": false,
                });
                out.push(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters,
                    }
                }));
            }
            // Built-in hosted tools (web_search, file_search, computer_use...) are
            // not executable by the upstream providers; ignore them instead of
            // sending an unknown tool type upstream.
            _ => {}
        }
    }
    out
}

fn convert_tool_choice(request: &Value) -> Option<Value> {
    let choice = request.get("tool_choice")?;
    match choice {
        Value::String(s) => Some(Value::String(s.clone())),
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "function" | "custom" => {
                    if let Some(function) = obj.get("function") {
                        return Some(json!({"type": "function", "function": function}));
                    }
                    let name = obj.get("name").and_then(Value::as_str)?;
                    Some(json!({
                        "type": "function",
                        "function": {"name": name}
                    }))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn convert_text_format(request: &Value) -> Option<Value> {
    let format = request.pointer("/text/format")?;
    match format.get("type").and_then(Value::as_str) {
        Some("json_object") => Some(json!({"type": "json_object"})),
        Some("json_schema") => {
            let name = format
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("response");
            let mut json_schema = Map::new();
            json_schema.insert("name".into(), Value::String(name.to_string()));
            if let Some(schema) = format.get("schema") {
                json_schema.insert("schema".into(), schema.clone());
            }
            if let Some(strict) = format.get("strict").and_then(Value::as_bool) {
                json_schema.insert("strict".into(), Value::Bool(strict));
            }
            Some(json!({
                "type": "json_schema",
                "json_schema": Value::Object(json_schema),
            }))
        }
        _ => None,
    }
}

/// Normalize an OpenAI Responses request into a Chat Completions request.
pub fn request_to_chat(body: &Value) -> Result<Value, String> {
    if body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
        .is_some()
    {
        return Err(
            "当前网关不保存响应历史，不支持 previous_response_id；请在 input 中提供完整上下文"
                .into(),
        );
    }

    let mut messages: Vec<Value> = Vec::new();
    if let Some(instructions) = body.get("instructions").and_then(instructions_text) {
        messages.push(json!({"role": "system", "content": instructions}));
    }

    let input = body
        .get("input")
        .ok_or_else(|| "缺少 input 字段".to_string())?;
    let mut call_names: HashMap<String, String> = HashMap::new();
    match input {
        Value::String(text) => {
            if !text.is_empty() {
                messages.push(json!({"role": "user", "content": text}));
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err("input 不能为空".into());
            }
            for item in items {
                if let Some(text) = item.as_str() {
                    if !text.is_empty() {
                        messages.push(json!({"role": "user", "content": text}));
                    }
                    continue;
                }
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let kind = obj.get("type").and_then(Value::as_str);
                match kind {
                    Some("function_call") => {
                        let id = call_id(item);
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = tool_arguments(item);
                        if !name.is_empty() {
                            call_names.insert(id.clone(), name.clone());
                        }
                        push_assistant_tool_call(&mut messages, &id, &name, &arguments);
                    }
                    Some("custom_tool_call") => {
                        let id = call_id(item);
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let input = item.get("input").map(output_string).unwrap_or_default();
                        if !name.is_empty() {
                            call_names.insert(id.clone(), name.clone());
                        }
                        let arguments = json!({"input": input}).to_string();
                        push_assistant_tool_call(&mut messages, &id, &name, &arguments);
                    }
                    Some("function_call_output") | Some("custom_tool_call_output") => {
                        let id = call_id(item);
                        let output = item.get("output").unwrap_or(&Value::Null);
                        push_tool_output(&mut messages, &id, output, &call_names);
                    }
                    Some("reasoning") => {
                        // Reasoning items from previous turns are opaque to the
                        // upstream providers; they are not part of chat history.
                    }
                    Some("item_reference") => {}
                    Some(_) | None => {
                        let Some(role) = obj.get("role").and_then(Value::as_str) else {
                            continue;
                        };
                        let content = obj.get("content").unwrap_or(&Value::Null);
                        let converted = content_to_chat(content);
                        let empty = match &converted {
                            Value::String(s) => s.is_empty(),
                            Value::Array(parts) => parts.is_empty(),
                            _ => false,
                        };
                        if empty {
                            continue;
                        }
                        messages.push(json!({
                            "role": role,
                            "content": converted,
                        }));
                    }
                }
            }
        }
        Value::Object(_) => {
            // A single input item is accepted by the Responses API as well.
            let Some(role) = input.get("role").and_then(Value::as_str) else {
                return Err("input 不能为空".into());
            };
            let converted = content_to_chat(input.get("content").unwrap_or(&Value::Null));
            messages.push(json!({"role": role, "content": converted}));
        }
        _ => return Err("input 必须是字符串或数组".into()),
    }

    if messages.is_empty() {
        return Err("input 不能为空".into());
    }

    let mut out = Map::new();
    if let Some(model) = body.get("model") {
        out.insert("model".into(), model.clone());
    }
    out.insert("messages".into(), Value::Array(messages));

    for key in [
        "stream",
        "temperature",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "stop",
        "parallel_tool_calls",
        "user",
        "prompt_cache_key",
    ] {
        if let Some(value) = body.get(key) {
            if !value.is_null() {
                out.insert(key.into(), value.clone());
            }
        }
    }
    if let Some(max_tokens) = body.get("max_output_tokens") {
        if !max_tokens.is_null() {
            out.insert("max_tokens".into(), max_tokens.clone());
        }
    }
    if let Some(effort) = body.pointer("/reasoning/effort").and_then(Value::as_str) {
        out.insert("reasoning_effort".into(), Value::String(effort.to_string()));
    }
    if let Some(format) = convert_text_format(body) {
        out.insert("response_format".into(), format);
    }

    let tools = convert_tools(body);
    if !tools.is_empty() {
        out.insert("tools".into(), Value::Array(tools));
        if let Some(choice) = convert_tool_choice(body) {
            out.insert("tool_choice".into(), choice);
        }
    }
    Ok(Value::Object(out))
}

pub fn new_response_id() -> String {
    format!("resp_{}", uuid::Uuid::new_v4().simple())
}

pub fn new_item_id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

pub fn new_call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple())
}

/// Extract the freeform string input from a custom tool call's JSON arguments.
pub fn custom_tool_input(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|value| {
            value
                .get("input")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| arguments.to_string())
}

pub fn reasoning_output_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": id,
        "type": "reasoning",
        "status": status,
        "summary": [{"type": "summary_text", "text": text}],
    })
}

pub fn message_output_item(id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": id,
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [{
            "type": "output_text",
            "text": text,
            "annotations": [],
        }],
    })
}

pub fn function_call_output_item(
    id: &str,
    call_id: &str,
    name: &str,
    arguments: &str,
    status: &str,
) -> Value {
    json!({
        "id": id,
        "type": "function_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    })
}

pub fn custom_tool_call_output_item(
    id: &str,
    call_id: &str,
    name: &str,
    input: &str,
    status: &str,
) -> Value {
    json!({
        "id": id,
        "type": "custom_tool_call",
        "status": status,
        "call_id": call_id,
        "name": name,
        "input": input,
    })
}

/// Convert Chat Completions usage into Responses usage.
pub fn convert_usage(usage: &Value) -> Value {
    let input = usage
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .or_else(|| usage.get("input_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    let output = usage
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .or_else(|| usage.get("output_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    let total = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .unwrap_or(input + output);
    let cached = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .or_else(|| usage.get("cached_tokens").and_then(Value::as_u64))
        .unwrap_or(0);
    let reasoning = usage
        .pointer("/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    json!({
        "input_tokens": input,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": total,
    })
}

pub fn zero_usage() -> Value {
    convert_usage(&json!({
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }))
}

/// Build the top-level Responses API object, echoing request settings.
#[allow(clippy::too_many_arguments)]
pub fn response_object(
    id: &str,
    created_at: i64,
    request: &Value,
    status: &str,
    output: Vec<Value>,
    usage: Option<&Value>,
    incomplete_details: Option<&Value>,
    error: Option<&Value>,
) -> Value {
    let bool_or =
        |key: &str, default: bool| request.get(key).and_then(Value::as_bool).unwrap_or(default);
    let metadata = match request.get("metadata") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        _ => json!({}),
    };
    json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error.cloned().unwrap_or(Value::Null),
        "incomplete_details": incomplete_details.cloned().unwrap_or(Value::Null),
        "instructions": request.get("instructions").cloned().unwrap_or(Value::Null),
        "max_output_tokens": request.get("max_output_tokens").cloned().unwrap_or(Value::Null),
        "model": request.get("model").cloned().unwrap_or(Value::Null),
        "output": output,
        "parallel_tool_calls": bool_or("parallel_tool_calls", true),
        "previous_response_id": request.get("previous_response_id").cloned().unwrap_or(Value::Null),
        "reasoning": request.get("reasoning").cloned().unwrap_or_else(|| json!({"effort": null, "summary": null})),
        "store": bool_or("store", false),
        "temperature": request.get("temperature").cloned().unwrap_or(Value::Null),
        "text": request.get("text").cloned().unwrap_or_else(|| json!({"format": {"type": "text"}})),
        "tool_choice": request.get("tool_choice").cloned().unwrap_or_else(|| json!("auto")),
        "tools": request.get("tools").cloned().unwrap_or_else(|| json!([])),
        "top_p": request.get("top_p").cloned().unwrap_or(Value::Null),
        "truncation": request.get("truncation").cloned().unwrap_or_else(|| json!("disabled")),
        "usage": usage.map(convert_usage),
        "user": request.get("user").cloned().unwrap_or(Value::Null),
        "metadata": metadata,
    })
}

/// Build Responses output items from aggregated Chat Completions content.
pub fn output_items_from_chat(
    request: &Value,
    content: &str,
    reasoning: &str,
    tool_calls: Option<&[Value]>,
) -> Vec<Value> {
    let custom_tools = custom_tool_names(request);
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(reasoning_output_item(
            &new_item_id("rs"),
            reasoning,
            "completed",
        ));
    }
    if !content.is_empty() {
        output.push(message_output_item(
            &new_item_id("msg"),
            content,
            "completed",
        ));
    }
    if let Some(calls) = tool_calls {
        for call in calls {
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(new_call_id);
            let name = call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            let arguments = call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or("");
            if custom_tools.contains(name) {
                output.push(custom_tool_call_output_item(
                    &new_item_id("ctc"),
                    &id,
                    name,
                    &custom_tool_input(arguments),
                    "completed",
                ));
            } else {
                output.push(function_call_output_item(
                    &new_item_id("fc"),
                    &id,
                    name,
                    arguments,
                    "completed",
                ));
            }
        }
    }
    if output.is_empty() {
        output.push(message_output_item(
            &new_item_id("msg"),
            content,
            "completed",
        ));
    }
    output
}

/// Serialize one Responses SSE event. Each event carries `type` and
/// `sequence_number` in its JSON payload, plus an `event:` line.
pub fn sse_event(event_type: &str, sequence_number: u64, mut data: Value) -> String {
    if let Some(obj) = data.as_object_mut() {
        obj.insert("type".into(), Value::String(event_type.to_string()));
        obj.insert("sequence_number".into(), json!(sequence_number));
    }
    format!(
        "event: {event_type}\ndata: {}\n\n",
        serde_json::to_string(&data).unwrap_or_else(|_| "{}".into())
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_string_input_and_generation_settings() {
        let request = json!({
            "model": "DeepSeek-V4.1-Flash",
            "instructions": "be brief",
            "input": "hello",
            "max_output_tokens": 512,
            "reasoning": {"effort": "high"},
            "text": {"format": {"type": "json_object"}},
            "temperature": 0.3,
            "stream": true,
        });
        let chat = request_to_chat(&request).unwrap();
        assert_eq!(chat["model"], "DeepSeek-V4.1-Flash");
        assert_eq!(chat["messages"][0]["role"], "system");
        assert_eq!(chat["messages"][0]["content"], "be brief");
        assert_eq!(chat["messages"][1]["role"], "user");
        assert_eq!(chat["messages"][1]["content"], "hello");
        assert_eq!(chat["max_tokens"], 512);
        assert_eq!(chat["reasoning_effort"], "high");
        assert_eq!(chat["response_format"]["type"], "json_object");
        assert_eq!(chat["temperature"], 0.3);
        assert_eq!(chat["stream"], true);
    }

    #[test]
    fn converts_input_items_tools_and_tool_roundtrip() {
        let request = json!({
            "model": "m",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "hi"},
                        {"type": "input_image", "image_url": "https://x/y.png", "detail": "low"}
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "weather",
                    "arguments": "{\"city\":\"SZ\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "sunny"
                }
            ],
            "tools": [{
                "type": "function",
                "name": "weather",
                "description": "get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": {"type": "function", "name": "weather"}
        });
        let chat = request_to_chat(&request).unwrap();
        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["content"][0]["type"], "text");
        assert_eq!(messages[0]["content"][1]["type"], "image_url");
        assert_eq!(
            messages[0]["content"][1]["image_url"]["url"],
            "https://x/y.png"
        );
        assert_eq!(messages[0]["content"][1]["image_url"]["detail"], "low");
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[1]["content"], Value::Null);
        assert_eq!(messages[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(messages[1]["tool_calls"][0]["function"]["name"], "weather");
        assert_eq!(messages[2]["role"], "tool");
        assert_eq!(messages[2]["tool_call_id"], "call_1");
        assert_eq!(messages[2]["name"], "weather");
        assert_eq!(messages[2]["content"], "sunny");

        assert_eq!(chat["tools"][0]["type"], "function");
        assert_eq!(chat["tools"][0]["function"]["name"], "weather");
        assert_eq!(chat["tools"][0]["function"]["parameters"]["type"], "object");
        assert_eq!(chat["tool_choice"]["type"], "function");
        assert_eq!(chat["tool_choice"]["function"]["name"], "weather");
    }

    #[test]
    fn converts_custom_tool_and_output() {
        let request = json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "patch it"},
                {"type": "custom_tool_call", "call_id": "call_9", "name": "apply_patch", "input": "*** Begin Patch"}
            ],
            "tools": [{"type": "custom", "name": "apply_patch", "description": "patch files"}]
        });
        let chat = request_to_chat(&request).unwrap();
        let call = &chat["messages"][1]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "apply_patch");
        assert_eq!(
            custom_tool_input(call["function"]["arguments"].as_str().unwrap()),
            "*** Begin Patch"
        );
        assert_eq!(chat["tools"][0]["type"], "function");
        assert_eq!(
            chat["tools"][0]["function"]["parameters"]["required"][0],
            "input"
        );

        let items = output_items_from_chat(
            &request,
            "",
            "",
            Some(&[json!({
                "id": "call_9",
                "type": "function",
                "function": {"name": "apply_patch", "arguments": "{\"input\":\"*** Begin Patch\"}"}
            })]),
        );
        assert_eq!(items[0]["type"], "custom_tool_call");
        assert_eq!(items[0]["input"], "*** Begin Patch");
    }

    #[test]
    fn rejects_previous_response_id_and_empty_input() {
        assert!(request_to_chat(&json!({
            "model": "m",
            "previous_response_id": "resp_1",
            "input": "hi"
        }))
        .is_err());
        assert!(request_to_chat(&json!({"model": "m", "input": []})).is_err());
        assert!(request_to_chat(&json!({"model": "m"})).is_err());
    }

    #[test]
    fn converts_usage_and_builds_response_object() {
        let usage = json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 2}
        });
        let converted = convert_usage(&usage);
        assert_eq!(converted["input_tokens"], 10);
        assert_eq!(converted["output_tokens"], 5);
        assert_eq!(converted["total_tokens"], 15);
        assert_eq!(converted["input_tokens_details"]["cached_tokens"], 3);
        assert_eq!(converted["output_tokens_details"]["reasoning_tokens"], 2);

        let request = json!({
            "model": "m",
            "input": "hi",
            "instructions": "sys",
            "store": false
        });
        let output = output_items_from_chat(&request, "hello", "thinking", None);
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[0]["summary"][0]["text"], "thinking");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["content"][0]["text"], "hello");

        let resp = response_object(
            "resp_1",
            123,
            &request,
            "completed",
            output,
            Some(&usage),
            None,
            None,
        );
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["status"], "completed");
        assert_eq!(resp["usage"]["total_tokens"], 15);
        assert_eq!(resp["instructions"], "sys");
        assert_eq!(resp["store"], false);
    }

    #[test]
    fn formats_sse_event_with_type_and_sequence() {
        let line = sse_event("response.created", 0, json!({"response": {"id": "resp_1"}}));
        assert!(line.starts_with("event: response.created\ndata: "));
        let data: Value =
            serde_json::from_str(line.lines().nth(1).unwrap().trim_start_matches("data: "))
                .unwrap();
        assert_eq!(data["type"], "response.created");
        assert_eq!(data["sequence_number"], 0);
        assert_eq!(data["response"]["id"], "resp_1");
    }
}
