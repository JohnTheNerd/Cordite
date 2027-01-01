# API compatibility audit

Reviewed 2026-12-29. Cordite offers local inference through a subset of the
Anthropic Messages and OpenAI text APIs. A successful request can still
ignore a setting. Remaining gaps include forced client tool selection, hosted
conversation state, adaptive reasoning budgets and full schema support.

For setup and supported examples see [Serving](SERVING.md). Use the
[diagnostic counters](SERVING.md#diagnosing-a-messages-request) to
distinguish a validation error from a completed turn with no answer.

**December 31 serving update.** Eligible MTP requests now default to
adaptive draft coverage. This is independent of reasoning effort.
A fixed seed can produce a different response when coverage or
concurrency changes. For [Cordite-specific controls](SERVING.md#decode-scheduling)
use the Chat Completions request body or native `sampling_params`.
The SDK inventory below retains its original scope.

## What to check first

| Client assumption | Current behavior | Integration advice |
|---|---|---|
| A turn can end with new system instructions | Messages now keeps text reminders after a user or tool result at their original position. Empty histories and system instructions alone fail with `request_no_turn`. | Preserve roles and order. Send the actual user turn, including any tool results. |
| A successful response has visible text | Thinking and tool output consume the same total allowance as the answer. The entire budget can go to thinking. | Check the stop reason, content block types and `cordite_messages_empty_limit_total`. Use explicit direct mode for tasks that do not need reasoning. |
| A client can require one tool or forbid parallel calls | Forcing ordinary client functions is unsupported. All three APIs support limiting a response to one call. | Check the number of calls and their names before any side effect. Run client functions in the client. |
| Asking for a JSON schema guarantees JSON | Messages, Chat and Responses support a limited JSON grammar. | Validate responses independently. Check the [supported schema subset](SERVING.md#structured-output). |
| A conversation ID or prompt cache is persistent state | The server has no conversation store. Some references fail, others are ignored. | Send full history. Treat prefix caching as an optimization and use the documented isolation settings. |
| A tool-shaped response proves an external search ran | A client function can have the same name. Server lookup requires a supported declaration. | Inspect the result block and error status on Messages. Look for a completed `web_search_call` in Responses. |

## Field inventory

The tables cover **149 field entries** in six generated Python request
types. A field shared by two types counts twice. The base class and
streaming flag are combined where applicable. Header parameters in those
types are included. The linked SDK sources track upstream development
and can change. The lists here record the snapshot used for this review.
They do not enumerate every nested property, platform variation or API
outside these routes.

| Disposition | Entries | Meaning |
|---|---:|---|
| Applied | 28 | The field drives local behavior within documented limits. |
| Partial | 43 | Some variants work or have local semantics. |
| Rejected | 6 | Supplying a non-null value on the normal request path results in an error. |
| Ignored | 72 | No corresponding feature is selected. The rest of the request can still fail validation. |

These counts measure field handling. They are not conformance scores.
The review traced [HTTP routing](../src/server.cpp), [normalization and dispatch](../src/api.cpp),
[template rendering](../src/chat.cpp), [tool validation](../src/tools.cpp),
[JSON constraints](../src/constraints.cpp), [media and search](../src/media.cpp)
and [response events](../src/output.hpp). The [offline observations](#offline-observations)
cover a subset of behaviors. Other entries are source review.

### Anthropic Messages

`POST /v1/messages` · [API reference](https://platform.claude.com/docs/en/api/messages/create) · [SDK type](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/message_create_params.py)

| Handling | Fields |
|---|---|
| Applied | `stop_sequences`, `stream` |
| Partial | `max_tokens`, `messages`, `model`, `output_config`, `system`, `thinking`, `tool_choice`, `tools` |
| Ignored | `cache_control`, `container`, `diagnostics`, `inference_geo`, `metadata`, `service_tier`, `speed`, `user_profile_id`, `workspace_id` |

The model name selects a permitted alias for one checkpoint. The [Messages reference](https://platform.claude.com/docs/en/api/messages/create) permits a zero-token cache warmup and applies the output cap to each model call. Locally the cap must be positive and is shared across passes. A top-level system array is flattened into text. Validating beta flags or model-specific feature availability is outside the local implementation.

### Anthropic token counting

`POST /v1/messages/count_tokens` · [API reference](https://platform.claude.com/docs/en/api/messages/count_tokens) · [SDK type](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/message_count_tokens_params.py)

| Handling | Fields |
|---|---|
| Partial | `messages`, `model`, `output_config`, `system`, `thinking`, `tool_choice`, `tools` |
| Ignored | `cache_control`, `speed`, `user_profile_id`, `workspace_id` |

The count includes the local template and tool definitions. No generation or search runs. Processing an image may require vision encoding. Counts differ from hosted tokenizers.

### Anthropic beta Messages

`POST /v1/messages?beta=true` · [API reference](https://code.claude.com/docs/en/llm-gateway) · [SDK type](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/beta/message_create_params.py)

| Handling | Fields |
|---|---|
| Applied | `stop_sequences`, `stream` |
| Partial | `max_tokens`, `messages`, `model`, `output_config`, `system`, `thinking`, `tool_choice`, `tools` |
| Ignored | `betas`, `billing_policy`, `cache_control`, `compaction`, `container`, `context_management`, `diagnostics`, `fallback_credit_token`, `fallbacks`, `inference_geo`, `mcp_servers`, `metadata`, `resumption`, `server_timeout_minutes`, `service_tier`, `speed`, `thread`, `user_profile_id`, `workspace_id` |

The HTTP parser strips the query string. Version and beta headers do not select a different parser. The SDK metadata, routing and feature flags listed here have no provider-side effect. Do not infer acceptance of a beta feature from a 200 status.

### OpenAI Chat Completions

`POST /v1/chat/completions` · [API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [SDK type](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/completion_create_params.py)

| Handling | Fields |
|---|---|
| Applied | `frequency_penalty`, `max_completion_tokens`, `max_tokens`, `parallel_tool_calls`, `presence_penalty`, `seed`, `stop`, `stream`, `temperature`, `top_p` |
| Partial | `messages`, `model`, `n`, `reasoning_effort`, `response_format`, `stream_options`, `tool_choice`, `tools` |
| Rejected | `logit_bias`, `logprobs`, `web_search_options` |
| Ignored | `audio`, `function_call`, `functions`, `metadata`, `modalities`, `moderation`, `prediction`, `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, `safety_identifier`, `service_tier`, `store`, `top_logprobs`, `user`, `verbosity` |

Only one choice is available. Even an explicit `logprobs: false` fails validation. Omit that key. The legacy function fields do not enable client functions. Use `tools`.

### OpenAI Responses

`POST /v1/responses` · [API reference](https://developers.openai.com/api/reference/resources/responses/methods/create) · [SDK type](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_create_params.py)

| Handling | Fields |
|---|---|
| Applied | `instructions`, `max_output_tokens`, `parallel_tool_calls`, `stream`, `temperature`, `top_p` |
| Partial | `include`, `input`, `max_tool_calls`, `model`, `reasoning`, `text`, `tool_choice`, `tools` |
| Rejected | `previous_response_id` |
| Ignored | `access_programs`, `background`, `background_options`, `context_management`, `conversation`, `image`, `metadata`, `moderation`, `prompt`, `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, `safety_identifier`, `service_tier`, `storage_routing`, `store`, `stream_options`, `top_logprobs`, `truncation`, `user` |

Supply explicit input. A prompt template ID cannot provide missing input. The server applies a positive search ceiling as an eligibility check and performs at most one lookup. It does not generalize the limit to other calls.

### OpenAI legacy Completions

`POST /v1/completions` · [API reference](https://developers.openai.com/api/reference/resources/completions/methods/create) · [SDK type](https://github.com/openai/openai-python/blob/main/src/openai/types/completion_create_params.py)

| Handling | Fields |
|---|---|
| Applied | `frequency_penalty`, `max_tokens`, `presence_penalty`, `seed`, `stop`, `stream`, `temperature`, `top_p` |
| Partial | `model`, `n`, `prompt`, `stream_options` |
| Rejected | `logit_bias`, `logprobs` |
| Ignored | `best_of`, `echo`, `suffix`, `user` |

Send a single text prompt or a flat token array. A batch of strings or token arrays fails. The completion contains only generated text. Infill and candidate ranking are absent.

## Regression tests

[The API regression suite](../tests/api_contracts.py) covers all three
routes. It uses the production request parser, scheduler and event
writer through the offline protocol driver. A temporary byte vocabulary
allows CPU CI to run without a checkpoint. A second run with a configured
tokenizer exercises real token boundaries. Search is always mocked.

```sh
cmake --preset cpu
cmake --build --preset cpu --target check_protocol -j 1
python3 tests/api_contracts.py build/cpu/check_protocol
python3 tests/api_contracts.py build/cpu/check_protocol local.toml
```

| Route | Regression checks |
|---|---|
| Chat Completions | Developer and tool history, stream order and usage opt-in/out, parallel client call IDs and arguments, reasoning at the output limit, follow-ups with empty and nonempty reasoning, nested JSON schema, unsupported options |
| Responses | Event sequence and text reconstruction, function argument deltas and replay, incomplete status, flat JSON schema, invalid state references, built-in search with a mock |
| Messages | Stop sequences and UTF-8, thinking at the output limit, client tool results followed by system reminders, forced mock search and server result replay, invalid endings, unsupported search versions |

The 30 route tests include a call to the last of 1,024 client tools on
each route. Chat tests also cover long function and parameter names in
streams and replayed history, plus a [redundant closing tag](SERVING.md#tools-and-structured-output)
on a best-effort call. These tests and six additional strict tests check
event payloads and stream termination before HTTP serialization. They
do not test transport framing, a gateway or model accuracy.

The test runner's `--strict` switch adds six compatibility tests. It
does not set a function's `strict` flag or change live sampling. See
[tool schema handling](SERVING.md#tools-and-structured-output) for request behavior. CPU CI
runs this mode. The original strict run identified 11 failed assertions
across these cases. Each now has a regression check.

```sh
python3 tests/api_contracts.py build/cpu/check_protocol --strict
```

| Checks | Behavior verified |
|---:|---|
| 3 | Single-call controls stop at the first tool in all three APIs. |
| 1 | Earlier Chat chunks have a null usage field when enabled. |
| 4 | Responses includes tool settings, reasoning token counts, cache writes and text event logprobs arrays. |
| 1 | A successful Responses search has a search item. |
| 2 | Messages suppresses omitted thinking and enforces a supported output schema. |

## Offline observations

The 58 cases were rerun on December 31 with the combined checkpoint
tokenizer. The 36 regression tests also passed with both the temporary
vocabulary and the checkpoint tokenizer. The SDK inventory above
remains a December 29 source snapshot.

The [audit script](../tests/api_audit.py) drives the [protocol test executable](../tests/protocol.cpp)
with 58 synthetic requests, the checkpoint tokenizer, scripted token sequences
and a mock search callback. It needs the tokenizer configured in TOML. It
never starts an HTTP listener, loads the model for inference or calls a
provider. From the repository root, with the build directory configured,
run the protocol assertions and print the observations separately.

```sh
cmake --build build/sm86 --target check_protocol -j 1
build/sm86/check_protocol local.toml
python3 tests/api_audit.py build/sm86/check_protocol local.toml
```

The script reports what happened. It does not require a known gap to stay
broken. Some fixtures deliberately supply a partial object or an extreme
value to isolate validation. A rejection of such a fixture establishes a
feature gap only when the parser also lacks the corresponding branch.
HTTP headers, proxies, model quality, external providers and SDK rendering
are outside this test. An accepted field can only be called ignored after
checking where its value goes in the source.

| Cases | Observed result |
|---|---|
| 1–7 | User then system, assistant prefix and empty user content succeeded. System-only and empty histories returned `request_no_turn`. A document block returned `request_user_block`. Opaque redacted thinking was skipped. |
| 8–16 | The JSON schema request returned an object. Adaptive thinking with `display: "omitted"` returned only answer text. An intentionally invalid one-token thinking budget (below the documented 1,024 minimum) was accepted and did not cap the scripted thinking. |
| 17–22 | Forcing a client tool failed with `tool_choice_unsupported` on all three tool routes. All three returned one call when the script proposed two and single-call controls were set. No client function ran. |
| 23–31 | The supported Messages search returned three blocks and one mock lookup. Both newer versions failed. Responses returned a search item and a message for one mock lookup. Tool search, web fetch, file search, computer use and MCP examples returned `request_tool_kind`. |
| 32–41 | Chat rejected explicit false logprobs, two choices and minimal effort. Null stream options produced a final usage chunk. Explicitly disabling usage suppressed it. |
| 42–50 | Responses rejected a previous ID and an item reference. With explicit input, conversation and background requests returned immediate completed results. A reasoning item before a user message was skipped. |
| 51–55 | Legacy Completions returned one generated string for echo, best-of and suffix. A prompt batch and multiple choices failed. |
| 56–58 | No handlers for POST to `/v1/responses/input_tokens`, `/v1/responses/compact` or `/v1/messages/batches`. |

On a before/after comparison of the reminder change, three of the 58
observations changed. Case 1 had returned `request_last_role`. Cases 2
and 3 had returned that same code and now distinguish missing input.
The separate protocol assertions cover reminder order, expiry, the
post-tool path, a forced mock search, linked result IDs, replay, budgets,
stream boundaries and client-side function isolation.

## Messages and Claude Code

### Why an agent can fail while another turn succeeds

[Claude Code's gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol)
describes how custom model IDs, provider dialects and client versions affect
the fields sent. An agent request can have a different final role and tool
set from the parent. A 200 on another request says nothing about the
rejected request. Token counting exercises the local history parser without
admitting a generation. Use synthetic inputs to compare the same history
with and without the tool declaration.

[Anthropic's placement rules](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages)
allow late system instructions on supporting models. The local Messages
path handles the following cases.

| Tail of `messages` | Local action |
|---|---|
| User → system text | Keep the instruction after the user and open a fresh assistant turn. |
| Assistant client call → user tool result → system text | Keep the result and instruction in order and open a fresh turn. |
| Assistant ending in a paired web search result → system text | Normalize the result to a tool turn before checking the reminder. |
| Several trailing system messages | Check the role before the group. A later user message, including a tool result, expires earlier `clear_at: "next_user_message"` reminders. |
| Assistant text or thinking prefix | Continue the open turn. This is local compatibility behavior and varies by hosted model. |
| Assistant text → system text | Reject the trailing group with `request_system_position`. |
| No conversation, or only system instructions | Reject with `request_no_turn`. |

This is a tail check. It does not validate every earlier placement, enforce
provider-specific alternation, merge adjacent turns of the same role,
negotiate betas or implement per-message effort. Gateway safeguards and
safeguard results are absent. Never infer approval from an accepted payload. The local parser also accepts a developer-role reminder. An active
system content array must contain text. Inline tool additions and removals
are unsupported. Chat and Responses still require a final normalized user
or tool turn. Inspect [history normalization](../src/api.cpp) and
[the chat template](../src/chat.cpp) together when changing these rules.

### Thinking and output limits

[Anthropic thinking configuration](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration)
distinguishes effort, display and budgets. Locally, disabled selects direct
mode. Other thinking types select high effort, including adaptive. The
server does not implement adaptive allocation, `thinking.budget_tokens`
or `output_config.effort`. Use `thinking.display: "omitted"` to suppress
thinking text in JSON and streams. Replay accepts explicit thinking
text and skips redacted data. It cannot restore signed or encrypted state.

A limit reached before answer text or a complete call can look like a
blank turn. Check `stop_reason`, the final usage, block types and
`cordite_messages_empty_limit_total`. For a simple task compare an
explicit `"thinking":{"type":"disabled"}` request with the original budget.
For a reasoning task reserve output space for both passes. Increasing the
limit cannot fix a pre-generation validation failure or guarantee a correct
answer. The server still accepts local sampling overrides such as
`temperature`, `top_p` and `top_k` outside the Messages SDK list above.

### Tool results and media

[Client tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use)
supports matching a result to a call. Locally, omitted Messages result
content becomes empty. [Result fields](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/tool_result_block_param.py) such as `is_error`, `status` and `toolset_name` are discarded. Text in arrays is joined
and other nested content becomes JSON text. A nested image, document or
tool reference therefore has different semantics from a first-class
input. User content can include up to four [images](SERVING.md#images).
Standalone document, file and audio inputs lack corresponding decoders.
Assistant text and thinking blocks are combined by channel, so interleaved
block ordering is not fully reversible.

[Tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)
and deferred discovery are missing. A function marked `defer_loading`
can still enter the prompt immediately. Cordite has no fixed tool count
limit. Each active definition uses context space and the whole request
must fit in [16 MiB](SERVING.md#tools-and-structured-output). MCP server
configuration, containers and context edits do not create hosted
resources here.

## Cross-provider differences

### Tool choice and structured output

[Anthropic parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)
and [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling)
describe controls for limiting a response to one call. The local parser
enforces `tool_choice: {"type":"auto","disable_parallel_tool_use":true}`
on Messages and `parallel_tool_calls: false` on Chat and Responses. Validate the
complete set of proposed calls before executing any of them. Reject
unexpected names, additional calls and invalid arguments in the client.

With tools supplied, auto and none work. Required and named client choices
fail. With no tools the choice can be ignored. Only the sole supported
Messages built-in search has a forced path. A nested Chat `custom` tool fails with `request_tools`. A flat Responses
custom tool goes through the function adapter and cannot carry free-form
grammar input. Chat refusal content blocks fail with `request_assistant_block`.
A standalone assistant refusal field is dropped. A client
function named `web_search` stays client-side.

| Request | Local behavior |
|---|---|
| Messages `output_config.format` | The local JSON grammar applies to the answer after optional thinking. Active tools and prefilled answers are incompatible. |
| Chat `response_format` or Responses `text.format` | Direct mode without tools can apply the [local JSON grammar](SERVING.md#structured-output). Verbosity, refusal handling and the full schema vocabulary are absent. |
| Client tool `strict: true` | Explicit opt-in to local schema validation and constrained generation. Nested in Chat's function, flat in Messages and Responses. |
| Omitted strict flag | Best effort. Clients relying on Responses schema normalization must validate locally. |

Compare the [Anthropic structured output contract](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
and [OpenAI structured output contract](https://developers.openai.com/api/docs/guides/structured-outputs)
with the separate [tool](../src/tools.cpp) and [JSON](../src/constraints.cpp)
implementations. A tool argument schema does not constrain final prose.

### Web search

The [Anthropic tool versions](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)
have different capabilities. Only `web_search_20250305` works on Messages.
Both `web_search_20260209` and `web_search_20260318` fail explicitly.
Do not silently map newer versions to the old type. Dynamic filtering
and newer response controls are absent. A larger positive use limit
still yields at most one lookup. Nonempty domain lists, location hints
and offline-only lookup are rejected. Empty Messages lists are treated
as unset. See [local eligibility and configuration](SERVING.md#web-search).

* **Messages** buffers the first pass. A successful lookup produces linked
  `server_tool_use` and `web_search_tool_result` blocks, URLs, titles and a
  usage count. A provider failure produces an `unavailable` result that
  can coexist with HTTP 200. The model sees snippets. Clients receive no
  valid encrypted snippets or hosted citation spans. Replaying a prior pair
  cannot recreate the original snippet context. See [Anthropic web search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).
* **Responses** accepts `web_search` and `web_search_preview` when enabled.
  A completed lookup emits a `web_search_call` item and matching events.
  Include `web_search_call.action.sources` to receive result URLs. The
  server does not create URL citation annotations. Replaying a completed
  search item alongside the message skips the lookup and does not restore
  snippet content. See [OpenAI web search](https://developers.openai.com/api/docs/guides/tools-web-search).
* **Chat Completions** rejects `web_search_options`. A model alias or a
  client function alone cannot enable provider access.

### OpenAI state, reasoning and events

[Responses conversation state](https://developers.openai.com/api/docs/guides/conversation-state)
can depend on previous IDs, conversation IDs or manual history. Send
full input here, including instructions and paired `function_call` and
`function_call_output` items with matching call IDs. A non-null
`previous_response_id` or an `item_reference` fails. `conversation` can be
silently ignored, leaving the model without earlier turns. Automatic
truncation, hosted prompt templates and stored response retrieval are
absent. [Background execution](https://developers.openai.com/api/docs/guides/background)
returns an ordinary synchronous result here. Cancellation only targets
a currently registered job. [Compaction](https://developers.openai.com/api/docs/guides/compaction)
and [Responses token counting](https://developers.openai.com/api/reference/resources/responses/subresources/input_tokens/methods/count)
lack matching routes. Messages counting uses a different template path.

[OpenAI reasoning](https://developers.openai.com/api/docs/guides/reasoning)
has model-dependent effort and output options. Locally, `none` maps to
off, `medium` to high, and `minimal` fails. The native low, high and xhigh
modes are available. Responses skips reasoning input items and can put
local reasoning text into a summary item regardless of summary preference.
Chat exposes a `reasoning_content` extension. There is no encrypted replay.

| Stream | Implemented | Missing or different |
|---|---|---|
| [Messages](https://platform.claude.com/docs/en/build-with-claude/streaming) | Message start, typed blocks, deltas, block stops, final stop reason and usage, message stop | No signature deltas, periodic pings or hosted pause/resume cycle. Search can delay the first event. |
| [Chat](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and Completions | Choice deltas, finish reason, usage and `[DONE]` | Usage chunk defaults on. Set `stream_options.include_usage` to false to suppress it. Validated tool arguments can arrive in a single delta. |
| [Responses](https://developers.openai.com/api/docs/guides/streaming-responses) | Created, in progress, item lifecycle, text parts, function arguments, summary text, search items, completed or incomplete | Limited response envelope. No separate summary part events or refusal events. An item may be marked completed while the response is incomplete. |

Check these details when integrating a strict SDK parser.

* [Chat stream options](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/chat_completion_stream_options_param.py)
  specify null usage on earlier chunks when usage is requested. The local
  stream includes that key. The obfuscation option has no effect.
* The [Responses object](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response.py)
  includes `parallel_tool_calls`, `tool_choice` and `tools` locally.
  [Usage details](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_usage.py)
  include cache writes and reasoning tokens. [Text deltas](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_text_delta_event.py)
  and [text completion events](https://github.com/openai/openai-python/blob/main/src/openai/types/responses/response_text_done_event.py)
  carry empty logprobs arrays. Token probabilities are unavailable.
* [Messages thinking blocks](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/thinking_block.py)
  lack a provider signature. Local stop reasons are limited to `end_turn`,
  `stop_sequence`, `tool_use` and `max_tokens`.

For Responses check the terminal status and `incomplete_details` before
using partial text. For all routes handle a stream error after HTTP 200.
The [HTTP layer](../src/server.cpp) accepts a 16 MiB body and limits JSON
nesting to 64. It closes each connection. Validation errors normally use
HTTP 400 with a local `error.code`, a full queue uses 429 and unknown
routes use 404. The server does not provide the full [Anthropic error
envelope and request headers](https://platform.claude.com/docs/en/api/errors)
or hosted retry and rate limit metadata. Compare aggregate counters with
an isolated synthetic test. Avoid logging private bodies or headers.

[Anthropic cache controls](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
and OpenAI prompt cache settings do not determine local retention.
[Local prefix reuse](SERVING.md#automatic-prefix-caching) is configured
separately. Local cached-token and throughput metrics cannot be used
as provider billing records.

## Recommended implementation order

| Priority | Work | Acceptance test |
|---|---|---|
| 1 | Extend required and named client choices beyond the current explicit rejection. | Feed zero, one and two calls through all three routes. No disallowed call reaches JSON or a delta. No client function runs on the server. |
| 1 | Extend schema support to tool-enabled turns and additional schema keywords. | Check omission in JSON and every event. With a requested object, the plain-text fixture must fail or produce valid JSON. Keep client output limits and sampling intact. |
| 1 | Prevent silent loss of history. | Reject unsupported conversation references consistently and verify tool errors, replay and reminder order against synthetic multi-turn histories. |
| 2 | Improve search fidelity, stream compatibility and usage accounting. | Reconstruct success, failure, cancellation and budget exhaustion with both SDKs and a mock provider. Link search IDs, expose only real sources and never invent citations. |
| 2 | Cover evolving client input. | Compare SDK request types at each upgrade. Exercise deferred tools, media, versioned search, output controls and context edits through a test gateway. |
| 3 | Keep hosted state, batch, file, audio and container APIs explicitly scoped. | Advertise only supported routes. Test that unsupported operations cannot be mistaken for stored or queued work. |

The priority order reflects risk to a client that trusts a successful
response. It does not imply that a particular client sent every field or
that a hosted feature should be enabled by default.
