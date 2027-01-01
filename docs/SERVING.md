# Cordite HTTP server

If Cordite is already running, start with the [client examples](#client-examples).
Use a single inference process per GPU pair. For a first installation
see [deployment](DEPLOYMENT.md) and the [warm BF16 settings](DEPLOYMENT.md#warm-bf16-profile).

Run the [standalone executable](../README.md#quick-start) without
arguments for a first launch with automatic download. For a local
installation, after [downloading the combined checkpoint](../README.md#checkpoints),
run `build/sm86/cordite serve --model data/combined`.
This [automatic mode](CLI.md#automatic-serving) uses the available memory
and GPU topology, enables vision, long context and xhigh by default,
and listens on loopback port 5000. The examples below use explicit
configuration instead.

Build using the [README](../README.md), copy example.toml to local.toml and set the paths for your [engram source](#engram-storage). Start a loopback trial in an idle window.

~~~sh
scripts/guarded.sh build/sm86/cordite serve --config local.toml --port 5100 \
    --slots 8 --long-kv --vision --cache-mib 128 --hot-mib 0
~~~

Wait for the ready message. The guard requires a systemd user manager, two idle GPUs and no running SGLang unit. On a dedicated machine without that service, use the binary directly with a small cache after checking the hardware. The larger cache profiles require a guarded scope. The server runs in one process. It exits on SIGINT or SIGTERM. No installation, unit replacement or public network listener is required.

~~~sh
curl -sS http://127.0.0.1:5100/server_info
curl -sSN http://127.0.0.1:5100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name one planet."}],"max_tokens":32,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
~~~

The trial above uses port 5100. The remaining examples use port 5000,
the default in [example.toml](../example.toml). Use the port you started.

## Behavior at a glance

| Client question | Where to look |
|---|---|
| How do I send chat, Messages or raw tokens? | [Examples](#client-examples) and [routes](#routes) |
| Which provider options are ignored or rejected? | [API compatibility](API_COMPATIBILITY.md) |
| Which settings does the server fill in? | [Thinking, direct answers and sampling](#sampling-and-controls) |
| Why did the answer stop during thinking? | [Output length](#output-length) |
| Can I send tools, structured output or images? | [Tools and structured output](#tools-and-structured-output) and [vision](#images) |
| Can other clients see my data? | [Settings and privacy](#settings-and-privacy) and [prefix scopes](#automatic-prefix-caching) |
| What happens as contexts grow? | [Shared KV and precision](#scheduling-kv-and-prompt-reuse), [overload and disconnects](#queueing-and-cancellation) |
| What does the server cache? | [Prompt reuse](#automatic-prefix-caching), [Engram rows](#engram-storage) and [optional NVLink sharding](#optional-nvlink-sharding) |
| Where can I see performance? | [API usage](#usage-and-throughput), [live metrics](#live-metrics) and [benchmark results](BENCHMARKS.md) |
| How do I start it in the background? | [Service readiness and optional boot timer](DEPLOYMENT.md#background-startup) |

## Client examples

The examples use the default unauthenticated loopback configuration.
For a protected listener configure the SDK's API key or use a private
HTTP client config file. Do not put a real key on a command line.
Always send complete history. The server has no conversation ID store.

### OpenAI Chat

~~~python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:5000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Name two planets."}],
    stream=True, stream_options={"include_usage": True},
    max_tokens=64, extra_body={"reasoning_effort": "off"},
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
    if chunk.usage:
        print("\nGenerated tokens", chunk.usage.completion_tokens)
~~~

For Open WebUI choose the OpenAI-compatible connection and use the
`/v1` base URL. A container's loopback address points to itself.
Unset saved sampling overrides to inherit the effort-specific defaults.
For short notifications use direct answers and an explicit small output
budget. A token budget cannot enforce an exact word count.

### Anthropic Messages

~~~python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:5000", api_key="unused")
message = client.messages.create(
    model="qwen4-35b-a3b", max_tokens=128,
    messages=[{"role": "user", "content": "Name a primary color."}],
    extra_body={"reasoning_effort": "off"},
)
print("".join(block.text for block in message.content if block.type == "text"))
~~~

Display only the answer channel. Keep tool IDs and typed arguments
intact when returning results. An incomplete stream does not authorize
replaying a tool. Test each integration before migration. SDK coverage
does not guarantee compatibility with a specific UI, agent or plugin.

### Native generation and caching

~~~sh
curl -fsS http://127.0.0.1:5000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","cache_salt":"demo","sampling_params":{"temperature":0,"max_new_tokens":12}}'
~~~

Native input is raw completion text or an array of token IDs.
`cache_salt` is a top-level field. Repeat the same request to check reuse.
Inspect `meta_info.cached_tokens`, `kv_storage`, `time_to_first_token`
and `completion_tokens_per_second` on the final response. Streaming
native output is cumulative. Do not concatenate all prior frames.

## Settings and privacy

The server reads the optional [server] table in the private TOML file. CLI options override the corresponding settings. By default, every requested model name selects the same loaded checkpoint. For example, clients can send `"model": "provider/custom:latest"` and chat responses echo that ID. Omitting `model` selects the configured `name`. `GET /v1/models` lists only `name` and any explicit `aliases`. Leave `aliases = []` to advertise a single ID.

Set `accept_any_model_name = false` under `[server]` and restart to reject unlisted names with HTTP 400. Omitting this setting or setting it to `true` accepts any name. Check the effective value in `GET /server_info`.

Use --bind and --port to override the listening address. Use slots or --slots to select 1 through 8. Two slots are a smaller fallback. The example keeps the public network, images, long context and search disabled.

Set CORDITE_API_KEY in the process environment for Bearer or x-api-key authentication. With require_key enabled, startup fails if that value is missing. Set require_key before exposing the server beyond loopback. Use an authenticated TLS reverse proxy and appropriate network restrictions. Keep the credential out of command lines, configuration examples, logs and version control. All routes, including health and metrics, share this key. Clients who share it can cancel each other's in-flight requests if they know their IDs.

The server emits no request or response bodies to its logs. It retains running, waiting and paused jobs and eligible cached prefixes in process memory. Aggregate counters contain no prompts or caller labels. HTTP connections close after each request. The server uses a bounded number of blocking workers and a 16 MiB body limit. It has no persistent conversation store.

## Routes

| Route | Behavior |
|---|---|
| POST /v1/chat/completions | Messages, tool calls, reasoning_content, streaming usage |
| POST /v1/completions | Single text or token-ID prompt |
| POST /v1/responses | Full history in input, instructions, reasoning.effort, function calls and results |
| POST /v1/messages | System text, Messages content blocks, tool_use and tool_result |
| POST /v1/messages/count_tokens | Rendered input size including protocol tokens |
| POST /generate | text or input_ids and sampling_params. Returns cumulative text, output_ids and meta_info |
| POST /tokenize and /detokenize | text or messages to tokens, tokens to text |
| POST /abort_request | Cancel running, queued or paused work by rid. Native callers may supply a unique rid |
| POST /v1/responses/{id}/cancel | Cancel an active Responses stream |
| GET /v1/models | Configured models and their [capabilities](#model-discovery) |
| GET /v1/models/{id} | Same model information for one advertised name or alias, 404 for unknown IDs |
| GET /health, /server_info, /get_model_info | Readiness and non-sensitive capabilities |
| GET /metrics | Aggregate throughput, queue, token, cache and speculation metrics |

All five generation routes accept stream=true. Disconnects trigger cancellation. The server checks between scheduling steps. A running GPU operation may finish before a slot is reclaimed.

### Model discovery

Both routes return the [OpenAI model identity fields](https://developers.openai.com/api/reference/resources/models/methods/retrieve/)
plus local extensions. The list returns the full catalog in `data`.
When fetching a single model, clients can percent-encode its ID.
Permissive name matching for generation does not add entries to the catalog.

| Field | Meaning |
|---|---|
| `context_length`, `max_model_len`, `meta.n_ctx` | Same configured token window for input and output combined, including reasoning and tools |
| `supports_vision`, `capabilities.vision` | True when the worker has a vision encoder |
| `architecture.input_modalities`, `architecture.output_modalities` | Text and optionally image input, text output |
| `capabilities.tools`, `capabilities.reasoning`, `capabilities.streaming` | Support for client functions, reasoning and streaming |

**LiteLLM proxy.** The proxy builds its own catalog. Merge this example
into the existing deployment under `model_list`, at the same indentation
as `litellm_params`. Use the actual vision flag and context length from
the worker's `/server_info`. This example assumes vision and long KV.

```yaml
model_info:
  supports_vision: true
  max_input_tokens: 1048576
  supports_function_calling: true
  supports_parallel_function_calling: true
```

Leave room for output in the shared window. After reloading the proxy,
check the deployment's [resolved metadata](https://docs.litellm.ai/docs/proxy/model_cost_map_fields)
at `/model/info` and the client-visible response at `/v1/models`.
The latter can omit vision even when the deployment supports it.
For [Goose custom providers](https://github.com/aaif-goose/goose/pull/12769),
set `supports_vision` and `context_limit` on the model whose name matches
the public LiteLLM name exactly.

### Usage and throughput

All five generation routes return final token counts and timing. These
are engine measurements. Client buffering and network transit can affect
the speed a user sees.

| Route | JSON | Streaming |
|---|---|---|
| Chat and Completions | `usage` | Final chunk with `choices: []` before `[DONE]` |
| Responses | `usage` | Final response event in `response.usage` |
| Messages | `usage` | `message_delta.usage` |
| Native generation | `meta_info` | Final cumulative `meta_info` |

Streaming Chat and Completions include usage by default. With usage
enabled, Chat sends `usage: null` before the final statistics. Clients that
require a choice in every chunk can send
`"stream_options":{"include_usage":false}`. SDKs may omit extension
fields when reassembling streamed events.

Chat Completions reports `usage.completion_tokens_details.reasoning_tokens`
in JSON and the final streaming usage chunk. The count excludes the
thinking delimiters. Whitespace counts even when a client displays no
thinking section. Read `delta.reasoning_content` on each streamed
choice, including chunks without `delta.content`.

Responses reports `input_tokens_details.cached_tokens` for prefix hits
and `cache_write_tokens` for new input covered by saved checkpoints.
Overlapping checkpoints count once per pass. These values measure local
reuse. They carry no retention guarantee. The
`output_tokens_details.reasoning_tokens` count covers tokens emitted in
the reasoning channel across both passes, excluding control delimiters.

- `prefill_tokens_per_second` divides uncached input tokens by time
  from scheduler admission to first token. An exact cache hit reports zero.
- `decode_tokens_per_second` counts tokens after the first divided by
  elapsed decode time. A one-token response reports zero. The existing
  `completion_tokens_per_second` field has the same value.
- `time_to_first_token` is in seconds from creation of the first model
  job, including its queue time. Earlier image processing is excluded.
  Built-in search combines model passes for counts and rates. The
  external search delay is excluded from the rates.

The [live benchmark](BENCHMARKS.md#live-bf16-throughput) reads these
fields from each buffered Chat response. The first token can be a
reasoning token. A tool call can finish in a few dozen tokens. Decode
throughput includes accepted MTP tokens and tool markup, and excludes
the first token. The benchmark separately times the entire HTTP call
from the client, including prompt processing and receipt of the reply.

### Live metrics

~~~sh
journalctl -fu cordite.service
curl -fsS http://127.0.0.1:5000/metrics
~~~

The journal reports work about every five seconds while busy and after
short bursts, at most once a second. Idle periods stay quiet. Logs contain
aggregate counts, rates, mean first-token latency, MTP depth and tokens per
verification round, and the host engram hit rate when applicable. No
request IDs, token IDs, prompt text, tool arguments or outputs are logged.
Timing and counts can reveal traffic patterns. Restrict access accordingly.

`cordite_prefill_tokens_per_second` and `cordite_decode_tokens_per_second`
show the most recent reporting interval rounded to whole tokens/s. They
clear at the next idle interval. The rates use time spent in each scheduler
phase across all active slots. A mixed first-token and decode replay
charges time to decode. Per-request rates include waits for other jobs.
For wall-clock throughput across a longer interval, use PromQL
`rate(cordite_decode_tokens_total[1m])` or
`rate(cordite_prefill_tokens_total[1m])`.

`cordite_generated_tokens_total` advances during generation including first
tokens. `cordite_cached_tokens_total` counts reused prompt tokens at admission.
To distinguish a cold cache from disabled reuse, compare the changes in
`cordite_prefix_cache_hits_total`, `cordite_prefix_cache_misses_total` and
`cordite_prefix_cache_bypasses_total`. Each admission increments one
counter. A hit restores at least one token. A miss means reuse was enabled
but no usable snapshot fit. A bypass skips lookup and capture. Journal
lines show `cached` tokens and `prefix_hits`, `prefix_misses` and
`prefix_bypasses` for intervals with new cache activity. Decode-only
intervals omit these fields.
The engram host hit and miss counters count row lookups, including lookahead.
They do not measure physical drive reads. Counters reset at process start.

### Sampling and controls

The API and CLI fill omitted sampling fields from
[Qwen’s model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#api-usage).

| Mode | Temperature | Top p | Top k | Min p | Presence penalty | Repetition penalty |
|---|---:|---:|---:|---:|---:|---:|
| Thinking (low, high, xhigh) | 1 | 0.95 | 20 | 0 | 0 | 1 |
| Non-thinking (off) | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 |

Chat uses the server’s configured effort (off if unset). Select a mode
per request with `reasoning_effort`, Responses `reasoning.effort` or
Messages `thinking.type`. Chat also accepts `enable_thinking` directly or
in `chat_template_kwargs`. A false value disables thinking. Off mode
suppresses any later thinking span delimited by actual control tokens.
Ordinary text containing the same characters stays visible.
On Messages, `"thinking":{"type":"adaptive","display":"omitted"}`
keeps reasoning enabled and suppresses its text in both JSON and streams.
Reasoning still consumes the output allowance. There is no hosted signature.

For Chat Completions history, put an earlier assistant's reasoning in
`reasoning_content` or `reasoning`. Either can hold a string or an array
of strings and text parts. An explicit `reasoning_content` wins, even
when null. These fields describe the previous turn. They do not set
the new turn's effort. The server returns new reasoning under
`reasoning_content`. A model can immediately close the thinking block,
in which case there is no reasoning text to return.

To diagnose a missing Thought block on an otherwise idle server, compare
`/metrics` before and after one completed Chat Completions request.
These counters retain no text or request identifiers.

| Counter | What the server observed |
|---|---|
| `cordite_chat_reasoning_off_total` | Effective thinking mode was off. |
| `cordite_chat_reasoning_text_total` | The response contained reasoning beyond ASCII whitespace. |
| `cordite_chat_reasoning_immediate_close_total` | The first generated token closed thinking and no nonblank reasoning followed. |
| `cordite_chat_reasoning_blank_total` | Thinking was on but the rest of the cases produced empty or whitespace-only reasoning. |

Clients can issue extra requests for tools, titles or suggestions. The
counters cover the whole server and cannot identify a specific response
when several requests complete together.

Raw `/generate` and `/v1/completions` default to thinking sampling.
Send `"enable_thinking": false` for a preformatted non-thinking prompt.
This selects the preset and leaves raw input intact. On `/generate`, put
sampling fields in `sampling_params`. A nested sampling value takes
precedence over the same top-level field.

Explicit values override only their own fields. For example,
`{"reasoning_effort":"off","temperature":0}` uses greedy selection
with a presence penalty of 1.5. Add `"presence_penalty":0` to disable it.
Omitted or null fields inherit defaults. The frequency penalty defaults
to zero. The server also accepts `seed`, stop strings and `stop_token_ids`.

### Output length

Omit the output limit to let the model finish naturally within the
remaining context. The HTTP server does not use `default_max_tokens`.
The CLI has separate [generation controls](CLI.md).

To set a ceiling, send one positive integer up to 1,048,576. If several
are present, the server uses the first non-null field in this order.

1. `max_new_tokens` (normally inside native `sampling_params`)
2. `max_output_tokens`
3. `max_completion_tokens`
4. `max_tokens`

The context limit still applies to input plus output. Thinking, tool
calls and the visible answer consume the same allowance. A client limit
can end a long thinking phase before any answer appears. Check
`finish_reason: length` on Chat, `stop_reason: max_tokens` on Messages,
or `status: incomplete` on Responses. For direct answers request
`reasoning_effort: off`. Check the client or proxy for a limit it inserts
automatically. Native `ignore_eos` is intended for controlled tests.
Send the full conversation on each turn.

Messages also accepts a final assistant message as a prefill. Cordite
keeps the turn open and returns only the continuation. A text prefix
preserves trailing spaces and starts generation in the answer channel,
even with thinking enabled. An empty or thinking-only prefix continues
in the thinking channel when enabled. A prior tool call is history and
does not run again. Send its result as a user `tool_result` block when
available. Other chat routes still require a user message or tool result
at the end of the conversation.

Messages accepts trailing text-only `system` reminders after a user
turn or tool result. They keep their original position. A group of
consecutive reminders starts one fresh assistant turn. Set
`clear_at: "next_user_message"` to omit the reminder when another
user turn follows it, including one that only supplies tool results.
Inline tool changes and per-message effort overrides are unsupported.

### Tools and structured output

The general tool choices are auto and none. Messages also accepts
a forced [built-in web search](#web-search). Provide ordinary function
definitions or Messages `input_schema`. Multiple calls are supported. Each
call streams its complete JSON arguments in one delta after the closing
control and structural checks. This also works when `stop_token_ids`
includes the closing control. Truncated or rejected calls emit no partial
arguments. Wait for successful stream completion before executing a
function. Validate every call in the client and return the matching tool ID.

Chat Completions, Responses and Messages have no fixed limit on the
number of tool definitions. The whole HTTP request must fit in 16 MiB.
Every active definition consumes prompt tokens, so leave room in the
context window for the conversation, reasoning and output. Messages
clients can send the same body to `POST /v1/messages/count_tokens` to
check the input size before generation.

Function and parameter names have no separate byte limit. Use nonempty
names without angle brackets, carriage returns or newlines. Each function
name must be unique in the list. Long names also consume output tokens
when the model emits a call.

To limit generation to one call, set `"parallel_tool_calls":false` on
Chat or Responses. On Messages use
`"tool_choice":{"type":"auto","disable_parallel_tool_use":true}`.
These settings stop generation at the first closing tool control in
the answer. They still allow a text-only answer.

The model decides whether to start a call. **Only explicit
`strict: true` on a client function opts into sampler guidance.**
Omitting the field or setting it to `false` leaves tool sampling
unconstrained. Cordite preserves the supplied schema and skips
validation of completed client arguments in both cases. Built-in
search separately checks its query before dispatch.

When all functions explicitly opt in, the decoder guides the function
name after the opening control. In a mixed list it leaves selection
free. Only a recognized strict function tag activates parameter
guidance. For functions with declared properties, the model can choose
any unused parameter next, in any order, and close the function when
all required names are present. A schema with no declared properties
that allows arbitrary keys leaves parameter selection open. This
guidance also limits the first non-whitespace byte of an explicitly
typed object or array to its JSON opening delimiter. Merged tokens
can include subsequent bytes. The two newlines framing an empty
string can be a single token. Other value content uses normal
sampling. Always check values and
permissions before using a tool.

Cordite translates Qwen's function and parameter tags to API calls.
It uses declared types to decode JSON values and preserves undecodable
text as a string. The client receives the completed argument object
even if it has missing, extra or wrongly typed fields. The client can
return a validation error as a tool result so the model can try again.

For a best-effort client call, Cordite accepts one redundant
`</function>` immediately before `</tool_call>`. Only whitespace may
separate the closing tags. The result is one structured call with the
original arguments. Strict functions and built-in search still require
exactly one `</function>`.

For other malformed markup, unknown functions, repeated parameters or
missing closing tags, best-effort mode returns the generated markup
as assistant text. Treat that text as untrusted output.
Only execute structured calls after checking them against the allowed
tools and validating the arguments.

| API | Strict mode field | Default for client functions |
|---|---|---|
| Chat Completions | `tools[].function.strict` | Best effort |
| Responses | `tools[].strict` | Best effort |
| Messages | `tools[].strict` | Best effort |

This is a deliberate difference from hosted OpenAI Responses, which
[attempts strict normalization](https://developers.openai.com/api/docs/guides/function-calling#strict-mode)
when `strict` is absent. For example, Cordite keeps an optional
`units` field optional and leaves `additionalProperties` unchanged.
Set `strict: false` for best effort across both services.

With `true`, Cordite compiles a schema with Valijson before inference
and checks the complete argument object before returning the call.
Guidance covers selected token boundaries. If a value fails the final
check, the request or stream reports an error without retrying it.
The supported subset includes typed objects, arrays with typed items,
scalars, two-element nullable type lists, `enum`, `const`, numeric
`minimum` and `maximum`, string length limits and array item counts.
Use `additionalProperties: false` on every strict object and declare
all properties in `required` for OpenAI strict functions. Messages
allows optional properties. References, regular expressions and
schema composition such as `anyOf` are outside this strict subset.
An explicitly strict request with an unsupported schema fails before
generation. See [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling#strict-mode)
and [Anthropic tool definitions](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools).

Tool errors use fixed messages with no prompt, function name or argument
values. Check `error.code` on the HTTP response or streaming error event.
The corresponding aggregate counter is `cordite_<code>_errors_total`.
For example, `cordite_tool_incomplete_errors_total` counts calls that
ended without a closing control before reaching the output limit.

| Code | Meaning |
|---|---|
| `tool_history` | A prior call in the supplied conversation is invalid. Retry from before that turn. |
| `tool_truncated` | The output budget ended during a call. Check the client limit. |
| `tool_incomplete` | Generation stopped inside a call. Check stop settings. |
| `tool_format` | Generated markup failed validation. |
| `tool_undeclared` | The requested function was absent from the supplied tools. |
| `tool_duplicate_argument` | One call contained the same parameter twice. |
| `tool_missing_argument` | A strict or built-in tool call lacked a required parameter. |
| `tool_argument_type` | Arguments failed a strict type, value or property check. |
| `tool_schema` | The requested strict tool schema or strict flag is unsupported or invalid. |
| `tool_choice_unsupported` | The tool choice is unsupported for this endpoint or set of tools. |
| `tool_search_unsupported` | Built-in search is disabled, the tool type does not match the endpoint, or a search option is unsupported. |

These counters describe API tool validation. The scheduler can finish
generation successfully even when validation rejects a call.

### Diagnosing a Messages request

For HTTP 400, check `error.code` before changing generation settings.
Cordite returns fixed messages and counts each error under
`cordite_<code>_errors_total`. Neither the code nor the metric includes
request values. Common examples follow.

| Code | What to check |
|---|---|
| `request_header_limit`, `request_body_limit`, `request_json` | Header size, the 16 MiB body limit, JSON syntax and nesting |
| `request_tool_kind`, `request_tool_name`, `request_tools` | Supported tool types, unique names and the structure of the tool definitions array |
| `request_assistant_block`, `request_user_block`, `request_history` | Content block types and required fields in prior turns |
| `request_last_role` | Supply a user message, tool result or Messages assistant prefix |
| `request_no_turn` | Empty Messages history or system instructions without a conversational turn |
| `request_system_position` | Trailing system reminder after a non-user turn without a tool result |
| `request_role` | Unrecognized final Messages role |
| `request_effort`, `request_sampling`, `request_output_limit` | Thinking, sampling and output settings sent by the client or proxy |
| `request_render`, `request_context` | Prompt rendering, available context and cache settings |
| `request_generation` | Generation or delivery of the response |

Compare `cordite_messages_received_total` and
`cordite_messages_completed_total` around an isolated retry. The first
counts parsed Messages requests before validation. The second counts
responses with a stop reason. `cordite_messages_continued_total` counts
admitted assistant continuations. `cordite_messages_after_system_total`
counts fresh responses after trailing system reminders. These counters
exclude token counting.
`cordite_messages_empty_limit_total` counts generation limits reached
without answer text or a completed tool call, including when thinking
uses the entire output budget. All counters are aggregate. A proxy may
send several requests per turn, and a completed response does not
confirm that the client displayed it.

### Web search

The server only runs a search when the request offers a built-in tool
on the matching endpoint and the model makes a valid call.

| Endpoint | Built-in tool declaration in `tools` |
|---|---|
| `POST /v1/responses` | `{"type":"web_search"}` or `{"type":"web_search_preview"}` |
| `POST /v1/messages` | `{"type":"web_search_20250305","name":"web_search"}` |
| Chat Completions, Completions, native generation | No built-in search |

Client functions named `search_web` or `web_search` stay client-side,
including in Open WebUI. A function name never enables Brave.
Built-in search always requires a query before dispatch. A model alias
does not enable Chat Completions `web_search_options`.

Built-in search requires `search = true` and either
`BRAVE_SEARCH_KEY_FILE` pointing to a private, single-line key file or
`BRAVE_SEARCH_API_KEY` in the environment. A configured file takes
precedence and is read on each lookup. A generated call sends the
model-selected query to Brave. The first pass is buffered. The server
performs at most one lookup per request even with a larger `max_uses`.
The answer pass uses the returned snippets and the remaining token budget.

When `web_search_20250305` is the only tool in Messages, Claude Code can
require a search with `"tool_choice":{"type":"tool","name":"web_search"}`
or `"tool_choice":{"type":"any"}`. The model still supplies the query.
The choice applies only to the first pass. Empty domain lists are
treated as unset in Messages. Nonempty filters, location hints, offline
search (`external_web_access: false`) and mixed built-in and client calls
in the same step are unsupported.

Messages returns linked `server_tool_use` and `web_search_tool_result`
blocks before the answer in both JSON and streaming responses. Each
result includes the title and URL. Provider failures return an
`unavailable` tool result. The final usage includes
`server_tool_use.web_search_requests`. Replaying the pair in assistant
history does not dispatch it again. Cordite does not generate hosted
citations or encrypted snippets, so `encrypted_content` is empty.
Token counting never contacts Brave. Protocol tests use a mock.

Responses returns a `web_search_call` item before the answer, with a
matching ID across the buffered search events. Request
`"include":["web_search_call.action.sources"]` to receive the result URLs
in `action.sources`. Search history can be replayed without another lookup.
The server does not infer citation spans from the returned snippets.

### Structured output

On Messages set `output_config.format` to an object with
`"type":"json_schema"` and a `schema` field. Thinking can run before
the constrained answer. Omit active tools and assistant answer prefixes
for this mode. Unsupported schemas and incompatible combinations fail
with `request_format`. The same constraints apply to token counting.

Direct mode without tools accepts response_format.type=json_object and json_schema with a nested json_schema.schema. Responses can use text.format. The constrained decoder supports object and array roots, typed properties, items, enum, const, required, boolean additionalProperties and item counts. Declared object keys are generated in sorted order, including optional keys. It uses compact JSON and up to 128 candidates per step. Unsupported constraints or truncated JSON produce an error. Treat a failed stream as incomplete. This subset has no references, unions, arbitrary regex or general schema compiler. Grammar, frequency or repetition penalties and wide sampled top-k use the full vocabulary path.

### Images

Enable vision in TOML or pass --vision. Send up to four image_url blocks (Chat), input_image blocks (Responses) or image source blocks (Messages). JPEG, PNG and WebP data URLs work locally. Decoded input is limited to 16 megapixels and compressed input to 10 MiB per image, within the overall request cap. Images are resized to multiples of 32 with a maximum of 256 merged patches per image. Fine text and high-resolution details need separate evaluation.

Public HTTPS retrieval requires remote_images=true. An exact hostname in image_hosts separately authorizes that host, including local IPv4 destinations and HTTP. Treat that list as trusted. Redirects, proxies, embedded URL credentials and IPv6 fetches are disabled. No real remote fetch is required for local testing. The vision encoder runs on the first GPU and serializes image processing. It uses the BF16 checkpoint, FP32 GEMM accumulators and 2D rotary positions. The text stack receives merged embeddings and multimodal rotary positions. Video is unsupported.

## Scheduling, KV and prompt reuse

The HTTP server shares a single KV pool across up to eight active
requests. A 10K prompt with a million-token output allowance initially
uses roughly 11K positions. The scheduler grows the span in steps of
up to 1,024 tokens, rounds to groups of four, and can reclaim spare
room. A large allowance alone cannot trigger a precision change.

| Situation | Server behavior |
|---|---|
| Active histories fit in 262,144 positions | Start in BF16. A server already in the long tier stays there until idle. |
| A prompt or aggregate demand outgrows BF16 | With `long_kv = true`, switch the whole pool to 1,048,576 E5M2 positions and reconstruct active histories. This can affect short requests too. |
| Eight 100K prompts arrive | All eight fit together in E5M2. The pool still has room for growth. |
| Eight 150K prompts arrive | Six run and two wait until enough room opens. |
| Running requests grow past the pool | Pause a stream, free its span and repeat if necessary. Resume from committed tokens when space returns. |
| One request reaches the model window | End that request with a length finish. Waiting cannot extend the model window. |
| All requests drain | Restore BF16 and its optional GPU engram cache. |

With `long_kv = false`, the shared and individual limits are both
262,144. The same waiting and pause rules apply. A prompt must leave
at least one position for output.

**Precision and latency.** Within a tier the scheduler can move KV and
the sparse index directly on each GPU. A tier change discards idle
prefixes and recaptures graphs. Paused streams retain their token IDs,
sampling state and connection. Reconstructing a history can delay output
for the cost of another prefill. Tokens already sent stay sent. A new
precision or a different reduction order can change subsequent tokens,
even with a fixed seed. The sparse index and engram rows stay BF16.

### Queueing and cancellation

Use `slots` to set the active limit from one through eight. Clients
waiting for a slot do not widen the decode batch. For example, ten
simultaneous arrivals at an idle eight-slot server can leave two waiting
even with plenty of free KV space. See the [live width sweep](BENCHMARKS.md#when-does-mtp-switch-off)
and [ten-client test with a 24 GiB host cache](BENCHMARKS.md#concurrency-on-two-rtx-3090s-with-nvlink).

The waiting threshold equals `slots`. With eight active and eight
waiting, the next generation receives HTTP 429 with
`error.type = rate_limit_error` before any SSE headers. Retry with
backoff. With `slots = 2` the threshold is two. Pausing admitted work
can temporarily take the waiting count above the admission threshold.
Paused continuations get first chance at available space. Smaller
requests can pass a blocked prompt for up to one queue of admissions.

Closing a connection cancels its work, including while queued, paused
or waiting for the first token of a non-streaming response. The server
polls while waiting for output at roughly 100 ms intervals. Cleanup
runs between scheduler passes, so already submitted GPU work can delay
release. A proxy must propagate the disconnect upstream. Explicit
`/abort_request` and Responses cancellation remain available.

On `/server_info`, read `active_requests`, `waiting_requests`,
`paused_requests`, `max_queued_requests` and `kv_storage`. Paused work
is included in the waiting count. Native `meta_info.kv_storage` reports
the final tier for a request. The journal reports aggregate activity
without prompt text. Use these additional counters on `/metrics`.

| Metric | Meaning |
|---|---|
| `cordite_long_kv_active` | 1 while the E5M2 layout is active |
| `cordite_kv_growths_total`, `cordite_kv_moves_total` | In-place span growth and on-device relocations |
| `cordite_kv_pauses_total`, `cordite_paused_requests` | Total pauses and current paused streams |
| `cordite_kv_rebuilds_total`, `cordite_replayed_tokens_total` | History resets and repeated prefill work. Replay does not add to API token usage. |
| `cordite_rejected_total`, `cordite_cancelled_total`, `cordite_length_limited_total` | Rejections, cancellations and length finishes |

See [the pressure tests](BENCHMARKS.md#shared-context-under-load) for
timings and [the implementation](ARCHITECTURE.md#queueing-and-reuse)
for the GPU memory layout.

### Decode scheduling

Each scheduler pass advances one prefill chunk per prefilling slot
and runs ready decoders. Single-request text uses adaptive MTP. With
two active requests, the draft depth is capped at two. Three or more
ready decoders share a target graph by default. Set `batch_pair = true`
in `[server]` to lower that threshold to two. Once a stream joins a wider
target-only batch it stays target-only. Image and constrained requests
use target-only decode. For repeatable cross-batch comparisons, set
`speculative_rejection=false` and a fixed seed. Rejection sampling
uses a different sequence of random draws.

These speculative decoding fields are optional Cordite extensions.
For Chat Completions, put them at the top level.
For native `/generate`, put them inside `sampling_params`.

| Field | Default | Effect |
|---|---|---|
| `speculative_rejection` | `true` | Accept proposals according to draft and target probabilities and sample the corrected residual on rejection. Setting it to false still permits drafting and compares against draws from the target. |
| `prompt_lookup` | `false` | After the first draft, look for an exact 16-token suffix in this request's prompt. If a continuation fits, propose the remaining tokens from the prompt and verify them with the target. |
| `history_copy` | `false` | Try a verified copy before running the draft layer. Useful for verbatim edits. Mutually exclusive with `prompt_lookup`. |
| `draft_vocab` | Server setting | Select `"full"`, `"70k"`, `"103k"`, `"prompt"` or `"adaptive"`. The last four require reduced heads at startup. |

Eligible MTP requests use `"adaptive"` by default. Cordite chooses a
draft vocabulary using the last 64 prompt IDs and revisits the choice
during generation. This can help when the response language differs
from the prompt. Use `"prompt"` to choose once, or select a fixed head.
The target retains all 248,320 IDs, including tokens outside the draft.
Rejection sampling corrects for the proposal distribution. A change in
the draft can still change a seeded answer.

To opt out for a single request, send `"draft_vocab":"full"`. To disable
reduced drafts server-wide, set `draft_vocab = "full"` in `[server]` or
launch with `--draft-vocab full`. This skips both extra graphs and the
optional weight copy. Requests selecting a reduced mode on such a server
return a sampling error. Other startup modes load both reduced graphs.
The command line overrides TOML. Check `draft_vocab` in `/server_info`
for the startup choice and the projection counters below for actual use.

History copy looks back up to 4,096 positions and also consults this
request's prompt index. It requires an exact 16-token match, relaxed to
four immediately after a fully accepted copy. A miss on the first
copied token disables copying for four rounds. Both history copy and
reduced heads require speculative text with compact scores and no tool
callbacks. Other requests keep the usual proposal or target-only path.
The counters `cordite_mtp_draft_70k_total`, `cordite_mtp_draft_103k_total`
and `cordite_mtp_draft_full_total` count draft projections, while
`cordite_mtp_copy_rounds_total` counts attempted history copies.

Leave both `history_copy` and `batch_pair` off for general use. Try
`"history_copy":true` on edits that reproduce long spans. Scanning
and indexing cost time even if no continuation matches, and a rejected
copy still needs verification. Try `batch_pair` for two simultaneous
streams with low draft acceptance. Predictable output can lose more
from giving up MTP than it gains from batching. See the
[paired measurements](BENCHMARKS.md#copying-and-two-client-batching).

Prompt lookup can save draft launches on verbatim edits. It adds up to
256 KiB of index entries per request and can lower acceptance for new
material. It operates separately from shared prefix reuse. After the
first 24 speculative rounds the server also stops extending a draft
chain when the sampled proposal probability falls below 0.8. The
last proposal still goes through target verification. See
[speculation and sampling](PERFORMANCE.md#speculation-and-sampling).

### Automatic prefix caching

For a **trusted single-user server** set `prefix_cache = true` inside
`[server]` and restart. Check `prefix_cache` on `/server_info`. Clients
can then send their ordinary request bodies. This applies to all HTTP
generation routes. Keep sending the full conversation on each turn.

| Top-level field | `prefix_cache = false` (default) | `prefix_cache = true` |
|---|---|---|
| Omitted | No prompt reuse | Shared automatic namespace |
| `"cache_salt": "work"` | Reuse within `work` | Reuse within `work` |
| `"cache_salt": ""` | Bypass | Bypass |

A nonempty salt is separate from the automatic namespace. Use a stable
value, up to 1,024 bytes, per trusted scope. Bypassing skips lookup and
saving for that request. It does not flush existing entries. All callers
who omit the field share the automatic namespace, so enable it only
where a cache timing signal is acceptable. See [privacy](../SECURITY.md).
The raw batch CLI retains its explicit-salt behavior.

Check `meta_info.cached_tokens` on `/generate` or
`usage.prompt_tokens_details.cached_tokens` on Chat. For streaming Chat,
read the final usage event. To diagnose a zero, send the same multi-token
request twice in sequence with a stable salt and compare the counters
above. An empty salt bypasses the cache even when automatic reuse is on.

Each idle slot retains one prompt branch with up to four snapshots.
The long Tensor Core layout with four or more slots keeps only the
latest snapshot per lane. Returning to BF16 clears long-tier prefixes. Reuse requires
identical leading token IDs, compatible graph widths and enough space
to continue in the same KV span. Exact repeats can reuse a full terminal
Tensor Core graph. For a short scalar tail, the server can restore up to
the penultimate token. It recomputes the output distribution and applies
the current sampling options. It never returns a cached answer.

A changed successor can invalidate an interior draft checkpoint. An
append after a terminal graph can rebuild its last draft group. Changes
near the beginning of the conversation or a graph-width boundary can
still make the entire request miss. For example, growing from 64 to 128
tokens changes the first graph. A 16,383-token prompt growing to 16,385
can reuse the first 8,192 tokens on the short Tensor Core tier.
Completed generated suffixes and active slots are excluded.
Image requests must match normalized BF16
patches and spatial positions. Encoding runs again on each request.
Entries are process-local and evictable. Tier changes clear them.
Engram row caching is independent of this setting.

### Tensor Core prefill

On two SM86 cards with CUDA peer access, `serve` and graph-based
`generate` select Tensor Core prefill by default. NVLink is preferred.
Use `--scalar-prefill` to select the scalar path, or set
`tensor_core = false` under `[server]` for the server. The explicit
`--tensor-core` switch re-enables it. The host transport uses scalar
execution. The eager diagnostic path stays scalar.

The first graph covers 64 to 8,192 tokens in the short tier and 64 to
1,024 in the long tier. The largest fitting power of two runs first.
After a wide graph, an aligned 32-token block can also use Tensor Cores.
Standalone prompts below 64 tokens and tails below 32 use scalar graphs.
Wide prefill includes
the draft KV repair needed by MTP. The first use of a width after startup
or a tier change includes CUDA graph capture. A large chunk can delay a
concurrent decoder or cancellation until the next scheduling boundary.
Use `/server_info` to check the current mode and measure actual usage.

| Field | Interpretation |
|---|---|
| `tensor_prefill_rows` | Maximum active Tensor Core width. Zero means scalar. |
| `tensor_prefill_tokens` | Cumulative tokens actually processed in wide graphs |
| `engram_capacity_mib` | Maximum hot row payload per device inside the KV pool |
| `engram_hot_mib` | Active row payload per device inside the KV pool |
| `engram_hot_auto` | Whether automatic budgeting was requested |
| `engram_hot_extra_mib` | Additional allocation on each GPU in device order |
| `engram_device_rows` | Combined packed GPU capacity after tags. Zero when using CPU lookup. |
| `engram_format` | Host row source and cache format, `bf16` or `fp8` |
| `engram_host_capacity_rows` | Maximum number of host rows, capped at the checkpoint table size |
| `engram_compressed_bytes` | Actual compressed BF16 payload, zero when compression is inactive |

The regular INT4/INT5 weights, selected engram source, KV selection
and FP32 accumulation policy stay in place. Tensor Core projection
and reduction order can affect logits and sampled text. See
[the paired measurements](RESEARCH.md#paired-quality-results) for observed differences.

When `--long-kv` is enabled, the 8,192-row plan borrows 2,671 MiB of
the unused backing store on each card. This leaves **670 MiB per
card** before optional reservations. Preparing the prefill matrices
uses another 484 MiB. A staged BF16 window uses 32 MiB more at this
width. With both enabled the server reports 154 MiB of spare capacity
and zero hot rows because staging requires `hot_mib = 0`. Fixed budgets are
capped automatically. NVLink sharding can hold up to 1,340 MiB
of distinct GPU rows inside this pool. Switching to long KV releases
the hot cache completely. Short-only Tensor Core runs reserve a
backing allocation for prefill even without long requests. The long
layout supports eight active lanes by sharing temporary verification
space across serial MTP calls.

## Engram storage

Set `engram_format` at the top level of the TOML configuration. Omitting
it selects `"bf16"`. An unknown value or missing required checkpoint
causes an error. The engine never switches sources to handle a miss.

| Format | Source | Host bytes per row | Rows per MiB | Full payload |
|---|---|---:|---:|---:|
| `"bf16"` | Explicit `engrams` directory or BF16 table inside `model` | 256 | 4,096 | 38.15 GiB |
| `"fp8"` | Bundled E4M3FN shards at `model` | 128 | 8,192 | 19.07 GiB |

For BF16, an explicit `engrams` path takes precedence. It may name the
original BF16 checkpoint or an [extracted table](../README.md#copy-the-bf16-table-to-a-second-drive).
Omit that key to read the embedded rows of a
[combined checkpoint](../README.md#checkpoints).
An empty path is invalid. The stock QAT directory alone cannot supply
original BF16 rows. The combined directory has no FP8 scale or packed table.

FP8 ignores the `engrams` path. It uses the checkpoint's scale to
expand selected rows to BF16 on the host. Both modes deliver 16 BF16
rows per token to the GPU. Changing the source can change predictions.
It is independent of KV precision, prefix reuse and GPU hot row layout.

Set a host row payload budget with `cache_mib` or `--cache-mib`. The
engine allocates up to the table size and keeps the checkpoint as
backing storage. For example, a 256 MiB budget holds 2,097,152 FP8
rows. A miss reads the requested row from the checkpoint and can
evict a less recently used row. The budget is explicit. Lower it
on machines with less free RAM before starting the server.

Partial caches use eight-way sets with LRU replacement. Tags and ranks
cost one byte per row for large caches and four bytes per row for
smaller caches.
`--warm` fills the cache with consecutive checkpoint rows. With FP8,
`cache_mib = 19532` has room for the entire table. Verify that
`/server_info` reports `engram_format` as `fp8` and
`engram_host_capacity_rows` as 160003584 for this configuration.
That field reports capacity even before rows have been loaded. After
a full `--warm`, check that `cordite_engram_host_hits_total` increases
while `cordite_engram_host_misses_total` stays at zero during generation
with GPU hot rows disabled. These counters are independent of prompt
prefix reuse.
Allow for the metadata and other allocations in the
[memory budget](DEPLOYMENT.md#ram-and-vram).

### Lossless BF16 host cache

**Lossless CPU compression is the default for a full-budget warm BF16
cache.** Use these top-level options with `--warm` and set `hot_mib = 0`
under `[server]`. The [memory guard](DEPLOYMENT.md#ram-and-vram)
still applies. Keep the original BF16 source accessible for startup.

~~~toml
engram_format = "bf16"
cache_mib = 27136
~~~

This mode packs all 160,003,584 rows in host memory at startup.
It expands each requested row into the usual BF16 input buffer on CPU.
The checkpoint, GPU arithmetic and KV format stay unchanged. The
original table measured 26.277 GiB packed, including exceptions. A
different checkpoint can exceed the available exception space. If that
happens startup fails before serving. Set `engram_compress = false`
above `[server]` to restore the partial cache. In the
[paired HTTP test](BENCHMARKS.md#lossless-bf16-cache), startup took
about one minute longer and fresh prefill improved by 28%.

The option only activates with the maximum 27,136 MiB payload and
warmup. Smaller budgets and launches without warmup retain the ordinary
RAM cache with disk backing. FP8, a nonzero GPU cache (including
`"auto"` and `"device"`), `engram_protect = true` or an explicit
`engram_profile` also preserve their existing storage policies by
default. The effective `--hot-mib` override takes precedence over TOML.
Explicit `engram_compress = true` overrides row protection and profile
hints, rejects FP8 and requires an inactive GPU cache when enabled.
Check
`engram_compressed_bytes` in `/server_info` for the actual payload,
or zero when inactive. An active full table skips row replacement,
warmup hints and speculative disk reads. GPU prompt staging can still
operate. See the [codec measurements](RESEARCH.md#lossless-bf16-rows)
and the [inference comparison](BENCHMARKS.md#lossless-bf16-cache).

### BF16 prefill I/O

A manual TOML with this field omitted uses `engram_io = "legacy"`.
Automatic BF16 serving selects `stream` at depth 1,024 and enables staging
and prefetch for peer Tensor Core prefill with GPU row caching off.
The full compressed cache skips disk prefetch. The defaults in the
following table refer to manual TOML. For a host cache that
covers part of the BF16 table, try these **top-level** settings before
`[server]`. Keep `hot_mib = 0` inside the server section for this test.

~~~toml
engram_format = "bf16"
engram_io = "direct"
~~~

Install the optional `liburing-dev` headers and library before configuring
CMake. Set `-DCORDITE_URING=OFF` to build without them. No change to the
checkpoint or filesystem is required. Test with your storage and kernel
before selecting a default.

| Setting | Effect |
|---|---|
| `engram_io = "batch"` | Plan row addresses from the prompt. Sort and coalesce unique misses within a wide prefill graph. Issue buffered reads through io_uring. |
| `engram_io = "direct"` | Use the same plan with a separate read-only direct-I/O descriptor and 512-byte aligned ranges. This can reduce storage traffic for random misses. |
| `engram_io = "stream"` | Use direct reads and refill free slots while other reads are still in flight. Experimental. |
| `engram_read_depth = 1024` | Increase the per-queue limit from 256 reads to 1,024. Both sizes work with all three planned readers. The larger queue adds about 9 MiB of host scratch per queue. |
| `engram_prefetch = true` | Start the first uncached tile at request admission after prefix matching. Requires `stream`, Tensor Core prefill, GPU peer access and `hot_mib = 0`. Experimental and off by default. |
| `engram_stage = true` | Stage upcoming BF16 prompt rows in VRAM and run the first layer while gathering the initial batch. Requires a batched reader, Tensor Core prefill, GPU peer access and `hot_mib = 0`. Experimental and off by default. |
| `engram_protect = true` | Promote reused rows into up to four protected slots per eight-way set. Costs one additional byte per set. New rows enter the remaining slots. |
| `engram_profile = "public.ids"` | With `--warm`, load the listed rows after normal sequential warmup. When protection is enabled, promote the hints as reused rows. |
| `engram_first_rows = 1024` | Start server Tensor Core prefill with smaller graphs so that the next gather can overlap GPU work earlier. Allowed values are 0 (default), 512, 1024 and 2048. **Can change floating-point rounding and generated answers.** |

Planning applies to wide host-fed graphs. GPU row caching uses its own
gather path. Scalar decode, narrow tails and FP8 keep their existing
readers. A million-token address plan and its token copy can cost about
68 MiB in addition to batch scratch space. If liburing or kernel support
is unavailable, grouped reads use the ordinary worker pool. A failed
direct read disables the affected ring. Demand reads retry the batch
or streaming gather with buffered I/O. A failed speculative read is
discarded and the demand gather handles the misses. Short or failed
fallback reads are errors.
Compare `cordite_engram_uring_reads_total` with
`cordite_engram_prefill_reads_total` in `/metrics` to check how many
planned block reads used the ring. Neither counter measures physical
device operations.

Early prefetch uses a separate ring and up to 8 MiB of row storage.
Allow about 12 MiB extra host memory at depth 256 or 21 MiB at 1,024.
Only one speculative tile can be pending across all slots. A separate
demand gather can run concurrently. Check
`cordite_engram_early_rows_total` for row positions supplied by the
early buffer, including duplicates. This count excludes unused reads.
Prefix hits and decode use their usual paths.

Staging keeps one upcoming batch in a rolling window on each GPU. The
short context tier reserves 32 MiB per device from the existing pool.
The long tier uses a 4 MiB window. The scheduler publishes up to 2,048
tokens per transfer without changing graph widths. On the host, allow
up to 64 MiB for the additional prompt index at maximum length, 8 MiB
of temporary indexing space and 16 MiB for repeated rows plus tags.
These figures are in addition to the address plan above. The standard
RAM cache remains available across requests. The optional staging path
does not change how generated tokens use it.

Check `cordite_engram_staged_tokens_total` for tokens uploaded by this
path and `cordite_engram_reused_rows_total` for repeated rows served
from its temporary host storage. Counts include speculative lookahead
that can be discarded when a request changes. They are separate from
cached prompt token counts.

To build a small warmup list, use representative **public** text.
The optional helper accepts up to 100,000 native token IDs, with each
line starting a new history. It keeps up to 32,768 recurring rows by
default. Row IDs are derived from text and can reveal usage patterns.
Keep the file private. The server never records requests to train it.

~~~sh
build/sm86/cordite encode --config local.toml < public.txt |
  python3 scripts/engram_profile.py --model data/combined --output public.ids
~~~

The file contains only row numbers. At startup the engine reads all
values from the configured checkpoint. Compare the [measured variants](BENCHMARKS.md#bf16-prefill-read-experiments)
on both new and repeated text.

### Automatic GPU row cache

For a three-tier cache on two NVLink peers, set these keys in the
existing server section or pass `--long-kv --hot-mib auto`.

~~~toml
[server]
long_kv = true
hot_mib = "auto"
~~~

The scheduler checks VRAM first. Missing rows come from the RAM
cache or, on a host miss, from the checkpoint file. This works with
either engram format. GPU rows hold the expanded BF16 bytes. RAM hits
are eligible for promotion even after full host warmup. A four-way
set chooses the least recently used transfer for replacement. Rows
needed by the same transfer stay pinned until both GPU input windows
are complete. GPU eviction needs no writeback.

Automatic mode uses the available short-context pool on both GPUs.
On NVLink, it also measures free VRAM after loading the model, graphs
and any vision encoder. Each GPU can add up to 2,048 MiB in 32 MiB
increments. The target reserve is 384 MiB on headless cards and
1,024 MiB where a display is active at startup or its status is unknown.
Growth leaves another 32 MiB of slack. The scheduler checks free memory
roughly every half second between cycles, including while idle. A GPU
below its reserve drops its extra allocation. Growth happens only at
idle, with a 30-second cooldown. Resizing clears the GPU directory.
The extra allocations are optional. A failed allocation leaves the
in-pool storage available.

Other applications can consume memory between checks. The reserve
cannot guarantee that an unrelated allocation will succeed. For a
shared workstation with large, sudden VRAM demands, use a numeric
budget to stay within the pool. Without NVLink the automatic mode
uses the mirrored pool alone. Long KV reclaims the entire GPU tier.

Use `/server_info` to inspect the active allocation. With sharding,
add twice `engram_hot_mib` to the sum of `engram_hot_extra_mib` for
the total MiB. Each MiB holds 4,096 rows and needs 32 KiB of host tags
in automatic mode. Compare deltas of `cordite_engram_hot_hits_total`,
`cordite_engram_upload_rows_total` and `cordite_engram_host_misses_total`
in `/metrics`. Repeated addresses within a transfer count as hits.
GPU promotion leaves the RAM budget unchanged. To reduce host memory,
lower `cache_mib` and measure the effect of the additional checkpoint
reads. Prefix caching is independent of all three tiers.

### GPU lookup for a full FP8 table

Set `engram_format = "fp8"` and `cache_mib = 19532` at the TOML
root. Under `[server]` set `long_kv = true` and `hot_mib = "device"`.
Start with `--warm`. This opt-in mode pins the existing 19.07 GiB
payload in RAM and maps it into both GPUs. Allow for driver overhead,
page tables and other allocations. It requires NVLink peer access.
For partial warmup, a smaller host cache, a different row format or
failed host registration, the server falls back to the automatic policy.
Check that `engram_device_rows` is positive to verify activation.

Each GPU uses part of the existing pool and any extra VRAM assigned
by automatic budgeting. One directory entry takes four bytes and
one packed row takes 128 bytes. Each rank owns a disjoint range of
slots. The embedding kernel hashes the token and its two predecessors,
checks GPU tags and expands a packed row with the same BF16 conversion
table as the host. On a miss the GPU reads the resident RAM row
directly. A contending warp can read the backing row without waiting
for a slot. The owner writes the expanded input to both ranks over
the peer link. The graph already joins both streams before layer one.

The host sends the preceding token IDs in existing step metadata.
No CPU row directory, separate row transfer plan or per-chunk host
wait is required in this path. During long KV, row lookup returns
to the host. When the short layout returns the GPU tags start empty.
The mapping stays registered for the runtime's lifetime.

GPU hit and fill counters are sampled between scheduler cycles about
twice a second. In this mode the upload counter counts mapped RAM reads,
including collisions. Allow a polling interval before reading deltas.
The GPU occupancy field counts populated slots. Use
`engram_device_rows` for capacity and avoid converting with the
BF16 row size.

### Optional execution settings

The [warm BF16](DEPLOYMENT.md#warm-bf16-profile) and
[measured FP8](DEPLOYMENT.md#measured-fp8-profile) configurations
combine several of these options. They apply to the HTTP server.
In manual TOML, `presence_top` and `group_decode` default to true.
The other booleans in this table default to false. See the
[profile comparison](PERFORMANCE.md#profile-switches) for automatic
serving and benchmark settings. Restart the server to change them. Measure each one separately with representative prompts. Check
[the single-stream test](RELEASE_CHECKS.md#single-stream-execution-check)
for the GPU comparison procedure.

| Key | Effect |
|---|---|
| `pool_only` | A mapped full FP8 table uses only the short-context pool for GPU rows. Check that `engram_device_rows` is positive. The separate automatic fallback for an incomplete or unmapped cache still allows extra allocations. |
| `prepare_prefill` | Prepare 304 MiB of mixer matrices and 180 MiB of attention input matrices per GPU in the short Tensor Core plan. This reduces the maximum in-pool row cache from 670 to 186 MiB per GPU. |
| `shard_draft` | With NVLink, store the original BF16 embeddings and their scalar draft projections across both GPUs. Remote token reads use peer memory. Without NVLink each rank retains a full original table. |
| `group_verify` | Group repeated experts across the two to five target positions of a speculative step when using expert parallelism. This adds one collection kernel per layer. |
| `group_decode` | Defaults to true. Group repeated experts for four to seven independent rows as well. Eight rows use grouping regardless of this switch. |
| `batch_pair` | Defaults to false. Two ready decoders share a target-only graph and remain target-only. This can help unpredictable text and slow predictable output. |
| `presence_top` | Defaults to true. Apply presence alone in FP32 before the tile sort for greedy or top-k up to 32. Frequency or repetition penalties, tool callbacks and constrained steps can require full scores. |
| `draft_vocab` | Defaults to `"adaptive"`. Reduced modes capture two extra graphs per active KV layout. NVLink peers with enough spare VRAM can share projection work using a 256.25 MiB copy on GPU 1. See [decode scheduling](#decode-scheduling). |
| `stripe_mix` | Assign one warp per verification position in the same block. These warps use the same mixer weight row with separate accumulators. |
| `scan_index` | For scalar and speculative decode, keep the four index queries in registers and interleave the reductions across heads. |
| `batch_select` | Read eight stripes of sparse index scores at a time during exact selection in scalar and speculative decode. The policy for ties stays the same. |
| `direct_top` | Write the sorted per-tile shortlists into mapped pinned memory from the selection kernel. The host still waits for both GPUs before sampling. Full logits use their usual transfer. |

The prefill matrices and GPU engrams give up their space on a long
KV switch. Sharded token embeddings live in the weight allocation and
remain available in both tiers. All paths retain the complete target vocabulary
and the configured sampling policy.

### Fixed GPU row budgets

With `--long-kv` the server can reuse idle memory for short requests.
Use `--hot-mib 670` for a mirrored cache. The valid request range is
0 through 3,341 MiB per GPU. Zero disables it. The active ceiling depends
on the prefill plan. Check `engram_hot_mib` in `/server_info` after startup.
No additional device allocation is needed for row storage.

The long pool uses 6,336 MiB per rank and short KV needs 2,992 MiB.
With eight slots, the 16 staging windows use 2 MiB and the transfer
buffer takes 132 KiB. The scalar fallback has 3,341 MiB per GPU for
rows. Tensor Core prefill uses 2,671 MiB of that space. Mirroring
keeps the same rows on both cards and may duplicate the host cache.
Host tags use 32 MiB per GiB of mirrored rows. Switching to long KV
clears the tags and reclaims the space.

When hot rows are enabled, wide graphs assemble groups of 32 tokens
in their input buffer before launch. With hot rows disabled, the
server can fetch the next chunk from the host while the current graph
runs. Measure both settings on representative requests.

In mirrored mode, during scalar 32-token prefill chunks, the scheduler looks up the 512 row addresses needed by the next chunk while the current CUDA graph runs. Matches use existing GPU rows. Misses go through host RAM and then the original checkpoint. Each rank receives a packed upload of missing rows and a small index table. Conflicting addresses in one transfer bypass the direct-mapped slot to keep the earlier references valid. A separate window keeps each assembled chunk safe from eviction by another request. Small tails, decode, speculative verification and long-tier prefill retain the ordinary host path. The hot tier is independent of prompt prefix reuse. It contains only checkpoint rows. Counters include coalesced repeated addresses in the same chunk.

### Optional NVLink sharding

To give short requests up to 1,340 MiB with Tensor Core prefill or 6,682 MiB with scalar prefill of unique BF16 rows across two
cards, use the following options on the native server. Start with a small
RAM payload and check the active mode.

~~~sh
scripts/guarded.sh build/sm86/cordite serve --config local.toml --port 5100 \
    --slots 8 --long-kv --vision --cache-mib 128 --hot-mib 670 --shard-hot
~~~

The equivalent TOML settings under `[server]` are `long_kv = true`,
`hot_mib = 670` and `shard_hot = true`. Leave out the sharding option
and set `shard_hot = false` to return to mirrored caching. For a system
without confirmed NVLink peer access, including forced host transport,
the server falls back to mirroring when the short pool has room.
With no long backing allocation or while running long KV the GPU cache
is inactive. No new row storage is allocated on either card.

Read `/server_info` after startup and after changing tiers.

| Field | Meaning |
|---|---|
| `engram_hot_mib` | Active in-pool storage per GPU, zero when off |
| `engram_hot_sharded` | Whether rows are split between cards |
| `engram_shard_rows` | Unique GPU rows held across both cards, zero outside sharded mode. Divide by 4,096 for MiB. |

Rows already in RAM stay there. On a miss, the scheduler looks for an
empty entry in an eight-way set and can try a second set on the opposite
GPU. Once placed, a row stays on that card until a KV layout change or
restart. Full sets spill to the ordinary host LRU. The owner uploads
each missing row once and writes the assembled bytes into both cards'
temporary input windows over the peer link. These windows keep a
pending chunk independent of other requests. The shards cover short
prefill, tails, decode and speculative verification. In this mode the
hot hit and upload counters include those passes. An upload can come
from RAM. It does not necessarily indicate a checkpoint read.

`--warm` still fills only the host cache. GPU shards start empty and
fill on demand, including after a return from long KV. Early traffic
can occupy GPU slots for the rest of that interval. Sharding trades
some staging work on decode for fewer repeated checkpoint lookups.
Its capacity is an upper bound, and its speed depends on input reuse
and how much of the checkpoint the OS already holds.

Try `--hot-mib 0` as a control. The [mirrored and sharded comparison](RESEARCH.md#mirrored-or-sharded-gpu-rows) reports rates for repeated prompts. A high device hit rate alone does not guarantee higher throughput.

## Verification and rollback

For an existing server, use the [serial HTTP checks](RELEASE_CHECKS.md#accuracy-checks-on-a-running-service).
They wait for idle queues and reuse the loaded model. The following
separate tests load their own weights. Build their executables first.

~~~sh
cmake --build --preset sm86 --target cordite check_protocol check_resident check_vision check_hot -j 1
~~~

Use the following checks separately in a private idle window. Optional tests require Pillow, NumPy, PyTorch and safetensors. All requests use synthetic data. Do not redirect the raw check_hot or check_vision output to a terminal. The Python checks consume it in memory.

~~~sh
build/sm86/check_protocol local.toml
scripts/guarded.sh build/sm86/check_resident local.toml
scripts/guarded.sh python3 tests/vision.py build/sm86/check_vision local.toml
scripts/guarded.sh python3 tests/hot.py build/sm86/check_hot local.toml
scripts/guarded.sh python3 tests/hot.py build/sm86/check_hot local.toml --reverse
scripts/guarded.sh python3 -u tests/api.py build/sm86/cordite local.toml 128 1024
# The following tests require two NVLink peers.
scripts/guarded.sh python3 tests/hot.py build/sm86/check_hot local.toml --pressure --reverse
scripts/guarded.sh python3 tests/hot.py build/sm86/check_hot local.toml --shard-hot
scripts/guarded.sh python3 tests/shards.py build/sm86/cordite local.toml --reverse
scripts/guarded.sh python3 -u tests/api.py build/sm86/cordite local.toml 128 3341 --shard-hot
~~~

Each API check launches and reaps its own loopback server. Its two numeric arguments select host and hot payloads in MiB. Values above 128 MiB enable host warmup in this test. The check uses a random temporary API key. No external search is performed.

Use the [deployment guide](DEPLOYMENT.md) for the systemd service,
readiness checks and rollback steps. The binary never edits the
checkpoints or the existing service.
