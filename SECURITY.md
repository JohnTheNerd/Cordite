# Security and privacy

This development server is intended for a trusted group of callers.
The example binds to loopback. There is no native TLS, per-user permission
system, rate limiter or persistent conversation database. Keep the listener
private. For remote clients use an authenticated TLS proxy, restrict network
access and set `require_key = true` with a private `CORDITE_API_KEY`.
Keep credentials out of commands, client examples and version control.
The shared waiting threshold protects scheduler capacity. Apply
per-client limits at the proxy as needed. Propagate disconnects and
allow for the cost of prefill and possible replay when setting timeouts.
Without a client output ceiling, a request can run until context fills.

A shared API key covers every route, including health, metrics and
cancellation. A cache salt controls prefix matching. It is not authentication.
Do not share a salt across tenants. Keep `prefix_cache = false` on shared
services and isolate namespaces at a trusted proxy. With automatic reuse
enabled, callers omitting the salt can infer a matching prefix from
timing or usage counters. Running, waiting and paused jobs and eligible cache entries
can remain in process memory. The native server does not log request or
response bodies. Proxies, clients and OS diagnostics have independent
retention policies. The sample service disables core dumps.

The [automatic download](docs/CLI.md#automatic-serving) contacts the
public Hub over HTTPS. Cordite checks new blobs against a pinned manifest
and trusts existing cache contents after path and size checks. Restrict
cache write access to trusted users. Set `HF_HUB_OFFLINE=1` to require
cached weights or use an explicit local checkpoint. Neither option turns
off separately configured HTTP features such as remote images.

Use trusted checkpoint files. Keep remote image retrieval disabled unless
needed. An image host allowlist can grant access to private addresses.
Built-in search requires explicit configuration and an eligible request.
The generated query can contain sensitive context and can incur charges.
Client-defined functions are executed by the client. Validate tool calls
and arguments before allowing side effects.

The [live checks](docs/RELEASE_CHECKS.md#accuracy-checks-on-a-running-service)
use synthetic and benchmark requests. Keep the service key in the
environment and review reports before sharing them. Reference dumps
and benchmark inputs can contain text or recoverable token IDs.

Report sensitive issues privately to the repository maintainer using
the hosting platform's private reporting channel if available. Never
paste real keys, prompts, tool results, binary traces or private model
paths in public reports. Use synthetic reproductions.
