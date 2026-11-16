# hiro-ai — Python SDK

A typed client for your Hiro workspace's agents, plus `hiro generate`, which writes a
module with one handle per agent so an editor (or an AI coding tool) can see which
agents exist and what they return without a network call.

```bash
pip install hiro-ai
export HIRO_API_KEY=hiro_sk_...
hiro generate --out hiro_generated.py
```

```python
from hiro_generated import support_bot

answer = support_bot.ask("do you ship to Canada?", user="u_123")
if answer is not None:                  # None when the run paused for human input
    print(answer["answer"])
```

Every handle carries the agent's **id**; the slug only ever names the Python
attribute, so renaming an agent in the console never silently retargets a call. Commit
the generated file — it is what makes the agent surface reviewable in a diff.

The distribution is `hiro-ai`; the import package is `hiro_ai`. They differ because
PyPI already serves an unrelated project that installs top-level `hiro`, and two
distributions owning one package silently overwrite each other.

## Building agents from your coding agent

Connect your coding tool from the console: open **Dev space › Connect a coding tool**, pick
your tool and copy its command. For Claude Code that is:

```bash
claude mcp add --transport http hiro https://api.xiakra.com/v1/mcp
```

Then run `/mcp` in Claude Code, choose `hiro` and choose *Authenticate*. Your browser opens a
Hiro approval page where you pick the workspace, what the tool may do, Test or Live data and
how long access lasts. There is no API key to paste, and you can change or remove the
connection at any time on the same page. Cursor, VS Code, Codex, Windsurf and Claude.ai have
their own tab there.

### With an API key (CI and scripts)

Where there is no browser to sign in with, register the server with an API key instead. One
command registers this workspace's MCP server with whichever coding agents you have
installed:

```bash
export HIRO_API_KEY=hiro_sk_...     # scopes: mcp:control:read mcp:control:write devspace:write
hiro mcp configure                  # or: uvx --from hiro-ai hiro mcp configure
```

Detected hosts are registered; the rest are skipped. Supported: **Claude Code**,
**Cursor**, **Codex**, **VS Code**, **opencode**, **Windsurf**. Re-running is a no-op, so
it is safe as step one of a README.

```bash
hiro mcp status                     # what is registered where; never prints your key
```

Then, in your editor: *"create a Hiro agent that triages support email, then wire it into
this repo."* The agent gets `hiro_discover_capabilities` to find real module and tool keys,
`hiro_create_agent` / `hiro_update_agent` to build one, and `hiro_scaffold_client` to write
the calling code into your project.

New agents are created as **drafts** — nothing serves traffic until you publish it.

> `configure` writes your API key into each host's config file (for example
> `~/.cursor/mcp.json`) and prints every file it touched. Those files are secrets: do not
> commit them. Give the key exactly the scopes `mcp:control:read mcp:control:write
> devspace:write`: one key then serves Claude Code (reading and building agents, and editing
> Dev space tools) and `hiro tools` below, and nothing else.
>
> **Codex is the exception.** It has no inline-header option — it reads the token from an
> environment variable — so its config holds no secret and is not named in that warning.
> Export `HIRO_API_KEY` in the shell that starts Codex, or the server is registered but
> unauthenticated. `configure` prints this reminder; `codex mcp list` should show
> `Auth: Bearer token`, not `Unsupported`.

## Build a custom tool

When no built-in tool does what your agent needs, write one in Python. A Dev space project
holds one tool: a function in `main.py` marked with `@tool`. Hiro runs it in a sandbox and
makes every web request on its behalf, so the code only reaches the websites it declares
and never sees a secret value. The code may import the Python standard library,
`hiro_ai.tools` and its own project files, nothing else.

`hiro tools` works on the same files as the console editor and Claude Code. It needs an API
key with the `devspace:write` scope; the key below also serves `hiro mcp configure`.

```bash
export HIRO_API_KEY=hiro_sk_...     # scopes: mcp:control:read mcp:control:write devspace:write
```

### 1. Start a project

```bash
hiro tools init "Weather" --template web_api     # templates: blank, web_api, calculator
cd weather
```

This creates the project in your workspace and writes its files, plus:

- `.hiro/project.json`: the project id and the revision of every file at the last sync.
  It holds no secret and ignores itself (`.hiro/.gitignore`).
- `.gitignore` (only if the folder has none) listing `.env` and `__pycache__/`.

To work on a project someone already created, attach to it instead:
`hiro tools init --project <project-id> --dir weather`.

### 2. Write the tool

Replace `main.py` with a tool that calls a declared website with a secret:

```python
"""Current weather for a city, from OpenWeatherMap."""

from hiro_ai.tools import Context, ToolError, tool


@tool(
    name="current_weather",
    description="Current weather for a city.",
    hosts=["api.openweathermap.org"],
    secrets={"OPENWEATHER_KEY": ["api.openweathermap.org"]},
)
def current_weather(ctx: Context, city: str, units: str = "metric") -> dict:
    """Current weather for a city.

    Args:
        city: City name, for example "Manila".
        units: metric or imperial.
    """
    response = ctx.http.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"q": city, "units": units, "appid": ctx.secret("OPENWEATHER_KEY")},
    )
    if response.status == 404:
        raise ToolError(f"No city called {city}.")
    response.raise_for_status()
    data = response.json()
    ctx.log(f"Got the weather for {data['name']}.")
    return {
        "city": data["name"],
        "temperature": data["main"]["temp"],
        "conditions": data["weather"][0]["description"],
    }
```

What each part does:

- `hosts` lists every website the code may call (`*.example.com` covers subdomains). Only
  `https://` is allowed and redirects are not followed.
- `secrets` names each secret and, optionally, the hosts it may be sent to.
  `ctx.secret("OPENWEATHER_KEY")` returns a placeholder, not the value; Hiro swaps the value
  in as the request leaves and masks it in anything that comes back.
- The arguments after `ctx` become the tool's inputs, typed by their annotations (`str`,
  `int`, `float`, `bool`, `list`, `dict`), described by the docstring's `Args:` section.
- The return value must be JSON. Raise `ToolError("...")` to fail with a message the agent
  reads. `ctx.log(...)` lines show up in every run's output.

`@tool` returns your function unchanged, so you can unit-test it with any fake `ctx`.

### 3. Run it locally

```bash
echo 'OPENWEATHER_KEY=your-openweathermap-key' > .env
hiro tools run --args '{"city": "Manila"}'
```

```
Running locally: web requests go straight from this machine, still only to the hosts ...
Result:
{
  "city": "Manila",
  "temperature": 31.2,
  "conditions": "scattered clouds"
}
Logs:
  [info] Got the weather for Manila.
Web requests:
  1. GET https://api.openweathermap.org/data/2.5/weather?q=Manila&units=metric&appid=%7B%7Bsecret%3AOPENWEATHER_KEY%7D%7D -> 200 in 412 ms
Finished in 420 ms.
```

A local run executes `main.py` in this Python process. `ctx.http` calls the website
directly from your machine, with the same limits as on Hiro: https only, declared hosts
only, each secret only to its hosts. Secrets come from `HIRO_TOOL_SECRET_<NAME>`
environment variables or from the project's `.env` (`NAME=value` or
`HIRO_TOOL_SECRET_NAME=value`; the environment wins). `.env` is a hidden file, so it is
never pushed. Use `--args-file args.json` for longer inputs. The standard-library-only
import rule is not enforced locally; Hiro checks it when you push and on every server run.

### 4. Push

```bash
hiro tools push
```

`push` sends every file whose content changed since the last sync, and deletes files you
removed, all in one step. Each file carries the revision it was based on. If someone
changed one of those files in the console editor or through Claude Code since then, the
whole push is refused and nothing is overwritten:

```
Push refused. These files changed on the server since your last sync:
  main.py: changed on the server (now at revision 12)
Nothing was pushed. Run hiro tools pull, merge, then push again.
```

`hiro tools pull` brings down changes made elsewhere. It will not overwrite a file you
edited locally since the last sync; it lists those and writes nothing. Copy your edits
aside, run `hiro tools pull --force` to take the server's version, merge, and push.
`hiro tools push --force` replaces the server's files with yours instead.

Only `.py`, `.md`, `.txt` and `.json` files are pushed. Hidden files (`.env`, `.hiro/`),
`__pycache__/` and virtualenv folders stay on your machine. After a push the CLI prints any
problem Hiro found in `main.py` (an undeclared import, a missing `@tool`) and a console link.

### 5. Test it on Hiro and turn it on

Open the console link `push` printed (`<console>/dev-space/<project-id>`):

1. **Secrets:** set `OPENWEATHER_KEY`. Secrets are set only in the console, never through
   an API key, and the console never shows a value again.
2. **Test:** run the tool with sample arguments. It runs in Hiro's sandbox in test mode,
   and the output lists every web request it made, with secrets masked.
3. **Save a version**, run a passing test on it, then **turn it on**. The tool then appears
   on the Tools page and can be given to agents.

To test on Hiro from the terminal, `hiro tools run --remote --args '{"city": "Manila"}'`
pushes first, then runs the project in the sandbox with the secrets set in the console.

### 6. Edit it from Claude Code

A coding tool connected from the console with *Edit Dev space tools and run their tests*
allowed, or registered with `hiro mcp configure` (above), gets the Dev space tools:
`hiro_devspace_list_projects`, `hiro_devspace_list_files`, `hiro_devspace_read_file`,
`hiro_devspace_write_file`, `hiro_devspace_delete_file`, `hiro_devspace_create_project`
and `hiro_devspace_run_test`. Ask it to *"add a `forecast_days` argument to the weather
tool and test it"*. Each write carries the revision Claude Code read, so it can never
overwrite an edit made in the browser; changes appear live in an open console editor. The
read tools need `mcp:control:read`, the write tools and test runs `mcp:control:write`, and
`hiro tools` needs `devspace:write`, which is why the one key carries all three. Run
`hiro tools pull` afterwards to bring Claude Code's edits into your folder.

## Test your agent: `hiro test`

Write conversation tests as `.agenttest.yaml` files next to your code and run them from your
machine or CI. Hiro judges every reply (text checks, tool checks, an AI reviewer, an AI customer
for multi-turn chats) and shows each run in the agent's Quality > Conversation tests page.

```yaml
# tests/greets.agenttest.yaml
test: Greets a new customer and offers help
steps:
  - say: Hi there!
  - check:
      mentions: help
      critic: Explains what it can help with in a friendly way
  - customer: A shopper who wants to exchange shoes for a bigger size
    turns: 2
repeat: 3
must_pass: 2
```

```bash
export HIRO_API_KEY=...                       # a key that may manage agents
hiro test run tests/ --agent <agent-id>      # a hosted agent: Hiro runs it
hiro test run tests/ --agent <agent-id> --driver openai --url http://localhost:8000/v1
hiro test run tests/ --agent <agent-id> --driver http --url https://my-agent.test/chat --reply-field data.reply
hiro test run tests/ --agent <agent-id> --driver command --command "python my_agent.py"
hiro test validate tests/ --agent <agent-id>
```

- `--driver openai | http | command` drives an agent that runs outside Hiro: the CLI sends each
  message to it and posts the reply back, and Hiro never calls your agent itself. Each request
  carries `traceparent` and `OATP-Test-Run` headers (`HIRO_TEST_RUN` for a command).
- Tool checks need the agent to report its calls (`tool_calls` in the reply); otherwise they are
  reported as "not checked", never passed.
- A file's `test:` name is its identity: running again updates that test instead of adding one.
- `--junit FILE` and `--ctrf FILE` write reports for CI. Exit code 0 when every test passed
  (flaky counts as passing), 1 when one failed, 2 for a usage or file problem.

### From code: `agent.agent_tests`

The same routes the CLI uses, with typed results (`AgentTest`, `AgentTestRunDetail`, ...).
Saving, running, drafting and overruling need an API key with `manage_agents`.

```python
tests = client.agent(agent_id).agent_tests

check = tests.validate(source)                    # {"valid", "errors", "spec"}; saves nothing
test = tests.create(source)                       # or tests.update(test_id, source)
run = tests.run(test["id"], trials=1)             # 202, "queued": poll for the verdict
detail = tests.get_run(run["id"])                 # trials, conversations, checks, findings
tests.runs(test["id"], limit=5)                   # newest first
tests.run_all(tag="smoke")

# An agent that runs outside Hiro: Hiro hands you each turn and does the judging.
def answer(turn):
    reply = my_agent.chat(turn["messages"])       # the whole chat so far
    return {"reply": reply, "tool_calls": None}   # None: tool checks are skipped, not passed

detail = tests.run_external(test["id"], answer)

tests.draft({"from": "describe", "text": "Books a table and confirms the time"})
tests.draft({"from": "suggest"})                  # or {"from": "conversation", ...}
tests.publish_check()                             # must-pass tests vs the current draft
tests.overrule(run["id"], {"trial": 1, "check": 0, "right": True})  # an AI check was wrong
```

`AsyncClient` has the same methods, awaitable; its `run_external` takes an `async` answer.

## Agent spec: export, import, validate

Every agent can be written out as one versioned document, `apiVersion: hiro.ai/v1`, in YAML
or JSON. The same format is used for import and for Marketplace listings, and it never
carries a credential: header values become `{{credential:...}}` placeholders. The full
reference is at https://docs.hiro.ai/reference/agent-spec/.

```python
from hiro_ai import Client

with Client() as client:
    exported = client.agent("<agent id>").spec.get(format="yaml", source="draft")
    open(exported["filename"], "w").write(exported["document"])

    checked = client.agent_specs.validate(exported["document"])
    imported = client.agent_specs.import_spec(exported["document"])
    print(imported["agent"]["id"], [item["label"] for item in imported["checklist"]])
```

`agent.spec.diff(document)` previews what saving a document as the draft would change and
`agent.spec.save_draft(document)` stages it; publishing stays explicit. An agent bought on
the Marketplace answers 403 `agent_sealed`: you can run and change your copy, not export it.

From the command line (`HIRO_API_KEY` must be allowed to manage agents for `import`):

```bash
hiro agents export <agent-id> --format yaml --out support.agent.yaml
hiro agents validate support.agent.yaml
hiro agents import support.agent.yaml --no-sample-documents
```

`hiro agents publish <agent-id>` publishes the agent's draft. When the agent has release
rules it starts a release check, waits for it, then publishes; `--override-reason "..."`
publishes even if a blocking rule failed, and the reason is saved on the version.
`hiro agents deploy support.agent.yaml [--agent <id>] [--publish]` imports the spec as a new
draft agent, or saves it as the draft of `--agent`, and publishes it with `--publish`.
Exit codes: 0 published, 1 refused by the release rules or readiness, 2 usage or network error.

### Deploying with no console steps

An imported agent is a draft and its HTTP tools start off. One command takes it to a live
agent a live key can run:

```bash
export HIRO_API_BASE=https://staging-api.xiakra.com   # required: there is no default host
export HIRO_API_KEY=...                               # a key that may manage agents
export PLANNER_IDENTITY_SECRET=...                    # from your secret store, never a file
hiro agents deploy planner.agent.yaml --tools planner.tools.json --publish --activate
```

`planner.tools.json` names, for each HTTP tool to turn on, the arguments of its test call and
the environment variable holding its `identity_secret`:

```json
{"lookup_call": {"args": {"id": "42"}, "secret_env": "PLANNER_IDENTITY_SECRET"}}
```

The steps run in the order the server requires, and the first failure stops the deploy:

1. The spec is imported as a draft (or saved as the draft of the agent the file is tracked as).
   A tool key that clashes with an existing tool is renamed (`lookup_call_2`); the tools file
   still uses the spec's key, and the renamed tool is the one turned on.
2. Each listed tool gets its `identity_secret` from the named variable, is tested with a real
   call using `args`, and is turned on only if that test passes. Publishing refuses an agent
   whose chosen tools are off, and a published version keeps only tested tools.
3. The draft is published, under its release rules.
4. The agent is set active, so a live key no longer gets `409 agent_not_active`.

The secret is read from the environment and never printed. The server stores it encrypted
and only ever returns `***`. The tools file holds no secret, so commit it with the spec.
The same steps one at a time:

```bash
hiro agents enable-tool lookup_call --args '{"id": "42"}' --secret-env PLANNER_IDENTITY_SECRET
hiro agents publish <agent-id>
hiro agents activate <agent-id>
```

A tool's header credentials (an `Authorization` header, say) are still set in the console.

### Keeping spec files in sync with the published agent

A spec file has no agent id in it, so `hiro.agents.json` (next to where you run the CLI, or
`--manifest PATH`) records which file is which agent. `export --out` and `deploy` add the file
to it; commit it alongside the specs. It holds no secret.

```bash
hiro agents export <agent-id> --format json --out agents/summarizer.json   # starts tracking
hiro agents sync            # rewrite every tracked file from its agent's published version
hiro agents sync --check    # write nothing; exit 1 if any file is behind (for CI)
```

`sync` exports each agent's `live` version (`--source draft` for the draft) in the format the
file's extension names, and writes only files whose text changed. A file edited by hand since
the last export, deploy or sync is left alone and reported: deploy it, or pass `--force` to
replace it. A tracked file deploys back to the same agent, so `hiro agents deploy <file>`
updates it instead of importing a copy; `--agent` still overrides that.

## Generating

`hiro generate` reads your workspace manifest and emits one module: a `TypedDict` per
agent's `output_schema`, a row type per agent-owned table, a handle per agent, and a
`hiro` root that collects them. Re-run it after changing an agent's schema and mypy
fails on every call site that no longer matches.

```bash
hiro generate                           # writes hiro_generated.py
hiro generate --out api.py              # somewhere else
hiro generate --check                   # CI: non-zero when the file is stale
```

## Runtime

```python
from hiro_ai import Client, AsyncClient

client = Client()                       # HIRO_API_KEY, HIRO_API_BASE, HIRO_PRODUCT
agent = client.agent("3f1a6c22-0f4e-4b5a-9c3d-2e6f8a1b4c5d")

agent.ask("hi")                         # the structured output, or None if paused
agent.run("hi")                         # the whole envelope, including the ids
agent.resume(ResumeTarget(conversation="c_1", thread="t_1"), "yes")

agent.knowledge.search("refunds")
agent.runs.list(limit=25, offset=50)    # every collection pages
agent.tables.rows("tbl_1").insert({"subject": "Damaged"})
agent.memory.add("prefers email", user="u_123")   # your own id, not a Hiro row id
```

### Capabilities

An agent carries two capability lists, and they are *not* interchangeable:
`enabled_modules` holds MODULE keys and picks how a turn is routed, `enabled_tools`
holds TOOL keys and picks what that turn can call. Each has its own catalog.

```python
client.catalog.modules()                # assignable as enabled_modules
client.catalog.tools()                  # assignable as enabled_tools

agent.capabilities()                    # {"modules": [...], "tools": [...]}
agent.set_capabilities(modules=["summarize"])          # tools left untouched
agent.set_capabilities(tools=[NO_TOOLS_KEY])           # grant no tools at all

agent.runtime_manifest(source="draft")  # what a release actually resolves to
```

`set_capabilities` is keyword-only on purpose. An omitted list is never sent, because
`enabled_tools: []` does not mean "no tools" — it means *every* tool.

`AsyncClient` has the identical surface with awaitables and `async for`.

One client keeps one pooled connection, so a hundred calls pay one TLS handshake. Close
it when you are done — or let a `with` block do it. Pass your own `httpx` client
(proxies, mTLS, a recorded transport) and the SDK will use it as given and never close
it, because its lifetime is yours:

```python
with Client() as client:                # client.close() / await client.aclose()
    client.agents.list()

Client(http_client=httpx.Client(proxy="http://localhost:8080"))
```

Transient failures are retried with exponential backoff and full jitter, honouring a
server's `Retry-After` when it sends one. Connection resets are retried too — but never
on a write the API does not deduplicate, because a lost response is not proof the run
did not already happen.

Each request waits at most 60 seconds (`timeout_s`, default `60.0`). A run that takes longer
raises a `HiroError`; raise the limit when you build the client:

```python
client = Client(timeout_s=300)
```

A read timeout on a run is not retried, because the run is most likely still executing and
the repeat could only be refused with a 409 (`idempotency_key_in_flight`). Instead the error
carries `error.idempotency_key`, the key that call sent, set when the client timed out
waiting or the API answered that 409 (it is `None` for every other failure). Call again with
it once the run has finished and the API returns the stored result without running it twice:

```python
try:
    result = agent.ask("long task")
except HiroError as error:
    if error.idempotency_key is None:
        raise
    result = agent.ask("long task", idempotency_key=error.idempotency_key)
```

Send the same message and options the second time. If the run is still going, the API
answers 409 again: wait a little and repeat. A connect failure, where the request never
left, is still retried automatically.

### Idempotency keys

The API replays the stored result when it sees the same `Idempotency-Key` twice (and
answers 409 while the first request is still running). The SDK sends the header on every
route that reads it:

| Route | SDK call | Key added for you, and retried | Your own `idempotency_key=` |
| --- | --- | --- | --- |
| `POST /v1/agent/invoke` | `run()`, `ask()` | yes | yes |
| `POST /v1/agent/resume` | `resume()` | yes | yes |
| `POST /v1/agents/{id}/workflow/execute` | `agent.workflow.execute()` | yes | yes |
| `POST /v1/documents/extract` | `agent.knowledge.extract()` | yes | no |
| `POST /v1/agent/stream` | `stream()` | no | yes |
| `POST /v1/chat/completions` | none (use an OpenAI client) | no | no |

On the first four the SDK makes up a key once per call and re-sends the same one on every
retry, so a lost response cannot run or bill twice. A stream is a single attempt and is
never retried: pass your own `idempotency_key=` and, if you repeat the call, the API
streams back only the stored `status`, `result` and `done` frames (no `token` frames), or
answers 409 while the first is still running.

```python
agent.resume(target, "yes", idempotency_key="order-4471-approve")
agent.workflow.execute({"message": "go"}, idempotency_key="nightly-2026-11-10")
for frame in agent.stream("hi", user="u_1", idempotency_key="turn-9"):
    ...
```

A run with `store=False` cannot carry a key (the API answers 422): the SDK adds none and
therefore never retries it, but a key you pass yourself is still sent so the mistake is
loud.

`client.isolated_agent(id)` is the same handle for an agent that partitions data per end
user: it refuses a run that arrives without a `user` rather than writing to the wrong
partition.

Anything the facade does not name is still reachable through the same transport:

```python
client.raw.get("/v1/agents?limit=100")
client.raw.post("/v1/agents", {"name": "Refund Bot"})
```

## Streaming

`stream()` yields the API's own named SSE frames — `status`, `token`, `thinking`,
`tool`, `needs_input`, `result`, `error`, `done`, plus `reasoning` (signed-in console
sessions only) and `suggestions` (after `result`, sometimes) — each carrying that frame's
payload. A stream starts with `status` and always ends with `done`; ignore a frame name
you do not know, because new ones may be added. The `result` frame holds the same
envelope `run()` returns, and a failure mid-stream arrives as an `error` frame
(`code`, `message`) rather than an exception. A stream is never retried automatically.

```python
for frame in agent.stream("where is order #4471?", user="u_123"):
    if frame.event == "token":
        print(frame.data["text"], end="")
    elif frame.event == "tool":
        print(f"[{frame.data['name']}]")
    elif frame.event == "result":
        print(frame.data["message"], frame.data["output"])   # output is None without a schema
```

## Stop, regenerate, edit and switch answers

The chat controls a user expects from a chat window. None of them is a new way to run
the agent: a regenerate or an edit moves the conversation onto a new branch and then
runs the ordinary `run()` or `stream()` on it, so every run option keeps its meaning.
Pass the same `user=` you run with; a browser or public key must always name the end
user.

```python
from hiro_ai import Client

client = Client()
agent = client.agent("3f1a6c22-0f4e-4b5a-9c3d-2e6f8a1b4c5d")
user = "u_123"

# 1. Stop a stream part way. The status frame carries the run id; stop() asks the
#    server to end the run, and the stream still finishes with a "result" frame whose
#    status is "stopped" and whose message is the partial answer, then "done".
stream = agent.stream("Write a long summary of our refund policy.", user=user)
received, stopped = "", False
for frame in stream:
    if frame.event == "token":
        received += frame.data["text"]
        print(frame.data["text"], end="", flush=True)
        if len(received) > 200 and not stopped:
            stream.stop()
            stopped = True
    elif frame.event == "result":
        print("\nstatus:", frame.data["status"])        # "stopped"
print("run:", stream.run_id, "kept:", stream.result["message"] if stream.result else "")
# Elsewhere, holding only the run id: agent.stop_stream(run_id)

# 2. Ask something, then read the conversation back. Only the active branch comes
#    back, and each turn lists its alternatives in sibling_ids.
first = agent.run("Where is order #4471?", user=user)
conversation = first["conversation_id"]
messages = agent.conversations.messages(conversation)
reply = messages[-1]
question = messages[-2]

# 3. Regenerate: a new answer to the same question, kept as a sibling of the old one.
again = agent.regenerate(conversation, reply["id"], user=user)
print(again["message"])

# 4. Edit: replace the question and answer the new wording.
edited = agent.edit(conversation, question["id"], "Where is order #4472?", user=user)
print(edited["message"])

# 5. Switch: show an earlier alternative. The first question now has two siblings.
turn = agent.conversations.messages(conversation)[-2]
print(turn["sibling_index"] + 1, "of", turn["sibling_count"])
branch = agent.conversations.switch(conversation, turn["sibling_ids"][0], user=user)
for message in branch["messages"]:
    print(message["role"], message["status"], message["content"][:60])
```

`regenerate_stream()` and `edit_stream()` do the same with a stream instead of a run.
`agent.conversations.regenerate()` and `.edit()` perform only the fork and return the
question to run (`message`, `conversation_id`), for a caller that runs it itself; the
same four calls are on `client.conversations`. A streamed answer's `result` frame may
carry `citation_check`, and its `message` and `citations` are then the corrected ones.
On `AsyncClient` everything is awaitable, and the streaming variants are awaited
before iterating: `async for frame in await agent.regenerate_stream(...)`.

## Webhooks

`construct_event` checks the signature in constant time *and* rejects a delivery older
than the tolerance — replay protection is not optional, so it is not a separate call.

```python
from hiro_ai import SignatureVerificationError, construct_event

def handle(request):
    try:
        event = construct_event(
            request.body.decode(),
            request.headers["x-hiro-signature"],
            request.headers["x-hiro-timestamp"],
            os.environ["HIRO_WEBHOOK_SECRET"],
        )
    except SignatureVerificationError:
        return Response(status=400)
    return Response(status=200)
```

Verify against the **raw** body. Parsing and re-serialising the JSON first changes the
bytes that were signed, and every delivery then fails.

A delivery is a `POST` over HTTPS with `X-Hiro-Signature: sha256=<hex>` (HMAC-SHA256 of
`<timestamp>.<raw body>`) and `X-Hiro-Timestamp` (Unix seconds). The body is
`{"id", "event_type", "payload", "livemode"}`, and `construct_event` returns it parsed.
Answer 2xx within 5 seconds to accept it; anything else is retried, no sooner than 1, 2, 4, then 8 minutes after the
last failure, five attempts in all, after which Hiro gives up on that event. Dedupe
on `id`, because a retry carries the same one.

## Trace an agent you built elsewhere

`hiro_ai.observe` sends the model calls of an agent that runs outside Hiro to a connected
agent in your workspace, so its traces, sessions, users and cost show up in the console. For
automatic setup, run `uvx hiro-wizard` in the project instead: it creates the connected agent,
writes the key, adds the lines below and turns on checks. Today it traces the OpenAI SDK
(`openai` 2.8 or newer).

```bash
pip install "hiro-ai[observe]"
```

```python
from hiro_ai import observe

observe.init()

with observe.trace(session_id="c_81", user_id="u_42"):
    client.chat.completions.create(model="gpt-4o-mini", messages=messages)
```

- `observe.init()` starts tracing and returns `True`, or logs one warning and returns `False`.
  It never raises into your app. Without the `observe` extra, it warns and returns `False`.
- `observe.trace(session_id=..., user_id=...)` marks one conversation turn. Every model call
  inside it is grouped into that session and end user. It also works as a decorator.
- If the app already has an OpenTelemetry `TracerProvider`, observe joins it and does not
  replace it. Only model call spans and the spans observe opens are sent to Hiro.

**Steps.** Trace your own functions with a decorator, or a block with `step()`. The outermost
one is the run; everything inside nests under it.

```python
from hiro_ai.observe import observe, step, update_current_run, update_current_step

@observe(kind="tool")
def lookup(order_id: str) -> dict: ...

@observe
def answer(question: str) -> str:
    update_current_run(tags=["checkout"], metadata={"plan": "pro"}, session_id="c_81")
    with step("rank", kind="retrieval", input=question) as span:
        docs = rank(question)
        update_current_step(output=docs, cost_usd=0.002)
    return reply(docs)
```

`@observe` works on functions, coroutines and generators, and records arguments and the return
value (`capture_input=False`, `capture_output=False` turn that off). `kind` is `model`, `tool`,
`subagent`, `workflow`, `retrieval` or `guardrail`. `update_current_step` and
`update_current_run` add to what is already there: tags and metadata accumulate. A tag on a
step also shows on its run, because the server collects tags from every step.

For code a decorator does not fit, `observe.Client` opens and closes spans by hand and does not
touch the current context:

```python
client = observe.Client()
run = client.run("nightly", input=job, tags=["batch"])
child = run.step("fetch", kind="tool", input={"id": 7})
child.end(output=rows)
run.end(output="done")
```

**Environment.** `observe.set_environment("staging")` names the environment for every span that
ends after it.

**Flow.** `observe.log_flow({"nodes": [...], "edges": [...]})` stores the run's graph for the
Flow panel.

**Cost.** `cost_usd` on a step, or `update_current_step(cost_usd=...)`, states the cost yourself.
It wins over a provider-reported or estimated cost.

**Attachments.** `observe.attach(data, name=..., mime=...)` uploads bytes, text or a file path
against the current step, for a preview in the run's details. An attachment may be 5 MB, and a
run 20 MB. Uploads happen in the background and `flush()` waits for them. With
`capture_content=False` nothing is uploaded.

**Across services.** Pass the trace along, so both agents' work joins one trace. The caller
adds `traceparent` to its outgoing headers, and the callee continues from them:

```python
headers = observe.inject({})

with observe.continue_trace(request.headers):
    handle(request)
```

`Client.run(headers=...)` does the same for a manual run.

**Other frameworks.** Install an extra and `init()` instruments it. Nothing else is needed:
`anthropic`, `langchain`, `langgraph`, `openai-agents`, `litellm`, `llama-index`, `crewai`,
`pydantic-ai`, as in `pip install "hiro-ai[anthropic]"`. A framework that is not installed is
skipped.

**The key.** `init()` uses the connected agent's runtime key, `HIRO_OBSERVE_KEY`, not your
workspace `HIRO_API_KEY`. It looks in three places, in this order: the `api_key` argument, the
environment, then a `.env` file in the working directory of the process. The same order
applies to the API base (`base_url`, then `HIRO_API_BASE`). From `.env` it reads only
`HIRO_OBSERVE_KEY` and `HIRO_API_BASE`, and it never copies them, or anything else, into
`os.environ`. The working directory is where the process starts, not where your code lives. If
no key is found, the warning names the folder it looked in. The key is sent only in the
`Authorization` header and is never logged.

**Prompts and replies.** By default the text of prompts and replies is sent, because checks and
the conversation views need it. To keep it in your process:

```python
observe.init(capture_content=False)
```

Model name, token counts, session and user are still sent. Messages, replies, tool call
arguments and results, step input and output, exception messages and attachments are not.

**Anonymizing.** To scrub specific values before they leave the process, name the fields, pass
a function, or both:

```python
observe.init(
    anonymize_fields=["email", "phone"],
    anonymize=lambda key, value: mask(value) if isinstance(value, str) else value,
)
```

A field in `anonymize_fields` is replaced wherever it appears: as an attribute (a key matching
it, or ending in `.email`) or as a key inside a JSON payload. The function then sees every
attribute and returns the value to send, or `None` to drop that attribute. If it raises, the
value is replaced, not sent. Rules apply to span data; attachments are bytes and are not
scanned.

**Turning it off.** `HIRO_OBSERVE_DISABLED=1` turns observe off for the process.
`observe.disable()` and `observe.enable()` switch it at runtime.

**Plain http.** An `http://` API base on a host other than `localhost`, `127.0.0.1` or `::1`
logs a warning, because the key would travel unencrypted. Tracing still starts. Any scheme
other than `http` or `https` turns tracing off with a warning.

**Exit.** Spans are sent in batches. observe flushes them when the process exits, so a script
that ends normally loses nothing. Call `observe.flush()` yourself before a hard exit, or when
you want the spans sent right away. It returns a `FlushReport` for the spans since the last
flush: `report.exported`, `report.dropped` (a failed export, or spans the server refused) and
`report.rejection` (the server's reason). The report is truthy when nothing was dropped.

**Already using LangSmith?** An app that uses the LangSmith SDK in its OpenTelemetry mode can
send to Hiro without code changes. Point it at Hiro and give it the runtime key:

```bash
export LANGSMITH_ENDPOINT=https://api.xiakra.com/v1
export LANGSMITH_API_KEY=<runtime key>
```

The LangSmith SDK builds one of two URLs from `LANGSMITH_ENDPOINT`, and Hiro accepts both.
The environment-variable setup (`LANGSMITH_OTEL_ENABLED` or `LANGSMITH_OTEL_ONLY`) posts to
`<endpoint>/otel`. `configure()` and `OtelSpanProcessor` post to `<endpoint>/otel/v1/traces`.

The LangSmith SDK sends its key as an `x-api-key` header, which Hiro accepts on its trace
routes. The `Langsmith-Project` header is ignored, because the key already names the agent.

If your app already has its own OpenTelemetry `TracerProvider`, LangSmith adds its spans to
that provider instead, so they do not reach Hiro through these variables. Add Hiro's OTLP
exporter to that provider, or use `observe`.

### Manage its instructions in Studio: `hiro_ai.connect()`

Keep your agent code and edit its instructions in Xiakra Studio. Publish there and every
running copy picks the change up within about 30 seconds, with no redeploy.

```python
import hiro_ai

agent = hiro_ai.connect(fallback_instructions="You are a helpful support agent.")

system_prompt = agent.instructions   # the version published for this environment
agent.version                        # 3, or None while running on the fallback
agent.source                         # "live", "cache" or "fallback"
```

- It reads `HIRO_OBSERVE_KEY`, `HIRO_AGENT_ID` and `HIRO_API_BASE` (or `api_key=`,
  `agent_id=`, `base_url=`). Keys created on the connect page carry the scopes
  `connected:config`, `connected:tools` and `connected:gates`. Older keys only send traces.
- Each environment (development, production) is served the version pinned to it. Publishing
  updates development; production changes only when you promote a version in Studio.
- If Xiakra is unreachable, the agent keeps the version it has, then the last copy saved in
  `.xiakra/cache/`, then `fallback_instructions`. Polling never raises; check `agent.source`.
- When `observe.init()` is running, new spans carry `xiakra.config_version`, so traces show
  which instructions produced them.

### Tools and gates from Studio

```python
agent.register_tools(tools)               # show your code's tools in Studio (schemas only)
tools = [agent.gate(t) for t in tools]    # hold calls a rule in Studio says need approval

verdict = agent.check_input(user_message) # guardrails, once Studio turns them on
if not verdict.allowed:
    return "I can't help with that."
user_message = verdict.text(user_message) # the redacted text, when a check redacted it

reply = agent.tool("slack_get_message")(channel="C1", timestamp="1.2")  # runs in Xiakra
```

- `register_tools` reads LangChain, LangGraph and CrewAI tools, OpenAI Agents SDK
  `FunctionTool`, Pydantic AI `Tool`, OpenAI and Anthropic tool dicts, and plain functions. It
  sends only names, descriptions and input schemas. Studio's **Tools** tab then shows each
  tool's calls, error rate, latency and cost, and suggests a native Xiakra tool when one
  matches.
- `gate(tool)` wraps a function (sync or async), a LangChain tool or an OpenAI Agents SDK
  tool. A call that no rule names runs without a network call. A held call waits in the
  console's **Approvals** inbox until a person decides, up to the timeout set in Studio, and
  is refused when it is rejected, expires or times out. A refused call returns
  `"Tool call refused: ..."` to the model; pass `on_refuse="raise"` to raise `ToolCallRefused`
  instead. For Pydantic AI and CrewAI, gate the function before you make it a tool.
- When Xiakra cannot be reached, each gate follows the fail mode set in Studio. Guardrails let
  text through by default; approvals refuse the call by default.
- `agent.tools` lists the Xiakra-managed tools published for this environment. They run in
  Xiakra with the workspace's connected apps and use credits the same way a hosted agent's
  tool calls do. `as_langchain()`, `openai_schema()` and `anthropic_schema()` adapt them.
- With `capture_content=False` (on `connect()` or `observe.init()`), guardrail trips keep only
  a hash, and approvers see the tool's name without its arguments.
- The SDK tells Xiakra which gates this process applies, so Studio shows a gate as enforced
  only when your code applies it.

### Read runs back, score them, move them

```python
from hiro_ai import Client
from hiro_ai.run_filters import where

agent = Client().agent("3f1a6c22-0f4e-4b5a-9c3d-2e6f8a1b4c5d")

errors = agent.runs.search([where("status", "is", "error"), where("cost_usd", "gt", 0.02)])
same = agent.runs.search("status~is~error;cost_usd~gt~0.02")
document = agent.runs.export(steps=True)
agent.runs.import_(document)
agent.feedback.score(score_type_id, 4, run_id="...", comment="Right answer, wrong tone")
```

`search` and `export` take the Logs filter grammar, as a list of conditions or as the compact text the console keeps in its address bar. `import_` stores the runs of a JSON export under the agents named in it, skips runs it already has, and answers `imported`, `skipped` and `failed`. `guardrails.check(text, stage="output")` runs text through your guardrail policies.

```sh
hiro trace export --agent AGENT_ID --filter 'status~is~error' --steps --out errors.json
hiro trace import errors.json --agent OTHER_AGENT_ID
hiro healthcheck
```

`hiro healthcheck` checks the trace key, the base URL, the trace endpoint and whether content is captured, then sends one smoke run. It never prints the key.

### Answer the Playground from your own code

The console's Playground cannot call an agent that runs in your process, so it queues the message and your side answers it:

```python
from hiro_ai.observe import serve_playground

def answer(message: str, messages: list) -> str:
    return my_agent(messages)

serve_playground(answer, agent_id="AGENT_ID")
```

The handler runs under the message's `traceparent`, so steps traced with `observe` appear on the run the Playground links to. To answer through an HTTP endpoint or a command instead, run `hiro test run --playground --driver http --url http://localhost:8000/chat --agent AGENT_ID`.

## Errors

Every non-2xx response raises a subclass of `HiroError` carrying the API's own `status`,
`code` and `message` — the message is written to say what to do next, so it is preserved
verbatim rather than replaced with a generic status text. `details` carries the envelope's
own payload (the 422 issue list, `retry_after_seconds`), `retry_after` the wait the server
asked for, and `request_id` the response's `x-request-id` — `None` from an API that sends
none. Printing the error gives you all of it, which is what a support ticket needs.

```python
from hiro_ai import HiroError, RateLimitError, ValidationError

try:
    agent.ask("hi")
except RateLimitError as error:
    retry_after(error.retry_after)
except ValidationError as error:
    print(error.details)                # which field, and why
except HiroError as error:
    print(error)                        # message (status=… code=… request_id=…)
```

| Class | Status |
| --- | --- |
| `AuthError` | 401, 403 |
| `PaymentRequiredError` | 402 |
| `NotFoundError` | 404 |
| `ValidationError` | 422 |
| `IsolationError` | 422, raised locally when an isolated agent is run with no end user |
| `RateLimitError` | 429 |
| `HiroError` | anything else |

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `HIRO_API_KEY` | — | required |
| `HIRO_API_BASE` | none: required | API root. There is no default host; a client or CLI refuses to start without one, so a key is never sent to a host you did not name. |
| `HIRO_PRODUCT` | `hiro-console` | product slug the key is issued for |
| `HIRO_CONSOLE_URL` | `console.` + the API domain | console link `hiro tools` prints |
| `HIRO_TOOL_SECRET_<NAME>` | — | a secret for `hiro tools run`; wins over `.env` |

The key is held on `client.config.api_key`, left out of the config's `repr` and masked in `vars()`; it is sent only in the `Authorization` header.

## Governance

Workspace-wide groups for oversight. They need an API key with the matching permissions.

```python
client.receipts.list(agent_id=agent_id, outcome="denied")   # what agents did
client.agent(agent_id).runs.receipts(run_id)                # receipts for one run
csv_text = client.receipts.export(since="2026-01-01")       # CSV text, not parsed JSON

client.approvals.list(status="pending")                     # the approval inbox
client.approvals.decide(approval_id, "edit", edited_action={"name": "send", "args": {}})

client.policy.create({"name": "Hold refunds", "scope": "workspace",
                      "tool_pattern": "refund*", "outcome": "require_approval"})
client.policy.dry_run({"against_no_rules": True, "limit": 50})

client.incidents.create("Bad refunds", "high")
client.incidents.set_controls({"agents_paused": True, "agents_paused_reason": "review"})
client.operations.tool_switches.turn_off("slack_*", reason="outage")
client.operations.stop_jobs()
client.agents.bulk("pause", team_id=team_id)                # or agent_ids=[...]
```

## Coverage

Which API operations this SDK reaches, and which are deliberately raw-only:
[`docs/sdk-preview/COVERAGE.md`](https://github.com/HiroLabz/hiro-ai-api/blob/staging/docs/sdk-preview/COVERAGE.md). It is generated
from a recording transport driven by the real client, so an operation counts as covered
only if code actually reached it.

## Requirements

Python 3.12+. The package ships a PEP 561 `py.typed` marker, so mypy and pyright read
its annotations from the installed wheel rather than inferring `Any`.

## License

Apache-2.0 — see the `LICENSE` file in this package.
