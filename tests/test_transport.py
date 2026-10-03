"""The pooled connection, its lifetime, and what a transport failure is allowed to replay."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.client import AsyncClient, Client
from hiro_ai.constants import (
    IDEMPOTENCY_HEADER,
    INVOKE_PATH,
    PACKAGE_VERSION_HEADER,
    RESUME_PATH,
    TRANSPORT_ERROR_CODE,
    USER_AGENT_HEADER,
    USER_AGENT_PRODUCT,
)
from hiro_ai.errors import HiroError
from hiro_ai.headers import sdk_version
from hiro_ai.http import ClientConfig, RequestSpec, arequest, request
from hiro_ai.retry import backoff, full_jitter, no_jitter, seed_jitter, status_delay
from hiro_ai.transport import ConnectionPool

BASE_URL = "https://api.test"
AGENTS_URL = f"{BASE_URL}/v1/agents"
AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
AGENTS = RequestSpec("/v1/agents")
ROWS_PATH = "/v1/agents/a_1/tables/tbl_1/rows"
TIMEOUT_S = 5.0
SEED = 7


def config(**overrides: Any) -> ClientConfig:
    return replace(
        ClientConfig(api_key="k", base_url=BASE_URL, retry_delay_s=0), **overrides
    )


def ok() -> httpx.Response:
    return httpx.Response(200, json={"ok": True})


@respx.mock
def test_two_calls_share_one_pooled_client_rather_than_handshaking_twice() -> None:
    respx.get(AGENTS_URL).mock(return_value=ok())
    settings = config()

    request(AGENTS, settings)
    first = settings.pool.client(TIMEOUT_S)
    request(AGENTS, settings)

    assert settings.pool.client(TIMEOUT_S) is first
    assert not first.is_closed


@respx.mock
def test_one_client_builds_one_httpx_client_for_every_handle_it_hands_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[httpx.Client] = []
    original = httpx.Client.__init__

    def counted(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(httpx.Client, "__init__", counted)
    respx.get(AGENTS_URL).mock(return_value=ok())
    respx.get(f"{AGENTS_URL}/{AGENT_ID}").mock(return_value=ok())
    client = Client(api_key="k", base_url=BASE_URL)

    client.agents.list()
    client.agent(AGENT_ID).config()
    client.agents.list()

    assert len(built) == 1


@respx.mock
def test_closing_the_client_closes_the_pooled_connection() -> None:
    respx.get(AGENTS_URL).mock(return_value=ok())
    client = Client(api_key="k", base_url=BASE_URL)
    client.agents.list()
    pooled = client.config.pool.client(TIMEOUT_S)

    client.close()

    assert pooled.is_closed


@respx.mock
def test_the_context_manager_closes_the_pool_on_the_way_out() -> None:
    respx.get(AGENTS_URL).mock(return_value=ok())
    with Client(api_key="k", base_url=BASE_URL) as client:
        client.agents.list()
        pooled = client.config.pool.client(TIMEOUT_S)
    assert pooled.is_closed


@respx.mock
def test_an_injected_http_client_is_used_and_never_closed_by_the_sdk() -> None:
    """The caller configured it — proxies, mTLS, a recorded transport — so they retire it."""
    respx.get(AGENTS_URL).mock(return_value=ok())
    injected = httpx.Client(timeout=TIMEOUT_S)

    with Client(api_key="k", base_url=BASE_URL, http_client=injected) as client:
        assert client.config.pool.client(TIMEOUT_S) is injected
        client.agents.list()

    assert not injected.is_closed
    injected.close()


@respx.mock
async def test_an_injected_async_client_survives_the_sdks_own_aclose() -> None:
    respx.get(AGENTS_URL).mock(return_value=ok())
    injected = httpx.AsyncClient(timeout=TIMEOUT_S)

    async with AsyncClient(api_key="k", base_url=BASE_URL, http_client=injected) as client:
        await client.agents.list()

    assert not injected.is_closed
    await injected.aclose()


@respx.mock
async def test_the_async_pool_is_reused_within_one_loop() -> None:
    respx.get(AGENTS_URL).mock(return_value=ok())
    client = AsyncClient(api_key="k", base_url=BASE_URL)

    await client.agents.list()
    first = client.config.pool.async_client(TIMEOUT_S)
    await client.agents.list()

    assert client.config.pool.async_client(TIMEOUT_S) is first
    await client.aclose()
    assert first.is_closed


def test_a_second_event_loop_gets_its_own_async_client() -> None:
    """A pool built on a dead loop hands out sockets whose waiters are already gone."""
    pool = ConnectionPool()

    async def taken() -> httpx.AsyncClient:
        return pool.async_client(TIMEOUT_S)

    assert asyncio.run(taken()) is not asyncio.run(taken())


@respx.mock
def test_a_transport_error_is_retried_on_a_safe_request() -> None:
    """A reset or DNS blip is the most retryable failure there is."""
    route = respx.get(AGENTS_URL).mock(side_effect=[httpx.ConnectError("reset"), ok()])
    assert request(AGENTS, config()) == {"ok": True}
    assert route.call_count == 2


@respx.mock
async def test_the_async_path_retries_a_transport_error_the_same_way() -> None:
    route = respx.get(AGENTS_URL).mock(side_effect=[httpx.ReadTimeout("slow"), ok()])
    assert await arequest(AGENTS, config()) == {"ok": True}
    assert route.call_count == 2


@respx.mock
@pytest.mark.parametrize("path", [RESUME_PATH, ROWS_PATH])
def test_a_transport_error_never_replays_a_write_the_api_cannot_deduplicate(path: str) -> None:
    """C1 again, one layer down: a reset says nothing about whether the run already billed."""
    route = respx.post(f"{BASE_URL}{path}").mock(side_effect=[httpx.ConnectError("reset"), ok()])

    with pytest.raises(HiroError) as caught:
        request(RequestSpec(path, method="POST", json={}), config())

    assert route.call_count == 1
    assert caught.value.code == TRANSPORT_ERROR_CODE


@respx.mock
async def test_the_async_path_also_refuses_to_replay_a_lost_write() -> None:
    route = respx.post(f"{BASE_URL}{RESUME_PATH}").mock(
        side_effect=[httpx.ConnectError("reset"), ok()]
    )
    with pytest.raises(HiroError):
        await arequest(RequestSpec(RESUME_PATH, method="POST", json={}), config())
    assert route.call_count == 1


@respx.mock
def test_a_transport_error_is_replayed_on_a_write_the_api_deduplicates() -> None:
    route = respx.post(f"{BASE_URL}{INVOKE_PATH}").mock(
        side_effect=[httpx.ConnectError("reset"), ok()]
    )
    spec = RequestSpec(
        INVOKE_PATH, method="POST", json={}, headers={IDEMPOTENCY_HEADER: "key_1"}
    )

    assert request(spec, config()) == {"ok": True}
    assert route.call_count == 2


@respx.mock
def test_a_transport_error_gives_up_inside_the_same_attempt_budget() -> None:
    route = respx.get(AGENTS_URL).mock(side_effect=httpx.ConnectError("reset"))
    with pytest.raises(HiroError):
        request(AGENTS, config())
    assert route.call_count == 4


def test_the_backoff_is_jittered_rather_than_lockstep() -> None:
    seed_jitter(SEED)
    draws = {backoff(2, 1.0, full_jitter) for _ in range(8)}

    assert len(draws) > 1
    assert all(0.0 <= draw <= 4.0 for draw in draws)


@respx.mock
def test_each_retry_jitters_the_doubling_ceiling() -> None:
    ceilings: list[float] = []

    def record(ceiling: float) -> float:
        ceilings.append(ceiling)
        return 0.0

    respx.get(AGENTS_URL).mock(return_value=httpx.Response(503))
    with pytest.raises(HiroError):
        request(AGENTS, config(retry_delay_s=1.0, jitter=record))

    assert ceilings == [1.0, 2.0, 4.0]


def test_a_server_retry_after_still_beats_the_computed_backoff() -> None:
    assert status_delay("2.5", 3, 1.0, no_jitter) == 2.5
    assert status_delay(None, 3, 1.0, no_jitter) == 8.0
    assert status_delay("later", 0, 1.0, no_jitter) == 1.0


@respx.mock
def test_a_retry_after_is_honoured_without_being_jittered() -> None:
    def refuse(ceiling: float) -> float:
        raise AssertionError("Retry-After was overridden by computed backoff")

    respx.get(AGENTS_URL).mock(
        side_effect=[httpx.Response(503, headers={"retry-after": "0"}), ok()]
    )
    assert request(AGENTS, config(jitter=refuse)) == {"ok": True}


@respx.mock
def test_every_request_says_which_sdk_and_runtime_sent_it() -> None:
    route = respx.get(AGENTS_URL).mock(return_value=ok())
    request(AGENTS, config())

    sent = route.calls[0].request.headers
    assert sent[USER_AGENT_HEADER] == f"{USER_AGENT_PRODUCT}/{sdk_version()}"
    assert sent[PACKAGE_VERSION_HEADER] == sdk_version()


def test_the_version_headers_read_the_installed_distribution() -> None:
    """A second hardcoded version string is one that drifts from the wheel."""
    assert sdk_version() != ""
