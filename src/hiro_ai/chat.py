"""Regenerate, edit and stop, as one call each on an agent handle.

Mixed into the agent handles so :mod:`hiro_ai.agent` does not grow. A regenerate or an
edit is two requests: the fork on ``conversations`` moves the conversation's active
branch and hands back the question to answer, then the ordinary run or stream answers
it on that conversation. Nothing here is a new way to run an agent, so every run option
(``user``, ``schema``, ``knowledge`` and the rest) means exactly what it means on
:meth:`~hiro_ai.agent.Agent.run`.
"""

from __future__ import annotations

from typing import Any, Unpack, cast

from hiro_ai.agent_stream import AgentStream, AsyncAgentStream, steer_spec, stop_spec
from hiro_ai.http import ClientConfig, RequestSpec
from hiro_ai.resources.activity import Conversations
from hiro_ai.resources.base import Awaitable
from hiro_ai.run import AgentIdentity, RunOptions, _principal, _require_end_user
from hiro_ai.types import ForkResult, Principal, RunResult, SteerResult, StopResult

CONVERSATION_OPTION = "conversation"


def _steer_request(
    identity: AgentIdentity,
    conversation_id: str,
    message: str,
    user: str | None,
    principal: Principal | None,
) -> RequestSpec:
    """The steer request, refused first for an isolated agent with no end user."""
    options = cast(RunOptions, {"user": user, "principal": principal})
    _require_end_user(identity, options)
    return steer_spec(conversation_id, message, _principal(options))


def _on_fork(options: RunOptions, fork: ForkResult) -> RunOptions:
    """The caller's run options, continuing the conversation the fork just moved."""
    return cast(RunOptions, {**options, CONVERSATION_OPTION: fork["conversation_id"]})


class ChatControls:
    """Fork-then-run and stop for :class:`~hiro_ai.agent.IsolatedAgent` and its subclass.

    An isolated agent still refuses a call with no ``user``, before either request.
    """

    identity: AgentIdentity
    _config: ClientConfig
    conversations: Conversations[Any]

    def _call(self, spec: RequestSpec) -> Any:
        raise NotImplementedError

    def _turn(self, message: str, options: RunOptions) -> RunResult:
        raise NotImplementedError

    def _stream(self, message: str, options: RunOptions) -> AgentStream:
        raise NotImplementedError

    def _regenerate_fork(self, conversation_id: str, message_id: str, options: RunOptions) -> Any:
        _require_end_user(self.identity, options)
        principal = _principal(options)
        return self.conversations.regenerate(conversation_id, message_id, principal=principal)

    def _edit_fork(
        self, conversation_id: str, message_id: str, content: str, options: RunOptions
    ) -> Any:
        _require_end_user(self.identity, options)
        principal = _principal(options)
        return self.conversations.edit(conversation_id, message_id, content, principal=principal)

    def regenerate(
        self, conversation_id: str, message_id: str, **options: Unpack[RunOptions]
    ) -> RunResult:
        """Answer a question again; the new reply becomes a sibling of the old one.

        ``message_id`` is the assistant reply to redo, or the user question it answered.
        """
        fork = self._regenerate_fork(conversation_id, message_id, options)
        return self._turn(fork["message"], _on_fork(options, fork))

    def edit(
        self, conversation_id: str, message_id: str, content: str, **options: Unpack[RunOptions]
    ) -> RunResult:
        """Replace a user turn with ``content`` and answer the edited question."""
        fork = self._edit_fork(conversation_id, message_id, content, options)
        return self._turn(fork["message"], _on_fork(options, fork))

    def regenerate_stream(
        self, conversation_id: str, message_id: str, **options: Unpack[RunOptions]
    ) -> AgentStream:
        """:meth:`regenerate`, streamed; the fork is sent before this returns."""
        fork = self._regenerate_fork(conversation_id, message_id, options)
        return self._stream(fork["message"], _on_fork(options, fork))

    def edit_stream(
        self, conversation_id: str, message_id: str, content: str, **options: Unpack[RunOptions]
    ) -> AgentStream:
        """:meth:`edit`, streamed; the fork is sent before this returns."""
        fork = self._edit_fork(conversation_id, message_id, content, options)
        return self._stream(fork["message"], _on_fork(options, fork))

    def stop_stream(self, run_id: str) -> StopResult:
        """Stop a running stream by the ``run_id`` its ``status`` frame announced.

        For a stream held elsewhere (another process, a worker). Holding the stream
        object itself, ``stream.stop()`` does the same without tracking the id.
        """
        return cast(StopResult, self._call(stop_spec(run_id)))

    def steer(
        self,
        conversation_id: str,
        message: str,
        *,
        user: str | None = None,
        principal: Principal | None = None,
    ) -> SteerResult:
        """Add ``message`` to the conversation's running reply without stopping it.

        The reply answers it before it ends. Raises a 409 :class:`~hiro_ai.errors.HiroError`
        with code ``no_run`` when no reply can take it (send it as a normal message instead)
        or ``approval_pending`` while a card waits, and a 429 past five waiting messages.
        """
        spec = _steer_request(self.identity, conversation_id, message, user, principal)
        return cast(SteerResult, self._call(spec))


class AsyncChatControls:
    """The awaitable twin of :class:`ChatControls`.

    The streaming variants are coroutines, because the fork is awaited before the stream
    exists: ``async for frame in await agent.regenerate_stream(...)``.
    """

    identity: AgentIdentity
    _config: ClientConfig
    conversations: Conversations[Awaitable]

    def _call(self, spec: RequestSpec) -> Awaitable:
        raise NotImplementedError

    async def _turn(self, message: str, options: RunOptions) -> RunResult:
        raise NotImplementedError

    def _stream(self, message: str, options: RunOptions) -> AsyncAgentStream:
        raise NotImplementedError

    async def _regenerate_fork(
        self, conversation_id: str, message_id: str, options: RunOptions
    ) -> Any:
        _require_end_user(self.identity, options)
        principal = _principal(options)
        return await self.conversations.regenerate(conversation_id, message_id, principal=principal)

    async def _edit_fork(
        self, conversation_id: str, message_id: str, content: str, options: RunOptions
    ) -> Any:
        _require_end_user(self.identity, options)
        principal = _principal(options)
        return await self.conversations.edit(
            conversation_id, message_id, content, principal=principal
        )

    async def regenerate(
        self, conversation_id: str, message_id: str, **options: Unpack[RunOptions]
    ) -> RunResult:
        """The awaitable twin of :meth:`ChatControls.regenerate`."""
        fork = await self._regenerate_fork(conversation_id, message_id, options)
        return await self._turn(fork["message"], _on_fork(options, fork))

    async def edit(
        self, conversation_id: str, message_id: str, content: str, **options: Unpack[RunOptions]
    ) -> RunResult:
        """The awaitable twin of :meth:`ChatControls.edit`."""
        fork = await self._edit_fork(conversation_id, message_id, content, options)
        return await self._turn(fork["message"], _on_fork(options, fork))

    async def regenerate_stream(
        self, conversation_id: str, message_id: str, **options: Unpack[RunOptions]
    ) -> AsyncAgentStream:
        """The awaitable twin of :meth:`ChatControls.regenerate_stream`."""
        fork = await self._regenerate_fork(conversation_id, message_id, options)
        return self._stream(fork["message"], _on_fork(options, fork))

    async def edit_stream(
        self, conversation_id: str, message_id: str, content: str, **options: Unpack[RunOptions]
    ) -> AsyncAgentStream:
        """The awaitable twin of :meth:`ChatControls.edit_stream`."""
        fork = await self._edit_fork(conversation_id, message_id, content, options)
        return self._stream(fork["message"], _on_fork(options, fork))

    async def stop_stream(self, run_id: str) -> StopResult:
        """The awaitable twin of :meth:`ChatControls.stop_stream`."""
        return cast(StopResult, await self._call(stop_spec(run_id)))

    async def steer(
        self,
        conversation_id: str,
        message: str,
        *,
        user: str | None = None,
        principal: Principal | None = None,
    ) -> SteerResult:
        """The awaitable twin of :meth:`ChatControls.steer`."""
        spec = _steer_request(self.identity, conversation_id, message, user, principal)
        return cast(SteerResult, await self._call(spec))
