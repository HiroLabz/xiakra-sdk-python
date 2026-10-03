"""Regenerate, edit and switch: the calls that move a conversation's active branch.

Mixed into both conversation namespaces, the agent's and the workspace's, so the same
four methods read the same way from either. The routes live under
``/v1/conversations/{id}`` whichever namespace issues them, so paths are absolute here
rather than relative to the namespace's own base.

None of these runs the agent. A regenerate or an edit answers with the question to run
next, and the caller sends it through the normal ``run`` or ``stream`` with the returned
conversation id; ``agent.regenerate`` and ``agent.edit`` do both steps in one call.
"""

from __future__ import annotations

from hiro_ai.constants import CONVERSATIONS_PATH, HTTP_POST
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Namespace, page, segment
from hiro_ai.run import RunOptions, _principal
from hiro_ai.types import JsonObject, Principal


def fork_body(
    message_id: str, user: str | None, principal: Principal | None, **fields: str
) -> JsonObject:
    """A fork or switch body, naming the end user exactly as a run would."""
    options = RunOptions()
    if user is not None:
        options["user"] = user
    if principal is not None:
        options["principal"] = principal
    body: JsonObject = {"message_id": message_id, **fields}
    resolved = _principal(options)
    if resolved is not None:
        body["principal"] = resolved
    return body


class ConversationBranches[R](Namespace[R]):
    """The active-branch surface of one conversation.

    ``user`` is the caller's own id for the end user, turned into a ``principal`` the
    same way a run's ``user=`` is; pass ``principal=`` instead for a richer one. A browser
    or public key must name the end user, and so must any call acting for one.
    """

    def _conversation(self, conversation_id: str, action: str, body: JsonObject) -> R:
        path = f"{CONVERSATIONS_PATH}/{segment(conversation_id)}/{action}"
        return self._call(RequestSpec(path, method=HTTP_POST, json=body))

    def messages(
        self, conversation_id: str, *, limit: int | None = None, offset: int | None = None
    ) -> R:
        """The conversation's active branch, oldest first, each turn with its siblings."""
        path = f"{CONVERSATIONS_PATH}/{segment(conversation_id)}/messages{page(limit, offset)}"
        return self._call(RequestSpec(path))

    def regenerate(
        self,
        conversation_id: str,
        message_id: str,
        *,
        user: str | None = None,
        principal: Principal | None = None,
    ) -> R:
        """Start a new answer to a question; returns a :class:`~hiro_ai.types.ForkResult`.

        ``message_id`` is the assistant reply to redo, or the user question it answered.
        Run the result's ``message`` on its ``conversation_id`` and the new answer becomes
        a sibling of the old reply.
        """
        body = fork_body(message_id, user, principal)
        return self._conversation(conversation_id, "regenerate", body)

    def edit(
        self,
        conversation_id: str,
        message_id: str,
        content: str,
        *,
        user: str | None = None,
        principal: Principal | None = None,
    ) -> R:
        """Replace a user turn with ``content``; returns a :class:`~hiro_ai.types.ForkResult`.

        The edited question becomes a sibling of the original, and everything after the
        original stays on the old branch. Run the result's ``message`` to answer it.
        """
        body = fork_body(message_id, user, principal, content=content)
        return self._conversation(conversation_id, "edit", body)

    def switch(
        self,
        conversation_id: str,
        message_id: str,
        *,
        user: str | None = None,
        principal: Principal | None = None,
    ) -> R:
        """Show another alternative; returns a :class:`~hiro_ai.types.BranchResult`.

        ``message_id`` is one of a turn's ``sibling_ids``. The active branch continues
        from that sibling's newest descendant, and the new branch comes back as
        ``messages``.
        """
        body = fork_body(message_id, user, principal)
        return self._conversation(conversation_id, "branch", body)
