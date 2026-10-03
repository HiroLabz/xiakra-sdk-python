"""Dev space: the files, test runs and versions behind a custom Python tool.

One project holds one tool. Every file carries the revision it was last written at, and a
write names the revision it was based on, so a change made in the browser editor or by a
coding agent is never silently overwritten; the server answers 409 with the current state
instead. ``hiro tools`` is built on this namespace.

Setting secrets and turning a tool on are console-only by design, so they are not here.
"""

from __future__ import annotations

from collections.abc import Sequence

from hiro_ai.resources.base import Namespace, query, segment
from hiro_ai.types import JsonObject

DEV_SPACE_PATH = "/v1/dev-space"
DEFAULT_TEMPLATE = "blank"


def _project(project_id: str) -> str:
    return f"/projects/{segment(project_id)}"


class DevSpace[R](Namespace[R]):
    """Dev space projects, their files, test runs and saved versions."""

    def status(self) -> R:
        """Whether this deployment can run Python tools, and the limits it applies."""
        return self._get("/status")

    def templates(self) -> R:
        return self._get("/templates")

    def projects(self) -> R:
        return self._get("/projects")

    def create_project(
        self, name: str, template: str = DEFAULT_TEMPLATE, description: str = ""
    ) -> R:
        body: JsonObject = {"name": name, "template": template, "description": description}
        return self._post("/projects", body)

    def project(self, project_id: str) -> R:
        """One project with its manifest, manifest issues and credential status."""
        return self._get(_project(project_id))

    def update_project(self, project_id: str, changes: JsonObject) -> R:
        return self._patch(_project(project_id), changes)

    def delete_project(self, project_id: str) -> R:
        """Delete the files and test credentials; saved versions and live tools stay."""
        return self._delete(_project(project_id))

    def files(self, project_id: str, include_content: bool = False) -> R:
        suffix = query({"include_content": "true" if include_content else "false"})
        return self._get(f"{_project(project_id)}/files{suffix}")

    def file(self, project_id: str, path: str) -> R:
        return self._get(f"{_project(project_id)}/file{query({'path': path})}")

    def write_file(
        self,
        project_id: str,
        path: str,
        content: str,
        base_revision: int | None,
        force: bool = False,
    ) -> R:
        """Create or replace one file; ``base_revision=None`` means it must not exist yet."""
        body: JsonObject = {
            "path": path,
            "content": content,
            "base_revision": base_revision,
            "force": force,
        }
        return self._put(f"{_project(project_id)}/file", body)

    def rename(
        self,
        project_id: str,
        from_path: str,
        to_path: str,
        base_revision: int | None = None,
        recursive: bool = False,
    ) -> R:
        body: JsonObject = {
            "from_path": from_path,
            "to_path": to_path,
            "base_revision": base_revision,
            "recursive": recursive,
        }
        return self._post(f"{_project(project_id)}/files/rename", body)

    def delete_file(
        self,
        project_id: str,
        path: str,
        base_revision: int | None = None,
        recursive: bool = False,
    ) -> R:
        body: JsonObject = {"path": path, "base_revision": base_revision, "recursive": recursive}
        return self._post(f"{_project(project_id)}/files/delete", body)

    def push(
        self,
        project_id: str,
        files: Sequence[JsonObject],
        delete: Sequence[JsonObject] = (),
        force: bool = False,
    ) -> R:
        """Write and delete many files at once, all or nothing.

        Each entry in ``files`` is ``{path, content, base_revision}`` and each in
        ``delete`` is ``{path, base_revision}``. Any stale base fails the whole batch with
        409 ``dev_push_conflict`` listing every conflicting path.
        """
        body: JsonObject = {"files": list(files), "delete": list(delete), "force": force}
        return self._post(f"{_project(project_id)}/push", body)

    def changes(self, project_id: str, since: int = 0) -> R:
        """Every file added, updated or deleted after revision ``since``."""
        return self._get(f"{_project(project_id)}/changes{query({'since': since})}")

    def test(self, project_id: str, arguments: JsonObject | None = None) -> R:
        """Run the project's current files once in Hiro's sandbox, in test mode."""
        return self._post(f"{_project(project_id)}/test", {"arguments": arguments or {}})

    def test_cases(self, project_id: str) -> R:
        """Run every case in the project's ``hiro_tests.json``, with recorded web responses."""
        return self._post(f"{_project(project_id)}/test-cases", {})

    def versions(self, project_id: str) -> R:
        return self._get(f"{_project(project_id)}/versions")

    def save_version(self, project_id: str, note: str = "") -> R:
        return self._post(f"{_project(project_id)}/versions", {"note": note})

    def version(self, version_id: str) -> R:
        """One saved version with every file it froze.

        Code installed from the Marketplace is never readable: that raises
        :class:`~hiro_ai.errors.NotFoundError`, as a missing version does.
        """
        return self._get(f"/versions/{segment(version_id)}")

    def test_version(
        self, project_id: str, version_id: str, arguments: JsonObject | None = None
    ) -> R:
        path = f"{_project(project_id)}/versions/{segment(version_id)}/test"
        return self._post(path, {"arguments": arguments or {}})

    def credentials(self, project_id: str) -> R:
        """Which declared secrets are set for test runs. Never a value."""
        return self._get(f"{_project(project_id)}/credentials")

    def tool(self, tool_id: str) -> R:
        """A live Python tool with the version it runs and its credential status."""
        return self._get(f"/tools/{segment(tool_id)}")

    def tool_credentials(self, tool_id: str) -> R:
        return self._get(f"/tools/{segment(tool_id)}/credentials")
