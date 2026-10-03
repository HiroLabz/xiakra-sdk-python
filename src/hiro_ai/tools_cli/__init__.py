"""``hiro tools``: build a custom Python tool on this machine and sync it with Dev space.

``init`` creates (or attaches) a project and writes its files, ``run`` executes the tool
here with :func:`hiro_ai.tools._local.run_local`, ``push`` sends changed files with the
revision each was based on, and ``pull`` brings down edits made in the browser or by a
coding agent. :mod:`.state` is the ``.hiro/project.json`` model, :mod:`.sync` decides what
moves, :mod:`.output` formats it, :mod:`.args` reads the command line and :mod:`.run`
is the command itself.

Kept apart from :mod:`hiro_ai.tools`, the authoring API, so tool code never imports the
HTTP client.
"""

from __future__ import annotations
