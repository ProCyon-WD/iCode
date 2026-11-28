# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""User-owned approval baselines. Compile the restricted path language at the trust boundary."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from chrys.foundation.models.workspace import same_directory
from chrys.foundation.platform.files import atomic_write_owner_only_bytes, secure_open_owner_only_binary
from chrys.foundation.util.lock import FileLock
from chrys.service.approval.actions import OPERATIONS

if TYPE_CHECKING:
    from chrys.foundation.models.workspace import Workspace

BASELINES_FILE = "approval-baselines.json"
MAX_RULES = 1000
_MAX_BYTES = 2 * 1024 * 1024


def path_pattern(selector: str) -> str:
    """An exact relative file, or a direct-child suffix selector such as docs/*.md."""
    if not isinstance(selector, str) or len(selector) > 512:
        raise ValueError("Invalid baseline selector")
    parts = selector.split("/")
    for part in parts:
        if not part or part in {".", ".."} or any(ord(c) < 32 or c in "\\:?" for c in part):
            raise ValueError("Expected a workspace-relative file selector")
    if "*" not in selector:
        return re.escape(selector)
    if selector.count("*") != 1 or not re.fullmatch(r"\*\.[\w-]+", parts[-1]):
        raise ValueError("Only a literal file or a direct-child *.extension is supported")
    prefix = selector[: selector.index("*")]
    return re.escape(prefix) + r"[^/]+" + re.escape(parts[-1][1:])


@dataclass(frozen=True)
class Rule:
    root: str
    workspace: str
    operation: str
    selector: str
    pattern: str
    state: Literal["active", "candidate", "revoked"]
    evidence: tuple[str, ...]

    @property
    def id(self) -> str:
        raw = json.dumps([self.root, self.workspace, self.operation, self.selector], ensure_ascii=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    def matches(self, operation: str, path: str) -> bool:
        return self.operation == operation and re.fullmatch(self.pattern, path) is not None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.root, str)
            or not os.path.isabs(self.root)
            or not isinstance(self.workspace, str)
            or self.operation not in OPERATIONS
            or self.pattern != path_pattern(self.selector)
            or self.state not in {"active", "candidate", "revoked"}
            or not self.evidence
            or not isinstance(self.evidence, (tuple, list))
            or not all(isinstance(e, str) for e in self.evidence)
        ):
            raise ValueError("Invalid baseline rule")


class BaselineStore:
    def __init__(self, config_dir: Path) -> None:
        self.path = config_dir / BASELINES_FILE

    def _read(self) -> tuple[list[Rule], set[tuple[str, str, str, str]]]:
        try:
            with secure_open_owner_only_binary(self.path) as handle:
                blob = handle.read(_MAX_BYTES + 1)
        except OSError as error:
            if error.errno == errno.ENOENT:
                return [], set()
            raise
        if len(blob) > _MAX_BYTES:
            raise ValueError("Baseline file too large")
        doc = json.loads(blob)
        if not isinstance(doc, dict) or doc.get("version") != 1:
            raise ValueError("Unknown baseline format")
        rows = doc.get("rules")
        if not isinstance(rows, list) or len(rows) > MAX_RULES:
            raise ValueError("Invalid baseline list")
        samples = doc.get("counterexamples", [])
        if not isinstance(samples, list) or len(samples) > MAX_RULES:
            raise ValueError("Invalid baseline counterexample list")
        conflicts = set()
        for sample in samples:
            if not isinstance(sample, list) or len(sample) != 4 or not all(isinstance(x, str) for x in sample):
                raise ValueError("Malformed baseline counterexample")
            root, workspace, operation, path = sample
            conflicts.add((root, workspace, operation, path))
        return [Rule(**row) for row in rows], conflicts

    def load(self) -> list[Rule]:
        rules, _ = self._read()
        return rules

    def matching(self, root: str, workspace: str, operation: str, path: str) -> tuple[str, ...]:
        try:
            return tuple(
                rule.id
                for rule in self.load()
                if rule.state == "active"
                and rule.root == root
                and rule.workspace == workspace
                and rule.matches(operation, path)
            )
        except OSError, ValueError, TypeError, RecursionError:
            return ()

    def update(
        self,
        additions: list[Rule],
        *,
        revoke: str | None = None,
        activate: str | None = None,
        bind_workspace: Workspace | None = None,
        conflicts: tuple[tuple[str, str, str, str], ...] = (),
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(self.path.with_suffix(".lock"), timeout=2):
            existing, history = self._read()
            history.update(conflicts)
            rules = {rule.id: rule for rule in existing}
            selected = revoke or activate
            if selected is not None:
                if selected not in rules:
                    raise ValueError("Unknown baseline ID")
                rule = rules[selected]
                if bind_workspace is not None:
                    if (
                        not activate
                        or not bind_workspace.id
                        or (rule.workspace and rule.workspace != bind_workspace.id)
                    ):
                        raise ValueError("Rule is already scoped to a different workspace")
                    if not same_directory(rule.root, bind_workspace.primary_cwd, realpath_fallback=True):
                        raise ValueError("Workspace primary directory does not match this rule")
                    # Keep a tombstone so relearning cannot revive the unscoped rule.
                    scoped = replace(
                        rule, workspace=bind_workspace.id, root=os.path.realpath(bind_workspace.primary_cwd)
                    )
                    if scoped.id != rule.id:
                        rules[rule.id] = replace(rule, state="revoked")
                        previous = rules.get(scoped.id)
                        if previous and previous.state == "revoked":
                            raise ValueError(
                                f"Target rule was revoked. Inspect {previous.id} before activating it directly"
                            )
                        if previous:
                            scoped = replace(
                                scoped, evidence=tuple(dict.fromkeys((*previous.evidence, *scoped.evidence)))[-64:]
                            )
                        rule = scoped
                rules[rule.id] = replace(rule, state="active" if activate else "revoked")
            for rule in additions:
                if any(
                    root == rule.root and workspace == rule.workspace and rule.matches(operation, path)
                    for root, workspace, operation, path in history
                ):
                    continue
                previous = rules.get(rule.id)
                if previous:
                    state = previous.state if previous.state in {"active", "revoked"} else rule.state
                    rule = replace(
                        rule, state=state, evidence=tuple(dict.fromkeys((*previous.evidence, *rule.evidence)))[-64:]
                    )
                rules[rule.id] = rule
            for key, rule in rules.items():
                if rule.state == "active" and any(
                    root == rule.root and workspace == rule.workspace and rule.matches(operation, path)
                    for root, workspace, operation, path in conflicts
                ):
                    rules[key] = replace(rule, state="revoked")
            data = json.dumps(
                {"version": 1, "rules": [asdict(rule) for rule in rules.values()], "counterexamples": sorted(history)},
                indent=2,
            ).encode()
            if len(data) > _MAX_BYTES or max(len(rules), len(history)) > MAX_RULES:
                raise ValueError("Too many approval baselines")
            atomic_write_owner_only_bytes(self.path, data)
