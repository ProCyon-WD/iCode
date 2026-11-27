# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Personalized approvals across extraction, persistence, middleware and both real tools."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from chrys.foundation.events.bus import EventBus
from chrys.foundation.events.types import ApprovalRequest, ApprovalResponse
from chrys.foundation.models.session_env import SessionEnvironment
from chrys.foundation.models.workspace import Workspace
from chrys.kernel.middleware import FunctionInvocationContext
from chrys.service.agent_middleware.control.approval import ApprovalMiddleware
from chrys.service.approval.actions import parse_action, parse_literal
from chrys.service.approval.baseline_learning import Example, learn, read_examples
from chrys.service.approval.baselines import BaselineStore, Rule, path_pattern
from chrys.service.approval.policy import ApprovalPolicy
from chrys.service.approval.reuse_binding import ApprovalReuseBinding
from chrys.service.profiles.agents.schema import ApprovalConfig
from chrys.service.tools.builtins.filesystem import FilesystemTools
from chrys.service.tools.builtins.shell import ShellTools


def test_matching_scope_corruption_and_revocation(tmp_path):
    store = BaselineStore(tmp_path)
    rule = Rule(str(tmp_path), "workspace", "file.edit", "docs/*.md", path_pattern("docs/*.md"), "active", ("event",))
    store.update([rule])

    def match(path, workspace="workspace", op="file.edit"):
        return store.matching(str(tmp_path), workspace, op, path)

    assert match("docs/guide.md") == (rule.id,)
    assert not match("docs/sub/guide.md")
    assert not match("docs/guide.md", workspace="other")
    assert not match("docs/guide.md", op="file.append")
    store.update([], revoke=rule.id)
    store.update([rule])
    assert not match("docs/guide.md")
    store.update([], activate=rule.id)
    assert match("docs/guide.md")
    store.path.write_text("bad")
    assert not match("docs/guide.md")


@pytest.mark.parametrize(
    "command",
    [
        "cd docs && cat <<'END' > out.md\nhello\nEND",
        "cat <<END > out.md\nhello\nEND",
        "cat <<'END' > out.md\nx\nEND\nls\nEND",
        "cat <<'END' > out.md\na\nEND\npwd",
        "cat notes.md > out.md",
        "ls | cat",
        "cat <<'END' > out.md/\nhello\nEND",
    ],
)
def test_opaque_shell_commands(command):
    assert parse_literal(command) is None


@pytest.mark.skipif(os.name != "posix", reason="POSIX literal Bash redirection")
async def test_one_rule_approves_both_real_tools_and_delegates_compound(tmp_path):
    (tmp_path / "docs").mkdir()
    target = tmp_path / "docs" / "guide.md"
    target.write_text("before\n")
    runtime = SessionEnvironment.capture("session", Workspace.from_cwd(str(tmp_path)))
    runtime = replace(
        runtime,
        platform=replace(
            runtime.platform, config_dir=tmp_path / "config", shell=replace(runtime.platform.shell, name="bash")
        ),
    )
    tools = [*FilesystemTools(runtime).tools(), *ShellTools(runtime).tools()]
    binding = ApprovalReuseBinding(runtime, tools)
    policy = ApprovalPolicy(ApprovalConfig(default="require"))
    bus = EventBus()
    middleware = ApprovalMiddleware(policy, bus, workspace_cwd=str(tmp_path), reuse=binding)
    requests = []

    async def reject(event):
        requests.append(event)
        await bus.publish(ApprovalResponse(request_id=event.request_id, approved=False))

    await bus.subscribe(ApprovalRequest, reject)
    rule = Rule(str(tmp_path), "", "file.overwrite", "docs/*.md", path_pattern("docs/*.md"), "active", ("s:1",))
    binding.baselines.update([rule])

    async def invoke(name, args):
        tool = next(tool for tool in tools if tool.name == name)
        context = FunctionInvocationContext(tool, args)

        async def execute():
            context.result = await tool.invoke(arguments=args, skip_parsing=True)

        await middleware.process(context, execute)
        return context.result

    try:
        await invoke("write_file", {"path": "docs/guide.md", "content": "native", "overwrite": True})
        assert target.read_text() == "native"
        await invoke("bash", {"command": "cat <<'END' > docs/guide.md\nliteral text\nEND", "reason": "update"})
        assert target.read_text() == "literal text\n"
        assert not requests
        decisions = middleware.drain_decisions()
        assert [d["status"] for d in decisions] == ["baseline_approved"] * 2
        assert all(json.loads(d["baseline_ids"]) == [rule.id] for d in decisions)
        await invoke("bash", {"command": "cd docs && cat <<'END' > guide.md\nother\nEND", "reason": "update"})
        assert len(requests) == 1
        assert target.read_text() == "literal text\n"
    finally:
        await middleware.close()


def test_parse_scope_and_operation(tmp_path):
    (tmp_path / "docs").mkdir()
    args = {"path": "docs/a.md", "overwrite": True}
    assert parse_action("write_file", args, str(tmp_path)).operation == "file.create"
    (tmp_path / "docs" / "a.md").touch()
    assert parse_action("write_file", args, str(tmp_path)).operation == "file.overwrite"
    assert parse_action("write_file", {"path": "missing/a.md"}, str(tmp_path)) is None


@pytest.mark.parametrize("anchors", ["both", "query", "call"])
async def test_learn_one_slice_and_replay(tmp_path, anchors):
    item = Example(
        "s:1", 1, "以后允许直接覆盖 docs/*.md", str(tmp_path), "", "file.overwrite", "docs/a.md", "user", True
    )
    answer = [{"call": item.id, "selector": "docs/*.md", "duration": "ongoing", "quote": item.query}]
    llm = AsyncMock(return_value=json.dumps(answer))
    rules = await learn([item], anchors, llm)
    assert len(rules) == 1 and rules[0].state == "active"
    llm.assert_awaited_once()
    rejected = replace(item, id="s:2", source="negative", path="docs/private.md")
    assert not await learn([item, rejected], anchors, llm)
    inferred = replace(item, query="Please update the guide")
    llm.return_value = json.dumps([{**answer[0], "quote": inferred.query, "duration": "inferred"}])
    assert (await learn([inferred], "call", llm))[0].state == "candidate"
    assert not await learn([replace(item, source="baseline")], "both", llm)


def test_session_joins_actual_decider_and_ignores_automatic_reuse(tmp_path):
    action = json.dumps(
        {"root": str(tmp_path), "workspace": "", "version": 1, "operation": "file.overwrite", "path": "docs/a.md"}
    )

    def call(oid, status):
        return {
            "type": "function_call",
            "additional_properties": {
                "_chrys_operation_id": oid,
                "_approval": {"status": status, "baseline_action": action},
            },
        }

    session = {
        "meta": {"session_id": "s"},
        "state": {
            "messages": [
                {"role": "user", "contents": [{"type": "text", "text": "请更新文档"}]},
                {"role": "assistant", "contents": [call("one", "user_approved"), call("two", "baseline_approved")]},
            ]
        },
    }
    (tmp_path / "session.json").write_text(json.dumps(session))
    folder = tmp_path / "trajectory"
    folder.mkdir()
    (folder / "events.jsonl").write_text(
        json.dumps(
            {
                "session_id": "s",
                "event_type": "approval.resolved",
                "payload": {"target_tool_operation_id": "one", "decision": "approved", "decider": "judge"},
            }
        )
        + "\n"
    )
    assert [e.source for e in read_examples(tmp_path)] == ["judge", "baseline"]


def test_conflict_survives_later_learning_session(tmp_path):
    store = BaselineStore(tmp_path)
    rule = Rule(str(tmp_path), "", "file.overwrite", "docs/*.md", path_pattern("docs/*.md"), "active", ("s:1",))
    store.update([], conflicts=((str(tmp_path), "", "file.overwrite", "docs/private.md"),))
    store.update([rule])
    assert not store.matching(str(tmp_path), "", "file.overwrite", "docs/public.md")


@pytest.mark.skipif(os.name != "posix", reason="Descriptor-relative POSIX redirection")
def test_opened_literal_target_cannot_follow_changed_parent(tmp_path):
    from chrys.service.tools.approval_targets import AuthorizedLiteral, write_authorized_literal

    real = tmp_path / "real"
    real.mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    command = "cat <<'TEXT' > docs/a.md\nhello\nTEXT"
    plan = AuthorizedLiteral(command, "docs/a.md", "hello\n", False, False)
    docs.rmdir()
    docs.symlink_to(real, target_is_directory=True)
    with pytest.raises(OSError):
        write_authorized_literal(plan, command, str(tmp_path))
    assert not (real / "a.md").exists()


def test_atomic_create_cannot_replace_a_concurrent_file(tmp_path, monkeypatch):
    from chrys.service.tools.approval_targets import ApprovedTargets, approved_targets, file_write_target
    from chrys.service.tools.builtins import filesystem

    target = tmp_path / "new.md"
    original_link = os.link

    def competing_create(source, destination):
        target.write_bytes(b"concurrent content")
        return original_link(source, destination)

    monkeypatch.setattr(os, "link", competing_create)
    with (
        approved_targets(ApprovedTargets(files=(file_write_target(str(target)),), existed=False)),
        pytest.raises(FileExistsError),
    ):
        filesystem._atomic_write(str(target), "new content")
    assert target.read_bytes() == b"concurrent content"
