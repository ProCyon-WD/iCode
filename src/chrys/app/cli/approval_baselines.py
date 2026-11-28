# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Extract and manage personalized approval rules with an iCode model profile."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from typing import TYPE_CHECKING

from chrys.app.cli.launch_cwd import resolve_workspace_selector
from chrys.foundation.branding import APP_COMMAND
from chrys.foundation.config.settings import resolve_sessions_dir
from chrys.foundation.platform import get_platform
from chrys.foundation.util.session_ids import normalized_session_id, session_short_id
from chrys.orchestration.startup import bootstrap_runtime
from chrys.service.approval.baseline_learning import PROMPT, learn, read_examples
from chrys.service.approval.baselines import BaselineStore
from chrys.service.workspaces.registry import WorkspaceRegistry

if TYPE_CHECKING:
    from pathlib import Path


async def _learn(config_dir: Path, store: BaselineStore, args: argparse.Namespace) -> int:
    from chrys.kernel import Message
    from chrys.service.llm.clients import scoped_client
    from chrys.service.llm.one_shot import get_final_response
    from chrys.service.profiles.models.options import effective_chat_options
    from chrys.service.profiles.models.registry import ModelProfileRegistry

    registry = ModelProfileRegistry()
    registry.load_profiles(config_dir / "models")
    profile = registry.get(args.model)
    if profile is None:
        raise ValueError("Unknown iCode model profile ID")
    sessions = resolve_sessions_dir(config_dir, create=False)
    selected = normalized_session_id(args.session)
    if selected is None:
        raise ValueError("Expected a full or short iCode session ID")
    folder = sessions / session_short_id(selected)
    if folder.parent != sessions or not folder.is_dir() or folder.is_symlink():
        raise ValueError("Unknown session")
    examples = read_examples(
        folder, selected=selected, registry=WorkspaceRegistry(config_dir / "workspaces.json").snapshot()
    )
    if not examples:
        sys.stdout.write("No supported approval evidence in this session.\n")
        return 0
    async with scoped_client(profile) as client:

        async def extract(payload: str) -> str:
            response = await get_final_response(
                client,
                [Message("system", [PROMPT]), Message("user", [payload])],
                stream=profile.stream,
                options=effective_chat_options(profile),
                timeout=profile.http_read_timeout,
            )
            return response.text or ""

        rules = await learn(examples, args.anchors, extract)
    conflicts = tuple((x.root, x.workspace, x.operation, x.path) for x in examples if x.source == "negative")
    if rules or conflicts:
        store.update(rules, conflicts=conflicts)
    sys.stdout.write(
        f"Validated {len(rules)} baseline suggestion(s); use 'approval baseline list' to inspect current states.\n"
    )
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=f"{APP_COMMAND} approval baseline")
    actions = parser.add_subparsers(dest="action")
    actions.add_parser("list", help="Show rules, states, regex and evidence as JSON")
    for action in ("activate", "revoke"):
        sub = actions.add_parser(action, help=f"{action.title()} one rule by ID")
        sub.add_argument("id")
        if action == "activate":
            sub.add_argument("--workspace", help="Bind a legacy rule to a workspace by name or ID when activating it")
    collect = actions.add_parser("learn", help="Extract rules from a saved session")
    collect.add_argument("--session", required=True)
    collect.add_argument("--model", required=True, help="An existing iCode model profile ID")
    collect.add_argument("--anchors", choices=("query", "call", "both"), default="both")
    args = parser.parse_args(argv)
    bootstrap_runtime(configure_stdio=True, setup_telemetry=False)
    config_dir = get_platform().config_dir
    store = BaselineStore(config_dir)
    try:
        if args.action == "learn":
            return asyncio.run(_learn(config_dir, store, args))
        if args.action == "revoke":
            store.update([], revoke=args.id)
        elif args.action == "activate":
            workspace = None
            if args.workspace is not None:
                workspace, _ = resolve_workspace_selector(args.workspace)
            store.update([], activate=args.id, bind_workspace=workspace)
        else:
            sys.stdout.write(
                json.dumps([{"id": r.id, **asdict(r)} for r in store.load()], ensure_ascii=True, indent=2) + "\n"
            )
        return 0
    except (ValueError, TypeError, OSError, KeyError, RecursionError) as error:
        sys.stderr.write(f"Could not process approval baselines: {error}\n")
        return 1
