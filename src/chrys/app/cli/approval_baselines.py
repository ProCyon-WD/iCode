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
from chrys.foundation.platform.files import secure_open_owner_verified_binary
from chrys.foundation.util.session_ids import normalized_session_id, session_short_id
from chrys.orchestration.startup import bootstrap_runtime
from chrys.service.approval.baseline_learning import PROMPT, learn, read_examples
from chrys.service.approval.baselines import BaselineStore
from chrys.service.workspaces.registry import WorkspaceRegistry

if TYPE_CHECKING:
    from pathlib import Path


def _saved_session(config_dir: Path, selector: str) -> tuple[Path, str]:
    selected = normalized_session_id(selector)
    if selected is None:
        raise ValueError("Expected a full or short iCode session ID")
    sessions = resolve_sessions_dir(config_dir, create=False)
    folder = sessions / session_short_id(selected)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Unknown session")
    return folder, selected


def _scope_session_id(config_dir: Path, selector: str) -> str:
    folder, selected = _saved_session(config_dir, selector)
    with secure_open_owner_verified_binary(folder / "session.json") as handle:
        recorded = json.load(handle)["meta"]["session_id"]
    full = normalized_session_id(recorded)
    if full is None or selected not in {full, session_short_id(full)}:
        raise ValueError("Session ID differs from saved history")
    return full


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
    folder, selected = _saved_session(config_dir, args.session)
    examples = read_examples(
        folder, selected=selected, registry=WorkspaceRegistry(config_dir / "workspaces.json").snapshot()
    )
    if missing := sum(e.context == "missing" for e in examples):
        sys.stdout.write(f"Skipped {missing} approval record(s) with unavailable original user guidance.\n")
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

        rules = await learn(examples, args.anchors, extract, previous=store.load())
    negatives = [x for x in examples if x.source == "negative" and x.context != "missing"]
    conflicts = tuple((x.root, x.workspace, x.operation, x.path) for x in negatives if not x.session_only)
    withdrawals = tuple(x.session_withdrawal() for x in negatives if x.session_only)
    if rules or negatives:
        store.update(rules, conflicts=conflicts, session_withdrawals=withdrawals)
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
        target = sub.add_mutually_exclusive_group()
        target.add_argument("--session", help="Apply this decision only to the selected saved session")
        if action == "activate":
            sub.add_argument(
                "--selector", help="Explicitly authorize a direct-child suffix covering this exact candidate"
            )
            target.add_argument(
                "--workspace", help="Bind a legacy rule to a workspace by name or ID when activating it"
            )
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
        session = None
        if args.action in {"activate", "revoke"} and args.session is not None:
            session = _scope_session_id(config_dir, args.session)
        if args.action == "revoke":
            store.update([], revoke=args.id, session_id=session)
        elif args.action == "activate":
            workspace = None
            if args.workspace is not None:
                workspace, _ = resolve_workspace_selector(args.workspace)
            store.update([], activate=args.id, bind_workspace=workspace, session_id=session, selector=args.selector)
        else:
            sys.stdout.write(
                json.dumps(
                    [
                        {
                            "id": r.id,
                            "scope": r.scope,
                            **asdict(r),
                            "inference_types": r.inference_types,
                            "generalization": r.generalization,
                            "details": [asdict(e) for e in r.review_evidence()],
                        }
                        for r in store.load()
                    ],
                    ensure_ascii=True,
                    indent=2,
                )
                + "\n"
            )
        return 0
    except (ValueError, TypeError, OSError, KeyError, RecursionError) as error:
        sys.stderr.write(f"Could not process approval baselines: {error}\n")
        return 1
