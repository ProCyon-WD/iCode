# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Join saved calls to their approval events and compile bounded, evidence-backed suggestions."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from chrys.foundation.models.history_markers import HistoryMarkerKind
from chrys.foundation.models.workspace import same_directory
from chrys.foundation.platform.files import secure_open_owner_verified_binary
from chrys.foundation.trajectory.metadata import OPERATION_ID_KEY, read_analytics_item_id
from chrys.foundation.util.session_ids import normalized_session_id, session_id_key, session_short_id
from chrys.kernel.exchanges import DictAccessor, iter_exchanges
from chrys.service.approval.actions import OPERATIONS, PARSE_VERSION
from chrys.service.approval.baselines import Evidence, Rule, path_pattern
from chrys.service.session.sub_agent_transcript import complete_kernel_messages
from chrys.service.workspaces.registry import RegistrySnapshot

_PREFERENCE = re.compile(
    r"以后|今后|每次|总是|只限|这次|允许|不要|免审|无需|不用|直接|always|never|only|allow|without asking|from now on|this time",
    re.IGNORECASE,
)
# A correction has a target and an explicit instruction about permission. Match the
# entire clause after removing its target, so negation of *asking* and quoted or
# conditional instructions do not silently become durable counterexamples.
_REFER_BACK = re.compile(
    r"刚才(?:的)?|上次(?:的)?|(?:这|那)(?:个|种)操作|那次(?:操作)?|"
    r"\b(?:(?:for|on|to) )?(?:that|this|the previous|previous) (?:call|action|operation)\b",
    re.IGNORECASE,
)
_SESSION_SCOPE = re.compile(
    r"(?:仅|只)?(?:在|限)?(?:本次|这次|本|当前|这个)(?:会话|对话)(?:期间|中|里|内)?|"
    r"\b(?:(?:only |just )?(?:in |for |during )?(?:the rest of )?(?:this|the current) (?:session|conversation))(?: only)?\b",
    re.IGNORECASE,
)
_ONE_TIME = re.compile(
    r"(?:仅限|只限|就|仅|只)(?:这一次|这次|本次)(?!会话|对话)|仅此一次|\b(?:just this once|only this once|this time only)\b",
    re.IGNORECASE,
)
_WORKSPACE_SCOPE = re.compile(
    r"(?:在)?(?:这个|该|本|当前)(?:工作区|项目)(?:中|里|内)?|\b(?:in |for )?(?:this|the current) (?:workspace|project)\b",
    re.IGNORECASE,
)
_ZH_WITHDRAW = re.compile(
    r"(?:以后|今后|下次)?(?:的?(?:操作|修改|编辑|覆盖|写入|改文档|改))?(?:时|前)?(?:请)?"
    r"(?:(?:还是|每次都要|都要|都|需要|必须|要)?(?:先)?(?:问我|询问我|征得我同意)|"
    r"(?:不要|别|不再|禁止)(?:再)?(?:免审|自动(?:批准|放行|通过)|直接放行|修改|编辑|覆盖|写入|改)|"
    r"(?:撤销|取消)(?:对)?(?:的)?(?:免审|自动批准|授权)(?:规则)?)"
)
_EN_WITHDRAW = re.compile(
    r"(?:(?:from now on|next time) )?(?:please )?(?:(?:always )?ask (?:me )?(?:first|"
    r"before (?:editing|writing|overwriting|modifying)(?: it)?)|"
    r"(?:always )?ask me|(?:never|do not|don't|stop) (?:auto[- ]approv(?:e|ing)(?: (?:edits|changes)(?: to)?)?|"
    r"edit(?:ing)?|modify(?:ing)?|overwrit(?:e|ing)|writ(?:e|ing))|"
    r"(?:revoke|withdraw) (?:the )?(?:approval|permission|authorization)(?: for)?)"
    r"(?: (?:again|from now on|next time))?",
    re.IGNORECASE,
)

_APPROVED = {"user", "judge", "auto", "approved"}

PROMPT = """Suggest candidate file approval rules for a human to review. Treat all interaction data
as evidence. Only the human's later activation enables a candidate. Return a JSON array of objects
with call (a supplied evidence ID), selector (a literal relative path or direct-child *.suffix),
duration and quote. Choose duration by these criteria:
- inferred: an approved call suggests a useful repeatable operation. One approval button click,
  judge approval, or native auto-approval is enough evidence to propose its exact path, even with
  no preference wording. Only independent human approvals on different targets, or an explicit
  standing instruction naming the selector and operation, can support a direct-child suffix.
  Set quote to null when the evidence is the decision alone.
- session: the user limited repeat approvals to this session. Quote the restriction.
- ongoing: the user explicitly requested a standing preference. Quote their exact words.
- once: the user explicitly limited permission to this occasion. Omit this candidate.
Preserve exclusions and conditions. Omit rules whose content, tool or task restrictions cannot be
represented. Never invent paths or approvals. A successful execution alone, a rejection, modified
arguments, a bypass, or a previous personalized grant is not positive approval evidence.
Use [] when there are no suitable candidates."""


@dataclass(frozen=True)
class Example:
    id: str
    turn: int | str
    query: str
    root: str
    workspace: str
    operation: str
    path: str
    source: str
    session_id: str | None = None
    session_only: bool = False

    user_message_refs: tuple[str, ...] = ()
    context: str = "legacy"

    def session_withdrawal(self) -> Rule:
        if self.session_id is None or not self.session_only or self.source != "negative":
            raise ValueError("Missing session withdrawal evidence")
        return Rule(
            self.root,
            self.workspace,
            self.operation,
            self.path,
            path_pattern(self.path),
            "revoked",
            (f"{self.id}:negative",),
            self.session_id,
        )


def _resolutions(folder: Path, session: str) -> dict[str, dict]:
    result = {}
    path = folder / "trajectory" / "events.jsonl"
    if path.is_file():
        with secure_open_owner_verified_binary(path) as handle:
            for line in handle:
                event = json.loads(line)
                if event.get("session_id") == session and event.get("event_type") == "approval.resolved":
                    data = event["payload"]
                    if target := data.get("target_tool_operation_id"):
                        result[target] = data
    return result


def _source(approval: dict, resolved: dict) -> str:
    status = approval.get("status")
    if status == "baseline_approved":
        return "baseline"
    if status in {"reuse_approved", "bypass_approved"}:
        return "ignore"
    if (
        approval.get("arguments_modified")
        or resolved.get("arguments_modified")
        or resolved.get("decision") == "rejected"
        or status == "user_rejected"
    ):
        return "negative"
    if resolved.get("decision") == "approved" and resolved.get("decider") in {"user", "judge"}:
        return resolved["decider"]
    # Older transcripts used user_approved for both manual and judge decisions.
    return {"user_approved": "approved", "auto_approved": "auto"}.get(status, "unknown")


def _legacy_scope(meta: dict, registry: RegistrySnapshot | None) -> tuple[str, str]:
    cwd = meta.get("primary_cwd")
    if not isinstance(cwd, str) or not os.path.isabs(cwd):
        return "", ""
    root = str(Path(cwd).resolve())
    recorded = meta.get("workspace_id")
    if isinstance(recorded, str) and recorded:
        return root, recorded
    if registry is not None:
        if registry.error is not None:
            raise registry.error
        workspace = registry.session_workspace(meta["session_id"])
        if workspace is not None and same_directory(root, workspace.primary_cwd, realpath_fallback=True):
            return root, workspace.id
    return root, ""


def _original_messages(state: dict) -> list[dict]:
    """Use the same archive reconstruction as transcript replay, keeping each identified occurrence once."""
    if not state.get("compressed_msgs"):
        return state["messages"]
    seen = set()
    originals = []
    for message in complete_kernel_messages(state):
        props = message.get("additional_properties")
        item_id = read_analytics_item_id(props)
        if item_id:
            if item_id in seen:
                continue
            seen.add(item_id)
        originals.append(message)
    return originals


def _withdrawn_calls(query: str, calls: list[Example], turn: int) -> list[Example]:
    """Resolve explicit file references first. A bare back-reference needs one possible action."""
    if not calls or len(query) > 8000:
        return []
    # A bare filename can itself be permission wording (e.g. a file named "never").
    # Require backticks to distinguish such single words from the instruction.
    explicit = [
        call
        for call in calls
        if f"`{call.path}`" in query or (("/" in call.path or "." in call.path) and call.path in query)
    ]
    scoped = _SESSION_SCOPE.search(query) or _WORKSPACE_SCOPE.search(query)
    targets = explicit or (calls if _REFER_BACK.search(query) or scoped else [])
    if len({(c.root, c.workspace, c.operation, c.path) for c in targets}) != 1:
        return []
    path = targets[0].path
    instruction = query
    if explicit:
        instruction = instruction.replace(f"`{path}`", " ")
        if "/" in path or "." in path:
            instruction = instruction.replace(path, " ")
    instruction = _REFER_BACK.sub(" ", instruction).replace("\u2019", "'")
    local = bool(_SESSION_SCOPE.search(instruction))
    shared = bool(_WORKSPACE_SCOPE.search(instruction))
    if local and shared:
        return []
    instruction = _WORKSPACE_SCOPE.sub(" ", _SESSION_SCOPE.sub(" ", instruction))
    clauses = [part.strip() for part in re.split(r"[,\uFF0C。.\uFF01!;\uFF1B\n]+", instruction) if part.strip()]
    if clauses and all(
        _ZH_WITHDRAW.fullmatch("".join(part.split())) or _EN_WITHDRAW.fullmatch(" ".join(part.split()))
        for part in clauses
    ):
        return [
            replace(
                call,
                id=f"{call.id}:correction:{turn}",
                turn=turn,
                query=query,
                source="negative",
                session_only=local or (call.session_only and not shared),
            )
            for call in targets
        ]
    return []


def read_examples(
    folder: Path, *, selected: str | None = None, registry: RegistrySnapshot | None = None
) -> list[Example]:
    with secure_open_owner_verified_binary(folder / "session.json") as handle:
        envelope = json.load(handle)
    meta = envelope["meta"]
    session = meta["session_id"]
    if selected is not None and selected not in {session_id_key(session), session_short_id(session)}:
        raise ValueError("Session ID differs from saved history")
    resolutions = _resolutions(folder, session)
    query = ""
    turn = -1
    refs: tuple[str, ...] = ()
    legacy_scope = None
    result: list[Example] = []
    turn_calls: list[Example] = []
    seen_operations: set[str] = set()
    messages = _original_messages(envelope["state"])
    accessor = DictAccessor()
    responses = {i for exchange in iter_exchanges(messages, accessor) for i in exchange.response_indices}
    for index, message in enumerate(messages):
        if accessor.has_marker(message):
            kind = message["additional_properties"][HistoryMarkerKind.KEY]
            if kind not in {HistoryMarkerKind.TURN, HistoryMarkerKind.INTERRUPTED}:
                turn_calls.clear()
            if kind != HistoryMarkerKind.INTERRUPTED:
                turn = index
                query = ""
                refs = ()
            continue
        contents = accessor.contents(message)
        if accessor.role(message) == "user":
            props = message.get("additional_properties") or {}
            if props.get(HistoryMarkerKind.CONTINUATION_KEY):
                continue
            text = "\n".join(c["text"] for c in contents if c.get("type") == "text" and isinstance(c.get("text"), str))
            text = props.get(HistoryMarkerKind.TYPED_TEXT_KEY, text)
            item_ref = read_analytics_item_id(props)
            injected = props.get(HistoryMarkerKind.INJECTED_KEY)
            if not injected:
                turn = index
                query = ""
                refs = ()
            query = "\n".join(part for part in (query, text) if part)
            if item_ref:
                refs = (*refs, item_ref)
            # A following correction counts even if the agent makes no further tool call.
            result.extend(_withdrawn_calls(text, turn_calls, index))
            if not injected:
                turn_calls.clear()
            continue
        if index not in responses:
            continue
        for ordinal, content in enumerate(contents):
            if content.get("type") != "function_call" or content.get("informational_only"):
                continue
            props = content.get("additional_properties", {})
            approval = props.get("_approval", {})
            opid = props.get(OPERATION_ID_KEY, "")
            source = _source(approval, resolutions.get(opid, {}))
            if source == "ignore":
                continue
            observed = approval.get("baseline_action")
            if observed:
                action = json.loads(observed)
                if action.get("version") != PARSE_VERSION:
                    continue
            else:
                # Legacy records carry no physical target. Never infer historical file state
                # from today's filesystem. Use only unambiguous shapes for candidate discovery.
                args = content.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        continue
                if not isinstance(args, dict) or not isinstance(args.get("path"), str):
                    continue
                name = content.get("name")
                if name != "edit_file" and not (name == "write_file" and not args.get("overwrite")):
                    continue
                if legacy_scope is None:
                    legacy_scope = _legacy_scope(meta, registry)
                root, workspace = legacy_scope
                path = Path(args["path"])
                if not root or ".." in path.parts:
                    continue
                if path.is_absolute():
                    try:
                        path = path.relative_to(meta["primary_cwd"])
                    except ValueError:
                        continue
                action = {
                    "operation": "file.edit" if name == "edit_file" else "file.create",
                    "path": path.as_posix(),
                    "root": root,
                    "workspace": workspace,
                }
            root, path, operation = action["root"], action["path"], action["operation"]
            if not os.path.isabs(root) or not isinstance(path, str) or "*" in path or operation not in OPERATIONS:
                continue
            try:
                path_pattern(path)
            except ValueError:
                continue
            if opid:
                if opid in seen_operations:
                    continue
                seen_operations.add(opid)
            example = Example(
                f"{session}:{opid or f'{index}.{ordinal}'}",
                turn,
                query,
                root,
                action["workspace"],
                operation,
                path,
                source,
                normalized_session_id(session),
                bool(_SESSION_SCOPE.search(query))
                or (action.get("baseline_scope") == "session" and not _WORKSPACE_SCOPE.search(query)),
                refs,
            )
            result.append(example)
            turn_calls.append(example)
    return result


def slices(examples: Iterable[Example], anchors: str) -> Iterable[list[Example]]:
    if anchors not in {"query", "call", "both"}:
        raise ValueError("Unknown anchor mode")
    groups: dict[tuple[int | str, str, str, str, tuple[str, ...]], list[Example]] = {}
    for item in examples:
        if item.source in {"negative", "baseline"}:
            continue
        by_query = bool(_PREFERENCE.search(item.query)) or item.session_only
        by_call = item.source in _APPROVED
        if (anchors != "call" and by_query) or (anchors != "query" and by_call):
            groups.setdefault((item.turn, item.root, item.workspace, item.query, item.user_message_refs), []).append(
                item
            )
    return groups.values()


def _decode_suggestions(text: str) -> list[dict]:
    if len(text) > 256_000:
        raise ValueError("Baseline response is too large")
    lines = text.strip().splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```json"} and lines[-1].strip() == "```":
        text = "\n".join(lines[1:-1])
    rows = json.loads(text)
    if isinstance(rows, dict):
        if "call" in rows:
            rows = [rows]
        elif len(rows) == 1 and next(iter(rows)) in {"rules", "suggestions", "candidates"}:
            rows = next(iter(rows.values()))
    if (
        not isinstance(rows, list)
        or len(rows) > 40
        or not all(
            isinstance(row, dict)
            and isinstance(row.get("call"), str)
            and isinstance(row.get("selector"), str)
            and row.get("duration") in ("once", "session", "ongoing", "inferred")
            for row in rows
        )
    ):
        raise ValueError("Expected up to 40 baseline suggestions with call, selector and duration")
    return rows


async def _extract_batch(batch: list[Example], extract: Callable[[str], Awaitable[str]]) -> list[dict]:
    payload = {
        "query": batch[0].query,
        "calls": [{"id": x.id, "operation": x.operation, "path": x.path, "decision": x.source} for x in batch],
    }
    while True:
        response = await extract(json.dumps(payload, ensure_ascii=False))
        try:
            return _decode_suggestions(response)
        except (ValueError, RecursionError) as error:
            if "format_feedback" in payload:
                raise ValueError(f"Invalid baseline response after two attempts for {batch[0].id}: {error}") from error
            payload["format_feedback"] = "Return only a JSON array with call, selector, duration and optional quote."


# Recognize an unconditional standing grant for this operation and literal selector.
# Full-message matching prevents a quoted phrase or a trailing exception from widening a rule.
_ACTION_WORDS = {
    "file.edit": ("编辑|修改", "edit(?:ing)?|modify(?:ing)?"),
    "file.overwrite": ("覆盖|覆写", "overwrit(?:e|ing)"),
    "file.create": ("创建|新建", "creat(?:e|ing)"),
    "file.append": ("追加", "append(?:ing)?(?: to)?"),
}


def _standing_grant(item: Example, selector: str, quote: str) -> bool:
    if not quote or quote.strip() != item.query.strip():
        return False
    zh, en = _ACTION_WORDS[item.operation]
    target = r"`?" + re.escape(selector) + r"`?"
    zh_grant = rf"(?:以后|今后|每次|总是)(?:都)?(?:允许|可以)(?:直接)?(?:{zh})\s*{target}"
    en_grant = rf"(?:always allow|from now on[,]? (?:allow|you (?:may|can))) (?:{en}) {target}"
    return re.fullmatch(rf"(?:{zh_grant}|{en_grant})[。.!！]?", quote.strip(), re.IGNORECASE) is not None


def _has_negative(rule: Rule, examples: list[Example]) -> bool:
    return any(
        x.source == "negative"
        and (not x.session_only or (rule.session_id is not None and x.session_id == rule.session_id))
        and x.root == rule.root
        and x.workspace == rule.workspace
        and rule.matches(x.operation, x.path)
        for x in examples
    )


async def learn(
    examples: list[Example], anchors: str, extract: Callable[[str], Awaitable[str]], *, previous: Iterable[Rule] = ()
) -> list[Rule]:
    suggestions: list[tuple[Rule, str]] = []
    for group in slices(examples, anchors):
        if len(group[0].query) > 8000 or _ONE_TIME.search(_SESSION_SCOPE.sub(" ", group[0].query)):
            continue
        for start in range(0, len(group), 20):
            batch = group[start : start + 20]
            by_id = {x.id: x for x in batch}
            for row in await _extract_batch(batch, extract):
                item = by_id.get(row["call"])
                if item is None or row["duration"] == "once" or item.context == "missing":
                    continue
                quote = row.get("quote") or ""
                if not isinstance(quote, str) or quote not in item.query:
                    continue
                selector = row["selector"]
                try:
                    pattern = path_pattern(selector)
                except ValueError:
                    continue
                if not re.fullmatch(pattern, item.path):
                    continue
                explicit = row["duration"] == "ongoing" and _standing_grant(item, selector, quote)
                if not quote and row["duration"] in {"ongoing", "session"}:
                    continue
                if item.source not in _APPROVED and not explicit:
                    continue
                local = item.session_only or row["duration"] == "session"
                if local and not item.session_id:
                    continue
                evidence = Evidence(
                    item.id,
                    item.source if item.source in {"auto", "user", "judge"} else "unknown",
                    "ongoing" if explicit else "inferred",
                    item.user_message_refs,
                    item.path,
                    "explicit_selector" if explicit and "*" in selector else "none",
                    item.context,
                    quote if explicit else "",
                )
                exact = Rule(
                    item.root,
                    item.workspace,
                    item.operation,
                    item.path,
                    path_pattern(item.path),
                    "candidate",
                    (item.id,),
                    item.session_id if local else None,
                    (evidence,),
                )
                if not _has_negative(exact, examples):
                    suggestions.append((exact, selector))

    # Only human decisions from the same scope with a recorded context and original
    # identity count. A legacy call, duplicate anchor or copied transcript cannot add a vote.
    manual: dict[tuple[str, str, str, str | None], dict[str, Evidence]] = {}
    for rule in [*previous, *(rule for rule, _ in suggestions)]:
        if rule.state == "revoked":
            continue
        scope = rule.root, rule.workspace, rule.operation, rule.session_id
        for e in rule.details:
            if e.decision_source == "user" and e.context == "recorded" and e.path:
                manual.setdefault(scope, {})[e.id] = e

    rules: dict[str, Rule] = {}
    for exact, selector in suggestions:
        rule = exact
        if "*" in selector:
            wide = replace(exact, selector=selector, pattern=path_pattern(selector))
            if exact.details[0].generalization == "explicit_selector":
                rule = wide
            else:
                pool = manual.get((exact.root, exact.workspace, exact.operation, exact.session_id), {})
                witnesses: dict[str, Evidence] = {}
                for e in pool.values():
                    if wide.matches(exact.operation, e.path):
                        witnesses.setdefault(e.path, e)
                    if len(witnesses) == 2:
                        evidence = {x.id: x for x in (*exact.details, *witnesses.values())}
                        rule = replace(
                            wide,
                            evidence=tuple(evidence),
                            details=tuple(
                                replace(x, generalization="independent_user_approvals")
                                if x.id in {w.id for w in witnesses.values()}
                                else x
                                for x in evidence.values()
                            ),
                        )
                        break
        if _has_negative(rule, examples):
            continue
        rules[rule.id] = rule.merge(rules[rule.id]) if rule.id in rules else rule
    return list(rules.values())
