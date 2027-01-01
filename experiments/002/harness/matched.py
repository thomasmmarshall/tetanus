"""Offline Study 002 runner contract. The caller supplies the generation backend."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable


class Checkpoint(Enum):
    INSTRUCT_2507 = "Qwen/Qwen3-4B-Instruct-2507"
    THINKING_2507 = "Qwen/Qwen3-4B-Thinking-2507"
    HYBRID_1_7B = "Qwen/Qwen3-1.7B"
    HYBRID_8B = "Qwen/Qwen3-8B"


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    prompt: str
    choices: tuple[str, ...]
    expected: str


@dataclass(frozen=True)
class Arm:
    id: str
    checkpoint: Checkpoint
    # Opaque identity from the reviewed manifest, including weights and template hashes.
    artifact_id: str
    quantization: str
    reasoning_limit: int
    # Fixed-mode 2507 templates take no enable_thinking override.
    enable_thinking: bool | None = None
    # Identity of the registered forced closure, including any injected text.
    closure_policy: str | None = None

    @property
    def thinks(self) -> bool:
        return self.checkpoint is Checkpoint.THINKING_2507 or self.enable_thinking is True


@dataclass(frozen=True)
class Settings:
    development_families: frozenset[str]
    final_limit: int
    context_limit: int
    seed: int


@dataclass(frozen=True)
class Request:
    """Render using arm.artifact_id, sample greedily in a fresh context.

    Choices constrain only the final phase. The adapter owns token-level transitions
    and must stop at the specified limits, without clipping the rendered prompt.
    """
    arm: Arm
    prompt: str
    choices: tuple[str, ...]
    final_limit: int
    context_limit: int
    seed: int


class ReasoningStop(Enum):
    DISABLED = "disabled"
    NATURAL = "natural"
    CAPPED = "capped"
    INTERRUPTED = "interrupted"
    CLOSURE_INTERRUPTED = "closure_interrupted"


class FinalStop(Enum):
    COMPLETE = "complete"
    FINAL_LIMIT = "final_limit"
    CONTEXT_LIMIT = "context_limit"
    INVALID = "invalid"


@dataclass(frozen=True)
class Receipt:
    prompt_tokens: int
    reasoning_tokens: int
    boundary_tokens: int
    final_tokens: int
    elapsed_ns: int
    reasoning_stop: ReasoningStop
    final_stop: FinalStop
    answer: str | None
    required_boundary_tokens: int | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.reasoning_tokens + self.boundary_tokens + self.final_tokens


@dataclass(frozen=True)
class Row:
    case_id: str
    family: str
    arm_id: str
    reason_limit: int
    final_limit: int
    seed: int
    receipt: Receipt
    correct: bool


class RunAborted(RuntimeError):
    def __init__(self, case_id: str, arm_id: str, completed: tuple[Row, ...]):
        super().__init__(f"generation or receipt validation failed for {case_id}/{arm_id}")
        self.completed = completed


def _positive(value: int) -> bool:
    return type(value) is int and value > 0


def _validate_plan(cases: tuple[Case, ...], arms: tuple[Arm, ...], settings: Settings) -> None:
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("cases must have unique IDs")
    if not settings.development_families or not all(
        case.family in settings.development_families for case in cases
    ):
        raise ValueError("all cases must belong to allowlisted development families")
    if not all(
        case.id and case.prompt and len(set(case.choices)) == len(case.choices)
        and len(case.choices) >= 2 and all(label and label == label.strip() for label in case.choices)
        and case.expected in case.choices for case in cases
    ):
        raise ValueError("invalid prompt, choices or answer key")
    if (
        not _positive(settings.final_limit) or not _positive(settings.context_limit)
        or settings.final_limit >= settings.context_limit
        or type(settings.seed) is not int or not 0 <= settings.seed <= 2**32 - len(cases)
    ):
        raise ValueError("invalid limits or seed schedule")
    if len(arms) < 2 or len({arm.id for arm in arms}) != len(arms):
        raise ValueError("at least two uniquely named arms are required")
    if len({arm.quantization for arm in arms}) != 1:
        raise ValueError("arms must use the same quantization policy")

    checkpoints = {arm.checkpoint for arm in arms}
    if checkpoints == {Checkpoint.INSTRUCT_2507, Checkpoint.THINKING_2507}:
        if any(arm.enable_thinking is not None for arm in arms):
            raise ValueError("use the native fixed-mode 2507 templates")
    elif checkpoints == {Checkpoint.HYBRID_1_7B, Checkpoint.HYBRID_8B}:
        if not all(type(arm.enable_thinking) is bool for arm in arms) or len({
            arm.enable_thinking for arm in arms
        }) != 1:
            raise ValueError("choose the same explicit hybrid mode in every arm")
        if len({arm.reasoning_limit for arm in arms}) != 1:
            raise ValueError("match reasoning caps across sizes")
    else:
        raise ValueError("compare the 2507 checkpoints or the original hybrid sizes separately")
    if len({arm.closure_policy for arm in arms if arm.thinks}) > 1:
        raise ValueError("use one forced closure policy across thinking arms")

    for arm in arms:
        if not (arm.id and arm.artifact_id and arm.quantization):
            raise ValueError("missing arm identity")
        if type(arm.reasoning_limit) is not int:
            raise ValueError("invalid reasoning limit")
        if arm.thinks:
            if not 0 < arm.reasoning_limit < settings.context_limit - settings.final_limit:
                raise ValueError("thinking arm needs a separate positive reasoning allocation")
            if not arm.closure_policy:
                raise ValueError("thinking arm needs a registered closure policy")
        elif arm.reasoning_limit != 0 or arm.closure_policy is not None:
            raise ValueError("non-thinking arm cannot reserve reasoning or force closure")
    for checkpoint in checkpoints:
        if len({arm.artifact_id for arm in arms if arm.checkpoint is checkpoint}) != 1:
            raise ValueError("use one verified artifact per checkpoint")
    if len({arm.artifact_id for arm in arms}) != len(checkpoints):
        raise ValueError("distinct checkpoints must use distinct verified artifacts")


def _validate_receipt(request: Request, receipt: Receipt) -> None:
    counts = (
        receipt.prompt_tokens, receipt.reasoning_tokens, receipt.boundary_tokens,
        receipt.final_tokens, receipt.elapsed_ns,
    )
    if not all(type(count) is int and count >= 0 for count in counts) or not receipt.prompt_tokens:
        raise ValueError("invalid receipt counts")
    if (
        receipt.total_tokens > request.context_limit
        or receipt.reasoning_tokens > request.arm.reasoning_limit
        or receipt.final_tokens > request.final_limit
    ):
        raise ValueError("receipt exceeded a token ceiling")

    reason = receipt.reasoning_stop
    final = receipt.final_stop
    if not isinstance(reason, ReasoningStop) or not isinstance(final, FinalStop):
        raise ValueError("unknown phase termination")
    if reason is not ReasoningStop.CLOSURE_INTERRUPTED and receipt.required_boundary_tokens is not None:
        raise ValueError("unexpected closure length evidence")
    if not request.arm.thinks:
        if reason is not ReasoningStop.DISABLED or receipt.boundary_tokens != 0:
            raise ValueError("unexpected reasoning phase in non-thinking arm")
    elif reason is ReasoningStop.INTERRUPTED:
        if final is not FinalStop.CONTEXT_LIMIT or receipt.boundary_tokens or receipt.final_tokens:
            raise ValueError("final phase reported after interrupted reasoning")
    elif reason is ReasoningStop.CLOSURE_INTERRUPTED:
        available = request.context_limit - receipt.prompt_tokens - receipt.reasoning_tokens
        if (
            final is not FinalStop.CONTEXT_LIMIT
            or receipt.reasoning_tokens != request.arm.reasoning_limit
            or not _positive(receipt.required_boundary_tokens)
            or receipt.required_boundary_tokens <= available
            or receipt.boundary_tokens not in (0, available)
            or receipt.final_tokens
            or receipt.answer is not None
        ):
            raise ValueError("invalid interrupted forced closure receipt")
    else:
        if reason is ReasoningStop.DISABLED or not receipt.boundary_tokens:
            raise ValueError("missing thinking boundary")
        at_cap = receipt.reasoning_tokens == request.arm.reasoning_limit
        if (reason is ReasoningStop.CAPPED) != at_cap:
            raise ValueError("inconsistent reason-cap receipt")

    if (
        final is FinalStop.CONTEXT_LIMIT and reason is not ReasoningStop.CLOSURE_INTERRUPTED
        and receipt.total_tokens != request.context_limit
    ):
        raise ValueError("context stop before context was full")
    if final is FinalStop.FINAL_LIMIT and receipt.final_tokens != request.final_limit:
        raise ValueError("final stop before final budget was spent")
    if final is FinalStop.COMPLETE and (
        not receipt.final_tokens or receipt.answer not in request.choices
    ):
        raise ValueError("completed reply must contain an exact allowed label")


def run_matched(
    cases: Iterable[Case],
    arms: Iterable[Arm],
    settings: Settings,
    backend: Callable[[Request], Receipt],
) -> tuple[Row, ...]:
    """Run case-major matched cells once. Fail closed and retain prior valid rows."""
    cases = tuple(cases)
    arms = tuple(arms)
    _validate_plan(cases, arms, settings)
    completed = []
    for offset, case in enumerate(cases):
        seed = settings.seed + offset
        for arm in arms:
            request = Request(arm, case.prompt, case.choices, settings.final_limit,
                              settings.context_limit, seed)
            try:
                receipt = backend(request)
                _validate_receipt(request, receipt)
            except Exception as exc:
                raise RunAborted(case.id, arm.id, tuple(completed)) from exc
            completed.append(Row(
                case.id, case.family, arm.id, arm.reasoning_limit, settings.final_limit,
                seed, receipt,
                receipt.final_stop is FinalStop.COMPLETE and receipt.answer == case.expected,
            ))
    return tuple(completed)


def summarize(rows: Iterable[Row]) -> dict[tuple[str, str], Counter]:
    """Return per-arm and family counts. Derive rates from the episode denominator."""
    groups = {}
    for row in rows:
        counts = groups.setdefault((row.arm_id, row.family), Counter())
        receipt = row.receipt
        counts.update({
            "episodes": 1,
            "correct": int(row.correct),
            f"reasoning_{receipt.reasoning_stop.value}": 1,
            f"stop_{receipt.final_stop.value}": 1,
            "prompt_tokens": receipt.prompt_tokens,
            "reasoning_tokens": receipt.reasoning_tokens,
            "boundary_tokens": receipt.boundary_tokens,
            "final_tokens": receipt.final_tokens,
            "total_tokens": receipt.total_tokens,
            "elapsed_ns": receipt.elapsed_ns,
        })
    return groups
