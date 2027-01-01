"""Token-level generation for the matched 2507 development study."""
from dataclasses import replace
from time import monotonic_ns

from harness.matched import FinalStop, ReasoningStop, Receipt


def _constraint(choices, prepared, session):
    paths = prepared.label_tokens
    if set(paths) != set(choices) or not session.is_eog(prepared.answer_end):
        raise ValueError("final paths or end token disagree with the registered constraint")

    successors = {}
    labels = {}
    for label, tokens in paths.items():
        if (not tokens or prepared.thought_end in tokens or any(map(session.is_eog, tokens))
                or session.detokenize(tokens) != label or tokens in labels):
            raise ValueError("invalid exact label token path")
        labels[tokens] = label
        full_path = (*tokens, prepared.answer_end)
        for index, token in enumerate(full_path):
            successors.setdefault(full_path[:index], set()).add(token)
    return successors, labels


def _final(context, request, prepared, constraint, receipt):
    successors, labels = constraint
    prefix = ()
    for _ in range(request.final_limit):
        if receipt.total_tokens == request.context_limit:
            return replace(receipt, final_stop=FinalStop.CONTEXT_LIMIT)
        allowed = tuple(sorted(successors[prefix]))
        token = context.greedy(allowed)
        if token not in allowed:
            raise RuntimeError("runtime violated exact label constraint")
        receipt = replace(receipt, final_tokens=receipt.final_tokens + 1)
        if token == prepared.answer_end:
            return replace(receipt, final_stop=FinalStop.COMPLETE, answer=labels[prefix])
        prefix = (*prefix, token)
        if (receipt.total_tokens < request.context_limit
                and receipt.final_tokens < request.final_limit):
            context.append((token,))
    return receipt


def _think(context, request, prepared, receipt, session):
    for _ in range(request.arm.reasoning_limit):
        if receipt.total_tokens == request.context_limit:
            return replace(receipt, final_stop=FinalStop.CONTEXT_LIMIT)
        token = context.greedy()
        if session.is_eog(token):
            raise RuntimeError("runtime sampled an end-of-generation token in thought")
        if token == prepared.thought_end:
            context.append((token,))
            return replace(receipt, boundary_tokens=1, reasoning_stop=ReasoningStop.NATURAL)
        context.append((token,))
        receipt = replace(receipt, reasoning_tokens=receipt.reasoning_tokens + 1)

    closure = prepared.forced_closure
    if len(closure) > request.context_limit - receipt.total_tokens:
        return replace(receipt, reasoning_stop=ReasoningStop.CLOSURE_INTERRUPTED,
                       final_stop=FinalStop.CONTEXT_LIMIT, required_boundary_tokens=len(closure))
    context.append(closure)
    return replace(receipt, boundary_tokens=len(closure), reasoning_stop=ReasoningStop.CAPPED)


def validate_prepared(request, prepared, session):
    """Apply the generation-side token checks without opening a context."""
    constraint = _constraint(request.choices, prepared, session)
    if request.arm.thinks:
        if (prepared.thought_end is None or session.is_eog(prepared.thought_end)
                or prepared.forced_closure != (prepared.thought_end,)):
            raise ValueError("invalid registered thought delimiter")
    elif prepared.thought_end is not None or prepared.forced_closure:
        raise ValueError("non-thinking arm supplied a thought delimiter")
    if not 0 < len(prepared.prompt_tokens) <= request.context_limit:
        raise ValueError("prompt exceeds context or is empty")
    return constraint


class LiveAdapter:
    """Bind one verified checkpoint and allocate a fresh context per request."""

    def __init__(self, session, prepare_request, clock=monotonic_ns):
        self.session = session
        self.prepare_request = prepare_request
        self.clock = clock

    def __call__(self, request):
        begin = self.clock()
        prepared = self.prepare_request(self.session.verified, request, self.session)
        constraint = validate_prepared(request, prepared, self.session)
        thinks = request.arm.thinks
        prompt_count = len(prepared.prompt_tokens)
        receipt = Receipt(
            prompt_count, 0, 0, 0, 0,
            ReasoningStop.INTERRUPTED if thinks else ReasoningStop.DISABLED,
            FinalStop.FINAL_LIMIT, None,
        )
        with self.session.open_context(request.context_limit, request.seed) as context:
            context.append(prepared.prompt_tokens)
            if thinks:
                receipt = _think(context, request, prepared, receipt, self.session)
            if receipt.final_stop is not FinalStop.CONTEXT_LIMIT:
                receipt = _final(context, request, prepared, constraint, receipt)
        return replace(receipt, elapsed_ns=self.clock() - begin)
