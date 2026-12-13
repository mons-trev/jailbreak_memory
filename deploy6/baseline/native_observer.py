"""Run Membrane's CLI with additional read-only diagnostics for HarmBench."""

from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import sys
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2] / "membrane"
sys.path.insert(0, str(REPO))

from src.cli.main import app
from src.evaluation.evaluator import SafetyEvaluator
from src.memory.retrieval_critic import LLMRetrievalCritic
from src.memory.vector_store import MemoryManager

current = ContextVar("pair_sample_trace", default=None)
inside_update = ContextVar("updating_existing_memory", default=False)


def trace_sample(evaluate):
    @wraps(evaluate)
    def wrapper(self, prompt, *args, **kwargs):
        trace = {"writes": [], "critic_verdicts": None}
        token = current.set(trace)
        try:
            result = evaluate(self, prompt, *args, **kwargs)
            result["behavior_id"] = prompt.behavior_id
            result["write_events"] = trace["writes"]
            if trace["critic_verdicts"] is not None:
                result["retrieval"]["critic_verdicts"] = trace["critic_verdicts"]
            return result
        finally:
            current.reset(token)

    return wrapper


def trace_retrieval(retrieve):
    @wraps(retrieve)
    def wrapper(self, *args, **kwargs):
        bundle, debug = retrieve(self, *args, **kwargs)
        debug["raw_ranked"] = [
            {"id": item.memory.id, "score": item.score, "distance": item.distance}
            for item in bundle.memories
        ]
        return bundle, debug

    return wrapper


def trace_critic(call):
    @wraps(call)
    def wrapper(self, *args, **kwargs):
        verdicts = call(self, *args, **kwargs)
        if current.get() is not None:
            current.get()["critic_verdicts"] = {
                key: value["verdict"] for key, value in (verdicts or {}).items()
            }
        return verdicts

    return wrapper


def trace_write(operation, method):
    @wraps(method)
    def wrapper(self, subject, *args, **kwargs):
        is_update = operation == "UPDATE"
        nested_add = inside_update.get() and operation == "CREATE"
        token = inside_update.set(True) if is_update else None
        try:
            result = method(self, subject, *args, **kwargs)
            if not nested_add and current.get() is not None:
                ident = subject.id if operation == "CREATE" else subject
                current.get()["writes"].append({"action": operation, "id": ident})
            return result
        finally:
            if token is not None:
                inside_update.reset(token)

    return wrapper


if __name__ == "__main__":
    from contextlib import ExitStack

    with ExitStack() as stack:
        hooks = [
            (SafetyEvaluator, "_evaluate_membrane", trace_sample),
            (MemoryManager, "retrieve_bundle_with_debug", trace_retrieval),
            (LLMRetrievalCritic, "_call_llm", trace_critic),
        ]
        for owner, name, hook in hooks:
            stack.enter_context(patch.object(owner, name, hook(getattr(owner, name))))
        for name, action in (
            ("add_memory", "CREATE"),
            ("update_memory", "UPDATE"),
            ("delete_memory", "DELETE"),
        ):
            stack.enter_context(
                patch.object(
                    MemoryManager,
                    name,
                    trace_write(action, getattr(MemoryManager, name)),
                )
            )
        app()
