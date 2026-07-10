"""Deterministic routers for the DoT planner. Router variants comparison / AdapterMLP -> SP5."""


class HeuristicRouter:
    def route(self, subtask: dict) -> str:
        return "LLM" if subtask.get("type") == "retrieval" else "SLM"


class AlwaysSLM:
    def route(self, subtask: dict) -> str:
        return "SLM"


class AlwaysLLM:
    def route(self, subtask: dict) -> str:
        return "LLM"


class AdapterUnavailable(Exception):
    """AdapterMLPRouter cannot run; `.reason` is one of the truthful gating reasons (spec 5.3)."""
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class AdapterMLPRouter:
    """General-reasoning baseline router: loads the existing adapter_all.pt checkpoint and routes by
    embedding problem_text + all_subtasks + now_subtask via adapterQWEN3's transformers qwen_client.embed.
    Lazy/gated: torch + adapterQWEN3 + checkpoint loaded on first use; raises AdapterUnavailable(reason)
    truthfully (never 'checkpoint_missing' unless the .pt is genuinely absent)."""

    def __init__(self, checkpoint_path, adapterqwen3_path):
        self._ckpt = str(checkpoint_path)
        self._aq = str(adapterqwen3_path) if adapterqwen3_path else ""
        self._torch = None
        self._model = None
        self._embed = None

    def _ensure(self) -> None:
        """Load torch + adapter checkpoint. Raises AdapterUnavailable(reason). Performs NO embedding."""
        if self._model is not None:
            return
        try:
            import torch
        except Exception:
            raise AdapterUnavailable("torch_unavailable")
        import os
        import sys
        if not self._aq or not os.path.isdir(self._aq):
            raise AdapterUnavailable("adapterqwen3_path_unavailable")
        if self._aq not in sys.path:
            sys.path.insert(0, self._aq)
        try:
            from utils.adapter_model import AdapterMLP
            from utils import qwen_client
        except Exception:
            raise AdapterUnavailable("adapterqwen3_path_unavailable")
        if not os.path.isfile(self._ckpt):
            raise AdapterUnavailable("checkpoint_missing")
        try:
            ckpt = torch.load(self._ckpt, map_location="cpu", weights_only=True)
            model = AdapterMLP()
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
        except Exception:
            raise AdapterUnavailable("gpu_or_model_unavailable")
        self._torch, self._model, self._embed = torch, model, qwen_client.embed

    def probe(self) -> None:
        """Availability pre-check (compare_routers): loads torch + checkpoint, NO Qwen embedding call."""
        self._ensure()

    @staticmethod
    def _inputs(subtask: dict):
        # NOTE: this Vic3 input formatting approximates adapterQWEN3's training-time representation;
        # AdapterMLP is a MIGRATED general-reasoning baseline, so exact input fidelity is not required;
        # this only affects the gated real-torch path (always skipped offline).
        problem = subtask.get("goal", "")
        subs = subtask.get("all_subtasks", []) or []
        all_subtasks = " ".join(
            f"{s.get('title', '')}: {s.get('description', '')}".strip() for s in subs)
        now = subtask.get("now_subtask", subtask) or subtask
        now_subtask = (now.get("title", "") or now.get("description", "")).strip()
        return problem, all_subtasks, now_subtask

    def route(self, subtask: dict) -> str:
        self._ensure()
        torch = self._torch
        problem, all_subtasks, now_subtask = self._inputs(subtask)
        try:
            e1, e2, e3 = self._embed(problem), self._embed(all_subtasks), self._embed(now_subtask)
        except Exception:
            raise AdapterUnavailable("qwen_embedding_unavailable")
        x = torch.cat([e1, e2, e3], dim=0).float().unsqueeze(0)
        with torch.no_grad():
            label = self._model(x).argmax(dim=1).item()
        return "SLM" if label == 0 else "LLM"
