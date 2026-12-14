import json
import threading
from datetime import datetime, timezone
from pathlib import Path
import os
import time

from observability.metrics import record_request


class AdaptiveFeedbackLearner:
    """Small local feedback learner used by the document-review loop.

    This does not retrain the LLM. It learns field-level correction statistics and
    persists them so future extraction/review runs can use the accumulated signal.
    """

    def __init__(self, root="data/adaptive_feedback"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stats_path = self.root / "field_learning.json"
        self._lock = threading.Lock()
        self.stats = self._load()

    def _load(self):
        if not self.stats_path.exists():
            return {"version": 1, "updated_at": None, "fields": {}}
        try:
            return json.loads(self.stats_path.read_text(encoding="utf-8"))
        except Exception:
            return {"version": 1, "updated_at": None, "fields": {}}

    def _save(self):
        self.stats["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = self.stats_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.stats, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.stats_path)

    def learn_correction(self, field, original_confidence=None):
        with self._lock:
            item = self.stats.setdefault("fields", {}).setdefault(field, {
                "corrections": 0,
                "observations": 0,
                "confidence_sum_when_corrected": 0.0,
            })
            item["corrections"] += 1
            if original_confidence is not None:
                item["confidence_sum_when_corrected"] += float(original_confidence)
            self._save()
            return dict(item)

    def learn_observation(self, field, was_correct=False):
        with self._lock:
            item = self.stats.setdefault("fields", {}).setdefault(field, {
                "corrections": 0,
                "observations": 0,
                "confidence_sum_when_corrected": 0.0,
            })
            item["observations"] += 1
            self._save()
            return dict(item)

    def field_summary(self, field):
        item = self.stats.get("fields", {}).get(field, {})
        corrections = int(item.get("corrections", 0))
        observations = int(item.get("observations", 0))
        rate = corrections / observations if observations else 0.0
        return {**item, "correction_rate": round(rate, 4)}


class AdaptiveEngine:
    """Adaptive Intelligence integration with a durable human-feedback loop."""

    def __init__(self, model):
        self.engine = None
        self.error = None
        self.model = model
        self.feedback_learner = AdaptiveFeedbackLearner()
        # Adaptive Intelligence commonly reads the legacy Ollama variables
        # directly instead of using DocGraph's provider adapter. Keep both
        # configuration conventions aligned inside Docker/Compose.
        from config import LLM_BASE_URL, LLM_MODEL
        os.environ.setdefault("OLLAMA_BASE_URL", LLM_BASE_URL)
        os.environ.setdefault("OLLAMA_HOST", LLM_BASE_URL)
        os.environ.setdefault("OLLAMA_MODEL", LLM_MODEL)
        try:
            from adaptive_intelligence import AdaptiveAI
            self.engine = AdaptiveAI(
                vectorless=True,
                llm_model=model,
                domain="financial",
            )
        except Exception as exc:
            self.error = str(exc)

    @property
    def available(self):
        return self.engine is not None

    def ingest(self, directory):
        if not self.available:
            return False, self.error
        try:
            self.engine.ingest(str(directory), parallel=True, workers=4)
            return True, None
        except Exception as exc:
            return False, str(exc)

    def ask(self, question):
        if not self.available:
            return None, self.error
        started = time.perf_counter()
        success = False
        error = None
        response = None
        try:
            response = self.engine.ask(question, output_format="json")
            success = True
            return response, None
        except Exception as exc:
            error = exc
            return None, str(exc)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            # Some Adaptive Intelligence versions return provider usage; others
            # return only the answer. Never invent token counts when unavailable.
            usage = {}
            if isinstance(response, dict):
                usage = response.get("usage") or response.get("token_usage") or {}
            in_tokens = usage.get("prompt_tokens", usage.get("input_tokens")) if isinstance(usage, dict) else None
            out_tokens = usage.get("completion_tokens", usage.get("output_tokens")) if isinstance(usage, dict) else None
            known = in_tokens is not None and out_tokens is not None
            record_request(
                provider="ollama", model=self.model, duration_ms=elapsed_ms,
                success=success, input_tokens=in_tokens or 0, output_tokens=out_tokens or 0,
                error=error, tokens_known=known, source="adaptive_intelligence",
                metadata={"token_usage_available": known},
            )

    def feedback(self, response, good, reason=None):
        if not self.available or response is None:
            return False
        try:
            query_id = response.get("query_id") if isinstance(response, dict) else getattr(response, "query_id", None)
            if not query_id:
                return False
            self.engine.feedback(query_id, "good" if good else "bad", reason=reason)
            return True
        except Exception:
            return False

    def feedback_correction(self, document, field, old_value, new_value, confidence=None):
        payload = {
            "type": "human_correction",
            "document": document,
            "field": field,
            "old_value": old_value,
            "new_value": new_value,
            "original_confidence": confidence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        feedback_path = self.feedback_learner.root / "feedback.jsonl"
        try:
            with feedback_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
        learning = self.feedback_learner.learn_correction(field, confidence)
        payload["learning"] = learning
        return payload

    def background_refresh(self, directory):
        """Refresh AdaptiveAI in a daemon thread after a human correction.

        The UI remains responsive. The durable corrected JSON is written before this
        method is called, so a failed background refresh never loses the correction.
        """
        def worker():
            self.ingest(directory)

        thread = threading.Thread(target=worker, name="adaptive-refresh", daemon=True)
        thread.start()
        return thread
