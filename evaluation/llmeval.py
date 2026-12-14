"""Evaluation adapter.

Important: llmevalkit's RAG faithfulness/relevance metrics are API/LLM-judge metrics.
Using Evaluator(provider='none', preset='rag') produces unavailable/zero judge scores.
This adapter therefore uses offline ground-truth metrics for deterministic answers and
only uses RAG judging when an actual provider is configured.
"""
import re


def _score(result):
    try: return float(result.score)
    except Exception: return None


def evaluate(question, answer, context, reference=None, provider="none", model=None):
    try:
        from llmevalkit.groundtruth import ExactMatchAccuracy, FuzzyMatchAccuracy, GroundTruthF1
        if reference is not None:
            # Compare normalized answer text to the canonical expected answer.
            em = ExactMatchAccuracy().evaluate(answer=answer, reference=reference)
            fm = FuzzyMatchAccuracy().evaluate(answer=answer, reference=reference)
            f1 = GroundTruthF1().evaluate(answer=answer, reference=reference)
            scores={"exact_match":_score(em),"fuzzy_match":_score(fm),"groundtruth_f1":_score(f1)}
            passed = any((v or 0) >= 0.8 for v in scores.values())
            return {"available":True,"mode":"groundtruth","scores":scores,"passed":passed,
                    "summary":"Ground-truth evaluation passed." if passed else "Ground-truth evaluation below threshold.","raw":(em,fm,f1)}

        # No provider: use offline hallucination/numeric checks instead of pretending
        # that API-only faithfulness/relevance metrics were successfully evaluated.
        from llmevalkit.hallucination import NumericHallucination, EntityHallucination
        nh=NumericHallucination().evaluate(answer=answer, context=context)
        eh=EntityHallucination().evaluate(answer=answer, context=context)
        scores={"numeric_grounding":_score(nh),"entity_grounding":_score(eh)}
        vals=[v for v in scores.values() if v is not None]
        passed=bool(vals) and min(vals)>=0.8
        return {"available":True,"mode":"offline_grounding","scores":scores,"passed":passed,
                "summary":"Offline grounding checks passed." if passed else "Offline grounding checks found an issue.","raw":(nh,eh)}
    except Exception as exc:
        return {"available":False,"mode":None,"scores":{},"passed":False,"summary":f"Evaluation unavailable: {exc}","raw":None}
