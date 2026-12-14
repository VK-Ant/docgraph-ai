"""Low-overhead local metrics store for the in-app operations dashboard."""
import json
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone

from config import METRICS_FILE, LLM_COST_PER_1K_INPUT_TOKENS, LLM_COST_PER_1K_OUTPUT_TOKENS

_LOCK = threading.Lock()


def record_request(provider, model, duration_ms, success, input_tokens=0, output_tokens=0, error=None, tokens_known=True, source="llm_adapter", metadata=None):
    path = METRICS_FILE
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cost = (input_tokens / 1000 * LLM_COST_PER_1K_INPUT_TOKENS) + (output_tokens / 1000 * LLM_COST_PER_1K_OUTPUT_TOKENS)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(), "provider": provider, "model": model,
        "duration_ms": round(float(duration_ms), 2), "success": bool(success),
        "input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0),
        "total_tokens": int(input_tokens or 0) + int(output_tokens or 0),
        "estimated_cost": round(cost, 8), "error": str(error)[:300] if error else None,
        "tokens_known": bool(tokens_known), "source": str(source),
        "metadata": metadata if isinstance(metadata, dict) else {},
        "request_type": "llm_inference",
        "generation_tokens_per_second": (
            round(int(output_tokens or 0) / (float((metadata or {}).get("eval_duration_ms") or 0) / 1000), 3)
            if int(output_tokens or 0) and float((metadata or {}).get("eval_duration_ms") or 0) > 0 else None
        ),
    }
    with _LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def read_requests(limit=1000):
    if not os.path.exists(METRICS_FILE):
        return []
    rows = []
    try:
        with open(METRICS_FILE, encoding="utf-8") as f:
            for line in f:
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: continue
    except OSError:
        return []
    return rows[-limit:]


def percentile(values, p):
    if not values: return 0.0
    vals = sorted(float(x) for x in values)
    idx = (len(vals) - 1) * p
    lo, hi = int(idx), min(int(idx) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (idx - lo)


def snapshot():
    rows = read_requests()
    durations = [r["duration_ms"] for r in rows]
    successes = sum(1 for r in rows if r.get("success"))
    recent = []
    now = time.time()
    for row in rows:
        try:
            from datetime import datetime
            stamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).timestamp()
            if now - stamp <= 60: recent.append(row)
        except Exception:
            continue
    return {
        "requests": len(rows), "requests_per_minute": len(recent),
        "success_rate": successes / len(rows) if rows else 0.0,
        "error_rate": (len(rows) - successes) / len(rows) if rows else 0.0,
        "latency_avg_ms": sum(durations) / len(durations) if durations else 0.0,
        "latency_p50_ms": percentile(durations, .50), "latency_p95_ms": percentile(durations, .95),
        "latency_p99_ms": percentile(durations, .99),
         "tokens_per_second": (
            sum(r.get("output_tokens", 0) for r in rows) /
            (sum(float((r.get("metadata") or {}).get("eval_duration_ms") or r.get("duration_ms", 0)) for r in rows) / 1000)
        ) if sum(float((r.get("metadata") or {}).get("eval_duration_ms") or r.get("duration_ms", 0)) for r in rows) else 0.0,
        "total_tokens": sum(r.get("total_tokens", 0) for r in rows),
        "input_tokens": sum(r.get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r.get("output_tokens", 0) for r in rows),
        "estimated_cost": sum(r.get("estimated_cost", 0) for r in rows), "rows": rows,
    }


def gpu_snapshot():
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        return {"available": True, "utilization_percent": util.gpu, "memory_used_mb": mem.used / 1024**2,
                "memory_total_mb": mem.total / 1024**2, "temperature_c": temp, "power_w": power}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def system_snapshot():
    try:
        import psutil
        return {"available": True, "cpu_percent": psutil.cpu_percent(interval=0.1),
                "memory_used_mb": psutil.virtual_memory().used / 1024**2,
                "memory_total_mb": psutil.virtual_memory().total / 1024**2,
                "process_rss_mb": psutil.Process().memory_info().rss / 1024**2}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
