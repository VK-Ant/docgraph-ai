"""Repeatable LLM endpoint benchmark. Workload metadata is saved with every report."""
import argparse, csv, json, statistics, time
from pathlib import Path
from llm.ollama import configure_provider, ask_direct
from observability.metrics import percentile


def main():
    parser = argparse.ArgumentParser(description="Benchmark Ollama, vLLM or SGLang with a repeated prompt workload.")
    parser.add_argument("--provider", choices=["ollama", "vllm", "sglang"], default="ollama")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Explain how an invoice GraphRAG system retrieves grounded evidence.")
    parser.add_argument("--system", default="Answer accurately and concisely.")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1, help="Warm-up calls excluded from reported measurements.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking", choices=["on", "off", "not_applicable"], default="not_applicable", help="Workload metadata; actual control is provider/model specific.")
    parser.add_argument("--context-label", default="unspecified", help="Record the intended context-size/workload label.")
    parser.add_argument("--out", default="reports/benchmark")
    args = parser.parse_args()
    if args.runs < 1: parser.error("--runs must be >= 1")
    if args.warmup < 0: parser.error("--warmup must be >= 0")
    configure_provider(args.provider, args.base_url, args.model)
    for warmup_index in range(args.warmup):
        print(f"Warm-up {warmup_index + 1}/{args.warmup}")
        ask_direct(args.prompt, args.system, args.model, args.temperature)
    samples=[]
    for index in range(args.runs):
        started=time.perf_counter(); ok=True; error=None; output=""
        try: output=ask_direct(args.prompt, args.system, args.model, args.temperature)
        except Exception as exc: ok=False; error=str(exc)
        elapsed=(time.perf_counter()-started)*1000
        samples.append({"run": index+1, "latency_ms": round(elapsed,2), "success": ok,
                        "output_characters": len(output), "error": error})
        print(f"Run {index+1}/{args.runs}: {elapsed:.1f} ms {'OK' if ok else 'FAILED'}")
    latencies=[r["latency_ms"] for r in samples if r["success"]]
    summary={"provider":args.provider,"model":args.model,"base_url":args.base_url,"run_count":args.runs,
             "successful_runs":len(latencies),"warmup_runs":args.warmup,"prompt_length_chars":len(args.prompt),
             "estimated_prompt_tokens_chars_div4":round(len(args.prompt)/4),"system_prompt_characters":len(args.system),
             "context_label":args.context_label,"thinking":args.thinking,"temperature":args.temperature,
             "latency_median_ms":statistics.median(latencies) if latencies else None,
             "latency_p95_ms":percentile(latencies,.95) if latencies else None,
             "latency_min_ms":min(latencies) if latencies else None,"latency_max_ms":max(latencies) if latencies else None,
             "runs":samples,"note":"Compare only runs with matching workload, model, hardware, warmup policy and configuration. Thinking is recorded metadata; enablement is model/provider-specific."}
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    json_path=out.with_suffix(".json"); csv_path=out.with_suffix(".csv")
    json_path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=samples[0].keys()); writer.writeheader(); writer.writerows(samples)
    print(f"Median: {summary['latency_median_ms']} ms | P95: {summary['latency_p95_ms']} ms")
    print(f"Reports: {json_path} and {csv_path}")
    if len(latencies) != args.runs: raise SystemExit(1)

if __name__ == "__main__": main()
