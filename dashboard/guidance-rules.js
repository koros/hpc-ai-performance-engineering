/* Curated guidance; evidence copied from studies-data.json. */
const GUIDANCE_DATA = {
  "version": 1,
  "evidenceDate": "2026-10-25T21:26:28.123937+00:00",
  "rules": [
    {
      "id": "bf16",
      "mode": "training",
      "hardware": "h100",
      "gpus": [
        1,
        2,
        4
      ],
      "sizes": [
        "small",
        "1b"
      ],
      "priorities": [
        "throughput",
        "memory"
      ],
      "title": "Start by benchmarking BF16",
      "action": "Compare BF16 against your current precision before tuning distributed settings. Check numerical stability and validation quality.",
      "study": "s8-precision",
      "studyTitle": "S8 \u00b7 Numeric precision under scaling",
      "evidence": [
        "GPT-2 Small: FP32 is -57%, -56%, -56% vs BF16 (1/2/4 GPUs); FP8 is +22.0%, +21.2%, +21.1% vs TE BF16.",
        "DistilBERT: FP32 is -79%, -78%, -78% vs BF16 (1/2/4 GPUs); FP8 is +4.9%, +4.0%, +2.7% vs TE BF16.",
        "TinyLlama-1.1B: FP32 is -70%, -66%, -66% vs BF16 (1/2/4 GPUs)."
      ],
      "caveats": [
        "No L40S precision runs yet, so the PCIe version of this question is open."
      ],
      "next": "Hold the effective batch and sequence length fixed; compare throughput, peak memory and validation loss."
    },
    {
      "id": "accumulation-h100",
      "mode": "training",
      "hardware": "h100",
      "gpus": [
        4
      ],
      "sizes": [
        "small",
        "1b"
      ],
      "priorities": [
        "throughput",
        "energy"
      ],
      "title": "Test gradient accumulation",
      "action": "Benchmark accumulation against your current setup. These results change global batch size, so higher system throughput does not establish faster convergence.",
      "study": "s1-accumulation",
      "studyTitle": "S1 \u00b7 Gradient accumulation",
      "evidence": [
        "H100 TinyLlama-1.1B at 4 GPUs: efficiency 90% with no accumulation \u2192 96% with accumulation 4 (throughput +22.6%, CI +22.3% to +23.0%).",
        "H100 GPT-2 Small at 4 GPUs: efficiency 96% with no accumulation \u2192 99% with accumulation 4 (throughput +6.0%, CI +5.7% to +6.2%).",
        "H100 DistilBERT at 4 GPUs: efficiency 92% with no accumulation \u2192 97% with accumulation 4 (throughput +12.3%, CI +11.7% to +12.9%)."
      ],
      "caveats": [
        "Accumulation changes the global batch, so these are system-throughput results, not time-to-accuracy results.",
        "H100 ran a compact block (accumulation 1 and 4 only, up to 4 GPUs); compare platforms at matching settings only."
      ],
      "next": "Record micro-batch, accumulation, effective global batch, throughput and validation behaviour; assess time to target quality separately."
    },
    {
      "id": "accumulation-l40s",
      "mode": "training",
      "hardware": "l40s",
      "gpus": [
        8
      ],
      "sizes": [
        "small",
        "1b"
      ],
      "priorities": [
        "throughput",
        "energy"
      ],
      "title": "Test gradient accumulation",
      "action": "Benchmark accumulation against your current setup. These results change global batch size, so higher system throughput does not establish faster convergence.",
      "study": "s1-accumulation",
      "studyTitle": "S1 \u00b7 Gradient accumulation",
      "evidence": [
        "L40S TinyLlama-1.1B at 8 GPUs: efficiency 54% with no accumulation \u2192 87% with accumulation 8 (throughput +117.2%, CI +117.0% to +117.4%).",
        "L40S GPT-2 Small at 8 GPUs: efficiency 88% with no accumulation \u2192 97% with accumulation 8 (throughput +17.2%, CI +16.9% to +17.4%).",
        "L40S DistilBERT at 8 GPUs: efficiency 80% with no accumulation \u2192 95% with accumulation 8 (throughput +33.8%, CI +33.5% to +34.1%)."
      ],
      "caveats": [
        "Accumulation changes the global batch, so these are system-throughput results, not time-to-accuracy results.",
        "H100 ran a compact block (accumulation 1 and 4 only, up to 4 GPUs); compare platforms at matching settings only."
      ],
      "next": "Record micro-batch, accumulation, effective global batch, throughput and validation behaviour; assess time to target quality separately."
    },
    {
      "id": "sharding-h100",
      "mode": "training",
      "hardware": "h100",
      "gpus": [
        4
      ],
      "sizes": [
        "1b"
      ],
      "priorities": [
        "throughput",
        "memory"
      ],
      "title": "Compare DDP with FSDP",
      "action": "Include FSDP in a measured comparison with DDP. Wrapping and sharding policy matter; a throughput finding alone does not prove lower peak memory.",
      "study": "s5-stacks",
      "studyTitle": "S5 \u00b7 Training stacks: DDP versus FSDP",
      "evidence": [
        "H100 TinyLlama at 4 GPUs: FSDP full shard (root wrap) +34.3% over DDP (CI +33.5% to +35.1%)."
      ],
      "caveats": [],
      "next": "Use identical model, precision and batch settings; measure peak memory per GPU and throughput for each wrapping policy."
    },
    {
      "id": "sharding-l40s",
      "mode": "training",
      "hardware": "l40s",
      "gpus": [
        8
      ],
      "sizes": [
        "1b"
      ],
      "priorities": [
        "throughput",
        "memory"
      ],
      "title": "Compare DDP with FSDP",
      "action": "Include FSDP in a measured comparison with DDP. Wrapping and sharding policy matter; a throughput finding alone does not prove lower peak memory.",
      "study": "s5-stacks",
      "studyTitle": "S5 \u00b7 Training stacks: DDP versus FSDP",
      "evidence": [
        "L40S TinyLlama at 8 GPUs: FSDP grad-op shard (per-layer) +113.6% over DDP (CI +113.2% to +114.1%)."
      ],
      "caveats": [],
      "next": "Use identical model, precision and batch settings; measure peak memory per GPU and throughput for each wrapping policy."
    },
    {
      "id": "replicas-h100",
      "mode": "inference",
      "hardware": "h100",
      "gpus": [
        4
      ],
      "sizes": [
        "1b"
      ],
      "priorities": [
        "throughput",
        "latency",
        "energy"
      ],
      "title": "Benchmark replicas before increasing tensor parallelism",
      "action": "For a model that fits on one GPU, compare independent replicas with tensor-parallel layouts. The observed winner depends on request load and the selected objective.",
      "study": "tinyllama-layouts",
      "studyTitle": "TinyLlama: tensor parallel versus independent replicas",
      "evidence": [
        "H100, prompt 128, 1 concurrent: fastest TP1 \u00d7 4 replicas (171 tok/s, 1.31\u00d7 the slowest, TP2 \u00d7 2 replicas); lowest energy per token TP1 \u00d7 4 replicas (3.02 J).",
        "H100, prompt 128, 8 concurrent: fastest TP1 \u00d7 4 replicas (1,172 tok/s, 1.25\u00d7 the slowest, TP4, single engine); lowest energy per token TP1 \u00d7 4 replicas (0.56 J).",
        "H100, prompt 1,280, 1 concurrent: fastest TP1 \u00d7 4 replicas (167 tok/s, 1.29\u00d7 the slowest, TP2 \u00d7 2 replicas); lowest energy per token TP1 \u00d7 4 replicas (3.11 J).",
        "H100, prompt 1,280, 8 concurrent: fastest TP1 \u00d7 4 replicas (1,132 tok/s, 1.30\u00d7 the slowest, TP4, single engine); lowest energy per token TP1 \u00d7 4 replicas (0.61 J)."
      ],
      "caveats": [],
      "next": "Match prompt/output lengths and concurrency; measure p95 latency as well as aggregate output tokens/s and energy/token."
    },
    {
      "id": "replicas-l40s",
      "mode": "inference",
      "hardware": "l40s",
      "gpus": [
        8
      ],
      "sizes": [
        "1b"
      ],
      "priorities": [
        "throughput",
        "latency",
        "energy"
      ],
      "title": "Benchmark replicas before increasing tensor parallelism",
      "action": "For a model that fits on one GPU, compare independent replicas with tensor-parallel layouts. The observed winner depends on request load and the selected objective.",
      "study": "tinyllama-layouts",
      "studyTitle": "TinyLlama: tensor parallel versus independent replicas",
      "evidence": [
        "L40S, prompt 128, 1 concurrent: fastest TP1 \u00d7 8 replicas (194 tok/s, 1.98\u00d7 the slowest, TP8, single engine); lowest energy per token TP1 \u00d7 8 replicas (3.94 J).",
        "L40S, prompt 128, 8 concurrent: fastest TP1 \u00d7 8 replicas (1,530 tok/s, 2.10\u00d7 the slowest, TP8, single engine); lowest energy per token TP2 \u00d7 4 replicas (0.87 J).",
        "L40S, prompt 1,280, 1 concurrent: fastest TP1 \u00d7 8 replicas (188 tok/s, 1.93\u00d7 the slowest, TP8, single engine); lowest energy per token TP1 \u00d7 8 replicas (4.28 J).",
        "L40S, prompt 1,280, 8 concurrent: fastest TP1 \u00d7 8 replicas (1,474 tok/s, 2.36\u00d7 the slowest, TP8, single engine); lowest energy per token TP2 \u00d7 4 replicas (0.94 J)."
      ],
      "caveats": [],
      "next": "Match prompt/output lengths and concurrency; measure p95 latency as well as aggregate output tokens/s and energy/token."
    },
    {
      "id": "qwen-layout",
      "mode": "inference",
      "hardware": "l40s",
      "gpus": [
        8
      ],
      "sizes": [
        "7b"
      ],
      "priorities": [
        "throughput",
        "latency",
        "energy"
      ],
      "title": "Compare TP2 replicas with other serving layouts",
      "action": "Use TP2 \u00d7 4 replicas as a candidate for Qwen2.5-7B on eight L40S GPUs. Throughput, latency-target goodput and energy can favour different layouts.",
      "study": "qwen-layouts",
      "studyTitle": "Qwen2.5-7B: layouts, concurrency and goodput",
      "evidence": [
        "L40S, prompt 128, 8 concurrent: fastest TP2 \u00d7 4 replicas (610 tok/s, 1.62\u00d7 the slowest, TP1 \u00d7 8 replicas); lowest energy per token TP4 \u00d7 2 replicas (2.03 J).",
        "L40S, prompt 1,280, 8 concurrent: fastest TP2 \u00d7 4 replicas (566 tok/s, 1.54\u00d7 the slowest, TP1 \u00d7 8 replicas); lowest energy per token TP4 \u00d7 2 replicas (2.43 J).",
        "Goodput at concurrency 8 (prompt 1,280): TP2 \u00d7 4 replicas first meets a 1.80 s target and peaks at 4.4 requests/s (E755); TP4 \u00d7 2 replicas first meets a 1.90 s target and peaks at 4.1 requests/s (E758); TP1 \u00d7 8 replicas first meets a 2.80 s target and peaks at 2.9 requests/s (E754). Tighter latency targets favour TP2 replicas."
      ],
      "caveats": [],
      "next": "Reproduce your prompt distribution and load; compare TP1, TP2 and TP4 layouts against your latency target."
    },
    {
      "id": "quantization",
      "mode": "inference",
      "hardware": "h100",
      "gpus": [
        1
      ],
      "sizes": [
        "7b"
      ],
      "priorities": [
        "memory",
        "throughput",
        "energy"
      ],
      "title": "Evaluate AWQ/GPTQ with a quality check",
      "action": "Benchmark AWQ and GPTQ against BF16 for Qwen2.5-7B. Treat the study\u2019s quality tolerance as a study setting, not an acceptance threshold for your application.",
      "study": "core-lowbit",
      "studyTitle": "Qwen2.5-7B: 4-bit formats versus BF16",
      "evidence": [
        "AWQ 4-bit: throughput +16.0%, memory \u221263%, energy/token -40.7%, perplexity +7.9% (within the 10% tolerance).",
        "GPTQ 4-bit: throughput +11.0%, memory \u221263%, energy/token -41.3%, perplexity +4.7% (within the 10% tolerance).",
        "bitsandbytes NF4: throughput -44.5%, memory \u221262%, energy/token +15.4%, perplexity +6.0% (within the 10% tolerance)."
      ],
      "caveats": [],
      "next": "Check task quality, peak memory, output tokens/s and measured energy/token on representative prompts before choosing a format."
    }
  ]
};
if (typeof module !== "undefined") module.exports = GUIDANCE_DATA;
