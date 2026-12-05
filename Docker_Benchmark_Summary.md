# vLLM Docker Burst Benchmark Results

These are historical saved results from [docker_vllm_benchmark_results.json](docker_vllm_benchmark_results.json), not a newly executed benchmark.

## Configuration and methodology

The [benchmark script](docker_vllm_concurrent_benchmark.py) targets `TinyLlama/TinyLlama-1.1B-Chat-v1.0` through `http://localhost:8000/v1/completions`, with a maximum of 100 output tokens and temperature 0.7.

The script calls the test levels 1, 2, 4, 8, and 16 concurrent "sessions". However, it creates five requests per session and submits **all requests together** using `asyncio.gather`. There is no semaphore or sequential loop limiting each session to one in-flight request. The rows therefore represent bursts of **5, 10, 20, 40, and 80 requests**, not measured concurrency limits of 1, 2, 4, 8, and 16.

The supplied [Docker Compose configuration](docker-compose.yml) uses `vllm/vllm-openai:latest`, NVIDIA GPU access, and GPU memory utilization 0.9. The result JSON does not capture the execution date, GPU model, image digest, runtime versions, or host environment; current configuration files do not establish those historical details.

## Recorded results

| Script session label | Requests in burst | Mean latency (s) | p95 latency (s) | Duration (s) | Output tokens | Throughput (tok/s) | Successful |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0.906 | 1.039 | 1.084 | 55 | 50.73 | 5/5 |
| 2 | 10 | 0.117 | 0.425 | 0.622 | 123 | 197.64 | 10/10 |
| 4 | 20 | 0.074 | 0.170 | 0.182 | 41 | 224.85 | 20/20 |
| 8 | 40 | 0.224 | 0.649 | 0.650 | 690 | 1,061.34 | 40/40 |
| 16 | 80 | 0.265 | 0.640 | 0.641 | 1,212 | 1,889.47 | 80/80 |

Throughput is total completion tokens divided by burst wall-clock duration. Latencies describe complete non-streaming requests, not time to first token. All **155 requests** succeeded in this measurement set.

## What these results do and do not show

The highest recorded burst throughput is **1,889.47 tok/s**, and the lowest recorded mean latency is **0.074 s**. The highest-to-lowest throughput ratio is approximately **37.25x**.

That ratio is **not a controlled concurrency scaling claim**: request counts and output lengths vary, durations are only 0.18-1.08 seconds, and warm-up/cache effects are not isolated. The 20-request burst generated only 41 tokens in total. The saved chart retains the original session labels and must be read with this qualification.

There is no matched bare-metal baseline, so these results cannot quantify Docker overhead. A small successful request sample does not establish production readiness, sustained-load reliability, optimal concurrency, or a recommendation to run 16 or more sessions.

![Saved Docker benchmark chart; session labels denote five-request groups, not concurrency limits](docker_vllm_concurrent_benchmark.png)

## Rerun

Use a Linux/WSL2 environment with compatible NVIDIA GPU access from Docker. Install the benchmark client dependencies, start the container, and wait until the health endpoint succeeds:

```bash
python -m pip install aiohttp numpy matplotlib
docker compose up -d
curl --fail http://localhost:8000/health
python docker_vllm_concurrent_benchmark.py
```

Running the script overwrites `docker_vllm_benchmark_results.json` and `docker_vllm_concurrent_benchmark.png`. To measure a strict concurrency limit, the benchmark would need bounded in-flight requests and a longer, controlled workload; the historical script and data are preserved here unchanged.

See the [Docker setup guide](DOCKER_VLLM_GUIDE.md) and [README](README.md) for deployment details and the separate Qwen/TinyLlama comparisons.
