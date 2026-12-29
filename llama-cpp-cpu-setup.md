# CPU-only llama.cpp in Docker: setup, tests and recommendations

Date: 2026-12-28

## Summary

- Strata has Docker images, but they need a supported GPU. The server has none, so we used llama.cpp on the CPU.
- Qwen3.6-35B-A3B runs on the server and answers through an OpenAI-compatible API. We started with the 4-bit
  `UD-Q4_K_XL` version and now use the 8-bit `Q8_0` version.
- With `UD-Q4_K_XL`, the first real reply was written at 11.7 tokens/s with 20 threads. In the benchmark, 16 threads was fastest at
  16.4 tokens/s.
- Recommended settings: 16 threads for writing, 20 for reading. The server is now running with them and wrote its next
  reply at 13.1 tokens/s.
- Turning the model's thinking off cut a simple reply from about 57 s to about 0.4 s.
- A long prompt (7,658 tokens) was read at 138 tokens/s, which took 55.5 s. Writing after it ran at 10.7 tokens/s.
- `Q8_0`, the higher-precision version of the model, was only about 12% slower at writing (9.4 tokens/s) and 7% slower at
  reading (128 tokens/s) on the same prompt.
- Two of the six memory channels are empty, but the `Q8_0` result suggests that filling them would help less than we first
  thought.

## The server

| Part | Details |
| --- | --- |
| CPU | 1x Intel Xeon Gold 6242R, 20 cores / 40 threads, AVX2 and AVX-512 VNNI, one NUMA node |
| RAM | 4x 64 GB at 2934 MT/s (251 GiB usable, about 220 GiB available) |
| Memory channels | 4 of 6 used (A1, B1, D1, E1). C1 and F1 are empty |
| Graphics | ASPEED management display only, as reported. No GPU that can run models |
| Other work | ClickHouse, an Erlang (BEAM) service and Chromium. The CPU was 96% idle when checked |

## Why not Strata

- Strata's container checks for a usable GPU engine at startup and stops if there is none.
- Its launcher says it needs an NVIDIA, AMD or Intel Arc card, or an Apple Silicon Mac.
- No CPU image was found under the tags `latest-cpu`, `0.2.44-cpu` or `0.2.20-cpu`.
- The source has a CPU backend for one model family (Inkling 2 Mini), but we found no Docker image or setup guide for it.

With a supported GPU in the server, Strata becomes an option. See [Strata's Docker guide](https://github.com/Niko1221/Strata/blob/main/docs/DOCKER.md).

## Setup

Nothing is compiled: this uses llama.cpp's published image. You need Docker with Compose, about 40 GB of free disk for
the model plus room for the image, and at least 48 GB of RAM. With less, use `UD-Q4_K_XL` (22.4 GB download, 32 GB of RAM).

### 1. Create the folder and an API key

Run this once. Running it again replaces the key.

```bash
mkdir -p ~/llama/models && cd ~/llama && (umask 077; echo "LLAMA_API_KEY=$(openssl rand -hex 24)" > .env)
```

### 2. Save this as `~/llama/compose.yaml`

```yaml
services:
  llama:
    image: ghcr.io/ggml-org/llama.cpp:server
    container_name: llama
    restart: unless-stopped
    ports:
      - "127.0.0.1:51497:8080"
    environment:
      LLAMA_CACHE: /models
      LLAMA_API_KEY: ${LLAMA_API_KEY:?set it in .env}
    volumes:
      - ./models:/models
    command: >
      -hf unsloth/Qwen3.6-35B-A3B-GGUF:Q8_0
      --no-mmproj
      --host 0.0.0.0 --port 8080
      --ctx-size 65536
      --parallel 1
      --threads 16 --threads-batch 20
```

If the server still has the earlier file with `--threads 20`, change only that line:

```bash
cd ~/llama && sed -i.bak2 's/--threads 20/--threads 16 --threads-batch 20/' compose.yaml
```

### 3. Start it

The first start downloads the model (36.9 GB) into `~/llama/models`. Later starts reuse it.

```bash
cd ~/llama && docker compose up -d && docker compose logs -f
```

### 4. Connect

- Chat page: `http://127.0.0.1:51497`
- API for OpenAI-compatible apps: `http://127.0.0.1:51497/v1`, with the key from `~/llama/.env`

The server is reachable only from the machine itself. To open it to the network, change the port line to `51497:8080` and
keep the key. The traffic is not encrypted, and ports published by Docker can bypass `ufw` rules.

### Everyday commands

Run these in `~/llama`.

| Task | Command |
| --- | --- |
| Stop / start | `docker compose stop` / `docker compose start` |
| Apply a changed `compose.yaml` | `docker compose up -d` |
| Update llama.cpp | `docker compose pull && docker compose up -d` |

The `:server` tag moves with new releases, so an update can change speed or behaviour.

## Problem we hit

```text
error setting rlimit type 8: operation not permitted
```

An earlier version of `compose.yaml` locked the model in RAM (`ulimits: memlock` and `--load-mode mmap+mlock`). Docker on
this server is not allowed to raise that limit, so the container did not start. Rootless Docker is a common reason, but we
did not confirm it. We removed the lock.

Without it, Linux may drop parts of the model from memory when other jobs need the space, so the first reply after a long
idle period can be slower.

## Testing

Unless a section says otherwise, the results are for `UD-Q4_K_XL`, the model we started with.

### Check that it answers

This request turns the model's thinking off, so the reply is quick:

```bash
cd ~/llama && . ./.env && curl http://127.0.0.1:51497/v1/chat/completions -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"chat_template_kwargs":{"enable_thinking":false}}'
```

### Check the server's speed

`prompt eval` is reading speed and `eval` is writing speed.

```bash
cd ~/llama && docker compose logs | grep -i "tokens per second" | tail -2
```

Results, one reply per setting:

| Setting | Reading (16 tokens) | Writing |
| --- | ---: | ---: |
| `--threads 20` | 48.4 tokens/s | 11.7 tokens/s (1,471 tokens in 126 s) |
| `--threads 16 --threads-batch 20` | 47.1 tokens/s | 13.1 tokens/s (744 tokens in 57 s) |

Writing was 12% faster with the new setting. The replies had different lengths and each setting was measured once, so treat
that as a rough figure. A 16-token prompt is too short to give a reliable reading speed.

### Thinking on and off

Both with `--threads 16 --threads-batch 20`, one reply each. The thinking-off request is the one under "Check that it
answers", and the reply was "Hello!". The exact prompt of the thinking-on request was not recorded; it was also a very
short one (16 tokens).

| | Thinking on | Thinking off |
| --- | ---: | ---: |
| Tokens written | 744 | 3 |
| Total time | about 57 s | about 0.4 s |
| Writing speed | 13.1 tokens/s | 13.1 tokens/s (only 3 tokens, so not reliable alone) |

The model does not run faster with thinking off. It writes far fewer tokens.

### Long prompt

This asks for a summary of the GPL-3 licence text that comes with Debian and Ubuntu, with thinking and prompt caching off.
Nothing is printed until the whole answer is ready.

```bash
cd ~/llama && . ./.env && python3 -c 'import json; print(json.dumps({"messages":[{"role":"user","content":open("/usr/share/common-licenses/GPL-3").read()+"\n\nSummarise this licence in five bullet points."}],"cache_prompt":False,"chat_template_kwargs":{"enable_thinking":False}}))' | curl -s http://127.0.0.1:51497/v1/chat/completions -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" -d @- | python3 -c 'import json,sys; r=json.load(sys.stdin); t=r["timings"]; print(r["choices"][0]["message"]["content"]); print("\nReading: %d tokens in %.1f s = %.1f tokens/s\nWriting: %d tokens in %.1f s = %.1f tokens/s" % (t["prompt_n"],t["prompt_ms"]/1000,t["prompt_per_second"],t["predicted_n"],t["predicted_ms"]/1000,t["predicted_per_second"]))'
```

Result with `--threads 16 --threads-batch 20`, one run:

| | Tokens | Time | Speed |
| --- | ---: | ---: | ---: |
| Reading | 7,658 | 55.5 s | 138.0 tokens/s |
| Writing | 286 | 26.6 s | 10.7 tokens/s |

- The whole request took about 82 s, and two thirds of that was reading.
- Reading was about 10% below the benchmark's 154 tokens/s.
- Writing was about 18% slower than after a short prompt (13.1 tokens/s). The longer conversation is the likely cause, but
  this is one run.
- At this speed, a prompt that fills the 64k context would take about 8 minutes to read, or longer if reading slows down
  as the prompt grows. This is an estimate.

### Q8_0 against UD-Q4_K_XL

The same long prompt and settings, one run each. The `Q8_0` run was the first request after the model loaded.

| | UD-Q4_K_XL | Q8_0 | Change |
| --- | ---: | ---: | ---: |
| Model file | 22.4 GB | 36.9 GB | +65% |
| Reading (7,658 tokens) | 138.0 tokens/s | 128.1 tokens/s | -7% |
| Writing | 10.7 tokens/s (286 tokens) | 9.4 tokens/s (256 tokens) | -12% |
| Total time | 82 s | 87 s | |

Answer quality was not compared.

`Q8_0` is now the model in `compose.yaml`. To switch an older `compose.yaml` to it:

```bash
cd ~/llama && sed -i.bak3 's/GGUF:UD-Q4_K_XL/GGUF:Q8_0/' compose.yaml && docker compose up -d
```

To go back to `UD-Q4_K_XL`:

```bash
cd ~/llama && sed -i 's/GGUF:Q8_0/GGUF:UD-Q4_K_XL/' compose.yaml && docker compose up -d
```

### Benchmark by thread count

Stop the server first so the two do not compete:

```bash
cd ~/llama && docker compose stop
```

```bash
cd ~/llama && M=$(find models -name '*UD-Q4_K_XL.gguf' | head -1) && docker run --rm -v "$PWD/models:/models" --entrypoint /app/llama-bench ghcr.io/ggml-org/llama.cpp:full -m "/$M" -t 8,12,16,20,40 -p 512 -n 64 -r 3
```

```bash
cd ~/llama && docker compose start
```

Results (llama.cpp build `96585a55b`, 3 runs per setting, tokens/s):

| Threads | Reading, 512 tokens | Writing, 64 tokens |
| ---: | ---: | ---: |
| 8 | 86.89 ± 0.25 | 15.11 ± 0.02 |
| 12 | 116.97 ± 0.08 | 15.63 ± 0.05 |
| 16 | 148.29 ± 2.63 | **16.39 ± 0.01** |
| 20 | **154.11 ± 4.11** | 15.81 ± 0.01 |
| 40 | 112.31 ± 10.20 | 10.23 ± 1.03 |

What this shows:

- **More threads barely help writing.** Doubling from 8 to 16 adds only 8%. We first read this as a memory bandwidth limit.
  The `Q8_0` test weakens that: its file is 65% larger, but writing was only 12% slower. Bandwidth is probably only part of
  the limit.
- **Reading is mostly limited by the CPU.** It improves up to 16 to 20 threads.
- **Hyper-threads hurt.** 40 threads is slower for both.
- **The server is slower than the benchmark:** 11.7 against 15.8 tokens/s at 20 threads, and 13.1 against 16.4 at 16.
  Other services delaying some threads, or the longer replies, may explain it. This is not confirmed.

## Recommendations

1. **Keep 16 threads for writing and 20 for reading.** This is now in use on the server.
2. **Turn thinking off for simple questions,** such as rewriting, summaries and pulling facts out of text. It saves more
   time than any other change here. Do it per request as shown above, or add `--reasoning-budget 0` to `command` to turn
   it off for everything (not tested here). Leave it on for maths, debugging and planning.
3. **Keep `Q8_0`.** It is closer to the original model and costs little speed, and RAM is not a problem here. If you see no
   difference on real questions, `UD-Q4_K_XL` is slightly faster and uses less memory.
4. **Do not buy more memory for speed without testing it.** Matching 64 GB modules in `CPU1_DIMM_C1` and `CPU1_DIMM_F1`
   raise theoretical bandwidth from about 94 to 141 GB/s, but the `Q8_0` result suggests the gain in writing speed would be
   far below that 50%. Reading would barely change.
5. **For coding agents, long documents or several users, buy a supported GPU instead.** An NVIDIA RTX card is the simplest
   route, and it would also allow Strata. Check the slot, power, cooling and space in the server first.

## Still to do

- Compare answer quality between `Q8_0` and `UD-Q4_K_XL` on real questions, to confirm the choice.
