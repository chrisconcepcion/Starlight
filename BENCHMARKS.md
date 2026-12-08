# Benchmarks

Starlight is built for affordable cards, so these tables show what a card of that class does with the models offered on [Hugging Face](https://huggingface.co/feverdoingwork), measured through the [Launcher](README.md#the-launcher) the way you would run them.

## The two families

- **27B** is a dense model that fits on the card. It runs with exact drafting in two speed modes: *DFlash2* (a small drafter proposes 7 guesses per step) and *MTP* (3 guesses per step).
- **Flash-Next** is a mixture-of-experts model that is larger than the card: most of its experts wait in system RAM and the ones in use move to the card. It runs with MTP (3 guesses per step).

## How the numbers were measured

- **Decode speed** is the headline of the Launcher's own benchmark (the *Benchmark* section of its page): tokens per second while the model writes its answer, the first token excluded. For each kind of work the Launcher takes the median of three passes, then combines the kinds with fixed weights: code 30 %, reasoning 20 %, prose 15 %, JSON 15 %, file edits 10 %, summaries 10 % (chat and maths are measured too but carry no weight). One engine start per row, no other program on the card.
- **Sampling** is what a coding tool normally sends: temperature 1.0, top-p 0.95, top-k 20, thinking on. The receipt of every row records it. A table whose title says "older run" was measured before this standard and is kept because it is a real measurement; the note under it says how it differs.
- **Drafting is exact.** No relaxed-acceptance setting is on (`--spec-keep-p 0`), so every guess of the small drafter is checked by the full model's own rule.
- **CAR** is cache-aware routing (Flash-Next models only, [explained in the README](README.md#qwen-flash-with-less-memory-cache-aware-routing-car)). `CAR off` is the plain router, `CAR 0.4` is the Launcher's default.
- Each table names the engine build and the day it was measured on. A later build can be faster or slower: these are measurements, not promises. **A cell that says "not measured yet" has no qualified measurement.**
- **Prompt speed** (also called prefill) is how fast the model reads your prompt before it starts to answer: tokens per second on a prompt the engine has not seen before, at five prompt sizes. It is the prompt-speed part of the Launcher's own benchmark, which names its sizes 2,000 to 64,000 by a rough estimate; each table heading gives the number of tokens the engine really counted in those prompts. For each size the Launcher takes the median of its runs. The decode and prompt-speed tables are separate because they are measured separately.
- **Tables from the test runs.** Some cards also have a table taken from the receipts of the test suite instead of the Launcher's benchmark: the *decode guard* (one long prompt, 192 tokens answered, sampled like the benchmark) or *long prompts read cold*. The speeds in them are the engine's own. Each table says in its title what it measured, and numbers from different tables are not directly comparable.

## RTX 5070 Ti (16 GB, one card)

**RTX 5070 Ti (16 GB, one card): 27B models, decode speed (Launcher benchmark, 3 passes)**

| Model file | Speed mode | Decode speed (tokens per second) | Context window (tokens) | Measured on (date) |
|---|---|---:|---:|---|
| Qwen3.8-27B-IQ-A-Starlight | DFlash2 (7 guesses per step) | 181.62 | 262,144 | 2026-11-11 |
| Qwen3.8-27B-IQ-A-Starlight | MTP (3 guesses per step) | 112.90 | 262,144 | 2026-11-11 |
| Qwen3.8-27B-NVFP4-mini-Starlight | DFlash2 (7 guesses per step) | 177.27 | 262,144 | 2026-11-11 |
| Qwen3.8-27B-NVFP4-mini-Starlight | MTP (3 guesses per step) | 123.88 | 262,144 | 2026-11-11 |

Engine build (first 8 characters of the program's checksum): f0511ad7. Cache type: q4_0.

**RTX 5070 Ti (16 GB, one card): Flash-Next models, decode speed (Launcher benchmark, 3 passes)**

| Model file | Context window (tokens) | CAR off (tokens per second) | CAR 0.4, the default (tokens per second, difference to CAR off) |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | 245,760 | 99.74 | 133.71 (+33.97, +34.1 %) |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | 131,072 | 127.33 | 160.28 (+32.95, +25.9 %) |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | 131,072 | 129.22 | 153.39 (+24.17, +18.7 %) |

MTP with 3 guesses per step, q4 cache, 48 GiB of system RAM for the experts. Engine build (first 8 characters of the program's checksum): 46bca22d. Measured 2026-11-12.

**RTX 5070 Ti (16 GB, one card): prompt speed**

Not measured yet.

**RTX 5070 Ti (16 GB, one card): decode guard of the test runs (one prompt, 192 tokens answered, sampled at temperature 1.0 / top-p 0.95 / top-k 20, median of 3 runs)**

| Model file | Setting | Prompt size (tokens) | Decode speed after that prompt (tokens per second) | Prompt speed of the first request, nothing cached (tokens per second) | Engine build | Measured on (date) |
|---|---|---:|---:|---:|---|---|
| Qwen3.8-27B-IQ-A-Starlight | DFlash2 (7 guesses per step) | 10,024 | 137.19 | 2,200.1 | f0511ad7 | 2026-11-11 |
| Qwen3.8-27B-IQ-A-Starlight | MTP (3 guesses per step) | 10,024 | 95.21 | 2,222.6 | f0511ad7 | 2026-11-11 |
| Qwen3.8-27B-NVFP4-mini-Starlight | DFlash2 (7 guesses per step) | 10,024 | 149.27 | 3,875.4 | f0511ad7 | 2026-11-11 |
| Qwen3.8-27B-NVFP4-mini-Starlight | MTP (3 guesses per step) | 10,024 | 110.73 | 3,854.9 | f0511ad7 | 2026-11-11 |
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | CAR off | 10,024 | 106.20 | 5,222.3 | 46bca22d | 2026-11-12 |
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | CAR 0.4 (the default) | 10,024 | 125.19 | 5,287.8 | 46bca22d | 2026-11-12 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | CAR off | 10,024 | 129.97 | 4,306.4 | 46bca22d | 2026-11-12 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | CAR 0.4 (the default) | 10,024 | 146.70 | 4,309.1 | 46bca22d | 2026-11-12 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | CAR off | 10,024 | 134.83 | 4,291.5 | 46bca22d | 2026-11-12 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | CAR 0.4 (the default) | 10,024 | 156.15 | 4,290.7 | 46bca22d | 2026-11-12 |

The decode guard is a short fixed test of the test suite: one long prompt, the answer cut at 192 tokens, three times; the decode speed is the engine's own, the median of the three. Its prompt is long and its answer short, so it is a different measurement from the decode tables above, which come from short chats. The prompt speed is the engine's own number for the first request of the run, the only one for which nothing of the prompt was in the cache (the engine's line reads "0 restored from the prefix cache"): the later requests of the run find the prompt in the cache, so their speed says nothing about reading a prompt and is not shown. Engine build is the first 8 characters of the program's checksum.

## RTX 5060 Ti (16 GB, one card)

**RTX 5060 Ti (16 GB, one card): 27B models, decode speed (older run of the Launcher's benchmark: 20 runs per kind of work, temperature 0.7)**

| Model file | Speed mode | Decode speed (tokens per second) | Context window (tokens) | Measured on (date) |
|---|---|---:|---:|---|
| Qwen3.8-27B-IQ-A-Starlight | DFlash2 (7 guesses per step) | 108.42 | 262,144 | 2026-10-29 |
| Qwen3.8-27B-IQ-A-Starlight | MTP (3 guesses per step) | 68.41 | 262,144 | 2026-10-29 |
| Qwen3.8-27B-NVFP4-mini-Starlight | DFlash2 (7 guesses per step) | 109.25 | 262,144 | 2026-10-30 |
| Qwen3.8-27B-NVFP4-mini-Starlight | MTP (3 guesses per step) | 69.70 | 262,144 | 2026-10-30 |

Engine build (first 8 characters of the program's checksum): 8b9bbf7c. Cache type: q4_0.

These rows are older measurements, kept because they are real and were not repeated: the same Launcher benchmark, but 20 runs per kind of work instead of 3 and temperature 0.7 (top-p 0.95, top-k 20) instead of 1.0. The engine of that day had no relaxed-acceptance setting, so its drafting was the exact rule. A newer build can be faster or slower, and a number from another table is not directly comparable.

**RTX 5060 Ti (16 GB, one card): Flash-Next models, decode speed (Launcher benchmark, median of 3 engine starts of 1 pass each)**

| Model file | Context window (tokens) | CAR off (tokens per second) | CAR 0.4, the default (tokens per second, difference to CAR off) |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | 131,072 | not measured yet | 97.13 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | 131,072 | not measured yet | 110.48 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | 131,072 | not measured yet | 103.78 |

MTP with 3 guesses per step, q4 cache, about 30 to 40 GiB of system RAM for the experts (by file). Engine build (first 8 characters of the program's checksum): 25e5a730. Measured 2026-11-11.

Each CAR 0.4 number is the median of three engine starts with one pass each (a fresh engine start for every pass; this collection was measured before the Launcher's three-passes-in-one-start standard). The weighted speed of each of the three starts, in order: iq3_s_turbo: 97.84 / 90.50 / 97.13; iq3_xxs_turbo: 110.57 / 101.74 / 110.48; iq3_xxs_turbo_mini: 103.78 / 104.75 / 103.54.

**RTX 5060 Ti (16 GB, one card): prompt speed, 27B models (Launcher benchmark, prompt-speed part)**

| Model file | Prompt speed at about 1,550 tokens (Launcher size 2,000; tokens per second) | Prompt speed at about 5,950 tokens (Launcher size 8,000; tokens per second) | Prompt speed at about 11,800 tokens (Launcher size 16,000; tokens per second) | Prompt speed at about 23,500 tokens (Launcher size 32,000; tokens per second) | Prompt speed at about 47,100 tokens (Launcher size 64,000; tokens per second) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B-IQ-A-Starlight, DFlash2 (7 guesses per step) | 1,374 | 1,340 | 1,259 | 1,121 | 915 |
| Qwen3.8-27B-NVFP4-mini-Starlight, DFlash2 (7 guesses per step) | 2,270 | 2,106 | 2,034 | 1,688 | 1,267 |

Prompt speed is how fast the model reads a prompt before it starts to answer: the engine's own count of the prompt's tokens over the time to the first token, on a prompt it had not seen before (the cache held none of it). The Launcher picks its prompt sizes by a rough estimate (2,000 to 64,000), so each heading also gives the number of tokens the engine really counted in those prompts, rounded to 50. Each number is the median of 3 runs. Settings, as the receipts record them: context window 262,144 tokens, cache type q4_0, speed mode DFlash2 (7 guesses per step). Engine build (first 8 characters of the program's checksum): cef7d90d. Measured 2026-12-05.

**RTX 5060 Ti (16 GB, one card): prompt speed, Flash-Next models (Launcher benchmark, prompt-speed part)**

| Model file | Prompt speed at about 1,550 tokens (Launcher size 2,000; tokens per second) | Prompt speed at about 5,950 tokens (Launcher size 8,000; tokens per second) | Prompt speed at about 11,900 tokens (Launcher size 16,000; tokens per second) | Prompt speed at about 23,550 tokens (Launcher size 32,000; tokens per second) | Prompt speed at about 47,100 tokens (Launcher size 64,000; tokens per second) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | 1,016 | 2,828 | 3,065 | 3,059 | 3,072 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | 1,048 | 2,194 | 2,327 | 2,323 | 2,351 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | 1,036 | 2,192 | 2,315 | 2,321 | 2,351 |

Prompt speed is how fast the model reads a prompt before it starts to answer: the engine's own count of the prompt's tokens over the time to the first token, on a prompt it had not seen before (the cache held none of it). The Launcher picks its prompt sizes by a rough estimate (2,000 to 64,000), so each heading also gives the number of tokens the engine really counted in those prompts, rounded to 50. Each number is the median of 8 runs. Settings, as the receipts record them: context window 131,072 tokens, cache type q4, speed mode MTP (3 guesses per step). Engine build (first 8 characters of the program's checksum): 25e5a730. Measured 2026-11-11.

**RTX 5060 Ti (16 GB, one card): prompt speed, 27B models (older run of the Launcher benchmark's prompt-speed part, 3 runs per size)**

| Model file | Prompt speed at about 1,600 tokens (Launcher size 2,000; tokens per second) | Prompt speed at about 5,950 tokens (Launcher size 8,000; tokens per second) |
|---|---:|---:|
| Qwen3.8-27B-IQ-A-Starlight, MTP (3 guesses per step) | 1,369 | 1,342 |

Prompt speed is how fast the model reads a prompt before it starts to answer: the engine's own count of the prompt's tokens over the time to the first token, on a prompt it had not seen before (the cache held none of it). The Launcher picks its prompt sizes by a rough estimate (2,000 to 64,000), so each heading also gives the number of tokens the engine really counted in those prompts, rounded to 50. Each number is the median of 3 runs. Settings, as the receipts record them: context window 262,144 tokens, cache type q4_0, speed mode MTP (3 guesses per step). Engine build (first 8 characters of the program's checksum): 8b9bbf7c. Measured 2026-10-29.

These rows are an older measurement, kept because it is real and was not repeated: only the sizes shown here were run, so the larger Launcher sizes are not measured yet; the same model file was measured again later on an engine build that is newer than the one named here, so the two tables are not directly comparable.

## 2 x RTX 5060 Ti (16 GB each, two cards together)

**2 x RTX 5060 Ti (16 GB each, two cards together): 27B models, decode speed (older run of the Launcher's benchmark: 20 runs per kind of work, temperature 0.7)**

| Model file | Speed mode | Decode speed (tokens per second) | Context window (tokens) | Measured on (date) |
|---|---|---:|---:|---|
| Qwen3.8-27B-IQ-A-Starlight | DFlash2 (7 guesses per step) | 173.65 | 262,144 | 2026-10-29 |
| Qwen3.8-27B-IQ-A-Starlight | MTP (3 guesses per step) | 120.80 | 262,144 | 2026-10-29 |
| Qwen3.8-27B-NVFP4-mini-Starlight | DFlash2 (7 guesses per step) | 172.35 | 262,144 | 2026-10-29 |
| Qwen3.8-27B-NVFP4-mini-Starlight | MTP (3 guesses per step) | 125.76 | 262,144 | 2026-10-30 |

Engine build (first 8 characters of the program's checksum): 8b9bbf7c. Cache type: q4_0.

These rows are older measurements, kept because they are real and were not repeated: the same Launcher benchmark, but 20 runs per kind of work instead of 3 and temperature 0.7 (top-p 0.95, top-k 20) instead of 1.0. The engine of that day had no relaxed-acceptance setting, so its drafting was the exact rule. A newer build can be faster or slower, and a number from another table is not directly comparable.

**2 x RTX 5060 Ti (16 GB each, two cards together): Flash-Next models, decode speed (Launcher benchmark, median of 3 engine starts of 1 pass each)**

| Model file | Context window (tokens) | CAR off (tokens per second) | CAR 0.4, the default (tokens per second, difference to CAR off) |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | 262,144 | not measured yet | 146.60 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | 262,144 | not measured yet | 145.98 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | 262,144 | not measured yet | 149.52 |

MTP with 3 guesses per step, q4 cache, about 30 to 40 GiB of system RAM for the experts (by file). Engine build (first 8 characters of the program's checksum): 25e5a730. Measured 2026-11-11.

Each CAR 0.4 number is the median of three engine starts with one pass each (a fresh engine start for every pass; this collection was measured before the Launcher's three-passes-in-one-start standard). The weighted speed of each of the three starts, in order: iq3_s_turbo: 146.60 / 149.19 / 145.39; iq3_xxs_turbo: 145.98 / 147.17 / 144.05; iq3_xxs_turbo_mini: 149.52 / 144.02 / 149.66.

**2 x RTX 5060 Ti (16 GB each, two cards together): prompt speed, 27B models (Launcher benchmark, prompt-speed part)**

| Model file | Prompt speed at about 1,550 tokens (Launcher size 2,000; tokens per second) | Prompt speed at about 5,900 tokens (Launcher size 8,000; tokens per second) | Prompt speed at about 11,850 tokens (Launcher size 16,000; tokens per second) | Prompt speed at about 23,650 tokens (Launcher size 32,000; tokens per second) | Prompt speed at about 47,100 tokens (Launcher size 64,000; tokens per second) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B-IQ-A-Starlight, DFlash2 (7 guesses per step) | 1,854 | 1,872 | 1,799 | 1,647 | 1,410 |
| Qwen3.8-27B-NVFP4-mini-Starlight, DFlash2 (7 guesses per step) | 2,333 | 2,719 | 2,664 | 2,348 | 1,891 |

Prompt speed is how fast the model reads a prompt before it starts to answer: the engine's own count of the prompt's tokens over the time to the first token, on a prompt it had not seen before (the cache held none of it). The Launcher picks its prompt sizes by a rough estimate (2,000 to 64,000), so each heading also gives the number of tokens the engine really counted in those prompts, rounded to 50. Each number is the median of 3 runs. Settings, as the receipts record them: context window 262,144 tokens, cache type q4_0, speed mode DFlash2 (7 guesses per step). Engine build (first 8 characters of the program's checksum): cef7d90d. Measured 2026-12-05.

**2 x RTX 5060 Ti (16 GB each, two cards together): prompt speed, Flash-Next models (Launcher benchmark, prompt-speed part)**

| Model file | Prompt speed at about 1,550 tokens (Launcher size 2,000; tokens per second) | Prompt speed at about 5,950 tokens (Launcher size 8,000; tokens per second) | Prompt speed at about 11,900 tokens (Launcher size 16,000; tokens per second) | Prompt speed at about 23,550 tokens (Launcher size 32,000; tokens per second) | Prompt speed at about 47,100 tokens (Launcher size 64,000; tokens per second) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | 1,418 | 3,704 | 3,913 | 3,905 | 3,984 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | 2,440 | 3,235 | 3,278 | 3,274 | 3,290 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | 2,440 | 3,233 | 3,278 | 3,280 | 3,298 |

Prompt speed is how fast the model reads a prompt before it starts to answer: the engine's own count of the prompt's tokens over the time to the first token, on a prompt it had not seen before (the cache held none of it). The Launcher picks its prompt sizes by a rough estimate (2,000 to 64,000), so each heading also gives the number of tokens the engine really counted in those prompts, rounded to 50. Each number is the median of 8 runs. Settings, as the receipts record them: context window 262,144 tokens, cache type q4, speed mode MTP (3 guesses per step). Engine build (first 8 characters of the program's checksum): 25e5a730. Measured 2026-11-11.

**2 x RTX 5060 Ti (16 GB each, two cards together): prompt speed, 27B models (older run of the Launcher benchmark's prompt-speed part, 3 runs per size)**

| Model file | Prompt speed at about 1,550 tokens (Launcher size 2,000; tokens per second) | Prompt speed at about 5,950 tokens (Launcher size 8,000; tokens per second) |
|---|---:|---:|
| Qwen3.8-27B-IQ-A-Starlight, MTP (3 guesses per step) | 1,865 | 1,843 |

Prompt speed is how fast the model reads a prompt before it starts to answer: the engine's own count of the prompt's tokens over the time to the first token, on a prompt it had not seen before (the cache held none of it). The Launcher picks its prompt sizes by a rough estimate (2,000 to 64,000), so each heading also gives the number of tokens the engine really counted in those prompts, rounded to 50. Each number is the median of 3 runs. Settings, as the receipts record them: context window 262,144 tokens, cache type q4_0, speed mode MTP (3 guesses per step). Engine build (first 8 characters of the program's checksum): 8b9bbf7c. Measured 2026-10-29.

These rows are an older measurement, kept because it is real and was not repeated: only the sizes shown here were run, so the larger Launcher sizes are not measured yet; the same model file was measured again later on an engine build that is newer than the one named here, so the two tables are not directly comparable.

## RX 9070 XT (16 GB, one card)

**RX 9070 XT (16 GB, one card): 27B models, decode speed (Launcher benchmark, 3 passes)**

| Model file | Speed mode | Decode speed (tokens per second) | Context window (tokens) | Measured on (date) |
|---|---|---:|---:|---|
| Qwen3.8-27B-IQ-A-Starlight | DFlash2 (7 guesses per step) | 118.28 | 258,048 | 2026-11-10 |
| Qwen3.8-27B-IQ-A-Starlight | MTP (3 guesses per step) | 82.48 | 258,048 | 2026-11-10 |

Engine build (first 8 characters of the program's checksum): 73361439. Cache type: q4_0.

**RX 9070 XT (16 GB, one card): Flash-Next models, decode speed (Launcher benchmark, 3 passes)**

| Model file | Context window (tokens) | CAR off (tokens per second) | CAR 0.4, the default (tokens per second, difference to CAR off) |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | 245,760 | 83.09 | 109.01 (+25.92, +31.2 %) |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | 245,760 | 98.47 | 120.23 (+21.76, +22.1 %) |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | 245,760 | 102.44 | 121.73 (+19.29, +18.8 %) |

MTP with 3 guesses per step, q4 cache, 48 GiB of system RAM for the experts. Engine build (first 8 characters of the program's checksum): 755bb17c. Measured 2026-11-11.

**RX 9070 XT (16 GB, one card): prompt speed**

Not measured yet.

**RX 9070 XT (16 GB, one card): decode guard of the test runs (one prompt, 192 tokens answered, sampled at temperature 1.0 / top-p 0.95 / top-k 20, median of 3 runs)**

| Model file | Setting | Prompt size (tokens) | Decode speed after that prompt (tokens per second) | Prompt speed of the first request, nothing cached (tokens per second) | Engine build | Measured on (date) |
|---|---|---:|---:|---:|---|---|
| Qwen3.8-27B-IQ-A-Starlight | DFlash2 (7 guesses per step) | 10,024 | 86.75 | not measured yet | 73361439 | 2026-11-10 |
| Qwen3.8-27B-IQ-A-Starlight | MTP (3 guesses per step) | 10,024 | 69.81 | not measured yet | 73361439 | 2026-11-10 |
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | CAR off | 10,024 | 73.87 | 4,093.0 | 755bb17c | 2026-11-11 |
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | CAR 0.4 (the default) | 10,024 | 101.29 | 4,105.3 | 755bb17c | 2026-11-11 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | CAR off | 10,024 | 94.14 | 3,900.3 | 755bb17c | 2026-11-11 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | CAR 0.4 (the default) | 10,024 | 105.34 | 4,112.0 | 755bb17c | 2026-11-11 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | CAR off | 10,024 | 89.93 | 4,070.6 | 755bb17c | 2026-11-11 |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | CAR 0.4 (the default) | 10,024 | 118.13 | 4,123.5 | 755bb17c | 2026-11-11 |

The decode guard is a short fixed test of the test suite: one long prompt, the answer cut at 192 tokens, three times; the decode speed is the engine's own, the median of the three. Its prompt is long and its answer short, so it is a different measurement from the decode tables above, which come from short chats. The prompt speed is the engine's own number for the first request of the run, the only one for which nothing of the prompt was in the cache (the engine's line reads "0 restored from the prefix cache"): the later requests of the run find the prompt in the cache, so their speed says nothing about reading a prompt and is not shown. Engine build is the first 8 characters of the program's checksum.

A prompt speed that says "not measured yet": Qwen3.8-27B-IQ-A-Starlight, DFlash2 (7 guesses per step): the kept engine lines stop before the first request ends; Qwen3.8-27B-IQ-A-Starlight, MTP (3 guesses per step): the kept engine lines stop before the first request ends.

## RX 7900 XTX (24 GB, one card)

**RX 7900 XTX (24 GB, one card): 27B models, decode speed (standard decode benchmark, 3 passes, seed 1, run against the engine start the Launcher builds)**

| Model file | Speed mode | Decode speed (tokens per second) | Context window (tokens) | Measured on (date) |
|---|---|---:|---:|---|
| Qwen3.8-27B-Q4-mix-Starlight | DFlash2 (7 guesses per step) | 112.62 | 245,760 | 2026-12-01 |
| Qwen3.8-27B-Q4-mix-Starlight | MTP (3 guesses per step) | 68.11 | 245,760 | 2026-12-01 |

Engine build (first 8 characters of the program's checksum): ed9ef357. Cache type: q4_0.

**RX 7900 XTX (24 GB, one card): Flash-Next models, decode speed (Launcher benchmark, 3 passes)**

| Model file | Context window (tokens) | CAR off (tokens per second) | CAR 0.4, the default (tokens per second, difference to CAR off) |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next-iq3_s_turbo-Starlight | - | not measured yet | not measured yet |
| Qwen3.8-Flash-Next-iq3_xxs_turbo-Starlight | - | not measured yet | not measured yet |
| Qwen3.8-Flash-Next-iq3_xxs_turbo_mini-Starlight | - | not measured yet | not measured yet |

**RX 7900 XTX (24 GB, one card): prompt speed**

Not measured yet at the five sizes of the Launcher's own benchmark (2,000 to 64,000 tokens). Two long prompts that the test runs read cold are in the table after this one.

**RX 7900 XTX (24 GB, one card): long prompts read cold (test runs of 2026-12-01, started through the Launcher)**

| Model file | Speed mode | Prompt size (tokens) | Time until the first word (seconds) | Prompt speed (tokens per second) | Engine build | Measured on (date) |
|---|---|---:|---:|---:|---|---|
| Qwen3.8-27B-Q4-mix-Starlight | DFlash2 (7 guesses per step) | 7,009 | 6.0 | 1,161.3 | ed9ef357 | 2026-12-01 |
| Qwen3.8-27B-Q4-mix-Starlight | DFlash2 (7 guesses per step) | 220,582 | 436.0 | 506.1 | ed9ef357 | 2026-12-01 |
| Qwen3.8-27B-Q4-mix-Starlight | MTP (3 guesses per step) | 7,009 | 6.0 | 1,162.0 | ed9ef357 | 2026-12-01 |
| Qwen3.8-27B-Q4-mix-Starlight | MTP (3 guesses per step) | 220,582 | 434.8 | 507.5 | ed9ef357 | 2026-12-01 |

Each row is a prompt the engine had never seen: its own line for the request says that nothing came from the prefix cache. The speed is the engine's own number, the prompt tokens divided by the time until the first word. The start was the Launcher's default one (one chat, window of 245,760 tokens, q4 cache). The decode speed after these prompts was not measured in this run, so the table has no column for it. Engine build is the first 8 characters of the program's checksum.
