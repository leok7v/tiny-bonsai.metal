# tiny-bonsai.metal

Ternary Bonsai 2 (2B, 4B and 9B, `PTQ1_0`) running entirely on Metal. A single
Metal kernel (`encode_pass`) builds an `MTLIndirectCommandBuffer` for all
layers, so the host executes prefill in one call and decode in one call.
No dependencies beyond Metal, Foundation, and SwiftUI.

## Files

```
bonsai.h       C API (llm_open, llm_feed, llm_chat, llm_bench, ...)
bonsai.c       GGUF loader, BPE tokenizer, sampler, Metal ICB host, CLI
bonsai.metal   PTQ1_0 + Qwen3.5 GDN/Attention/Hadamard kernels + ICB encoder
bonsai4.metal  the same kernels with the Metal 4 tensor prefill
bonsai.swift   SwiftUI app for macOS and iOS
tests.c        tests; it includes bonsai.c
words.h        the word lists of the long talks of the tests
Makefile       CLI, macOS app, iOS install/bench, Xcode generation
project.yml    XcodeGen spec (macOS + iOS)
```

Build `bonsai.c` with `-DNO_MAIN -x objective-c -fobjc-arc` to embed it as
a library.

## CLI build and run (macOS)

```sh
make check                    # builds bonsai + bonsai.metallib, runs smoke tests
make test                     # tests.c: sampler, parser, chat, thought, state cache
make test-full                # adds the long talks, recall and capitals, with cuts
./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --prompt "What is the capital of France?"
./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --prompt "17 * 23?" --think 200
./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --bench --rounds 3
make mac                      # builds and launches bonsai-app (SwiftUI)
```

Works with both `.gguf` and `.ggxf` files for Bonsai 2 2B, 4B and 9B (`PTQ1_0`).

`struct llm_reply` takes `top_k`, `presence_penalty`, `frequency_penalty`
and `repetition_penalty`. With `think` set the model thinks first, and the
reply holds the thought up to `</think>`. `think_soft` closes the thought at
the first new line after that many tokens, `think_hard` at that many.
`llm_state_save` and `llm_state_load` keep a long prefix in a file, so a
later prompt that starts with it does not read it again.

A chat that outgrows the context drops its oldest exchanges and goes on. The
system message and the last question stay. `llm_state_load` refuses a file
that an older build saved.

## Xcode project (macOS and iOS)

`Bonsai.xcodeproj` is generated from `project.yml` with
[XcodeGen](https://github.com/yonaskolb/XcodeGen) (`brew install xcodegen`):

```sh
make xcode                    # links/downloads the 2B model and runs xcodegen generate
open Bonsai.xcodeproj
```

Or directly:

```sh
xcodegen generate
```

`project.yml` defines a single multi-platform `Bonsai` target
(`supportedDestinations: [macOS, iOS]`). Set `DEVELOPMENT_TEAM` in
`project.yml` to your own team before deploying to a device:

```sh
make ios                      # build, install, and launch on connected iOS device
make bench                    # run on-device --bench over devicectl
```

## Speed and memory

At depth 0, context 8192, in tokens a second: pp512 reads a prompt of 512
tokens, tg128 writes 128 tokens. A row is the 2B unless it names the 4B.

| Device | pp512 | tg128 | Footprint |
|---|--:|--:|--:|
| MacBook Pro, M5 Max | 9,497 | 319 | 291 MiB |
| iPhone 16e, A18 | 351 | 44.9 | 194 MiB |
| iPad mini 7, A17 Pro | 400 | 50.7 | 199 MiB |
| iPad mini 7, A17 Pro, 4B | 134 | 21.1 | 404 MiB |
| iPad mini 6, A15 | 300 | 40.1 | 176 MiB |
| iPhone 12 mini, A14 | 166 | 31.6 | 175 MiB |

Each cell is the median of 10 rounds: 2 runs of 5 after a warm-up round,
with the device idle before each run. The 2B on the iPad mini 7 is 1 run
of 5. The 4B there slows under load, from 153 to 99 over a run.

On an Apple10 GPU (M5) with macOS 26 or iOS 26, prefill multiplies int8
by int8 on the Neural Accelerators through Metal 4 tensor ops, from
`bonsai4.metallib`. Other GPUs run the simdgroup kernels of
`bonsai.metallib`. `--no-tensor` runs those on an M5 too: 3,381 t/s.

## Credits

The models are
[Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
by [PrismML](https://prismml.com), built on
[Qwen3.5](https://huggingface.co/Qwen) by the Qwen team, Alibaba. The
weights are under the Apache-2.0 license and are not part of this repo.

## License

MIT, see [LICENSE](LICENSE).
