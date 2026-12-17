# tiny-bonsai.metal

Ternary Bonsai 2 (2B and 4B, `PTQ1_0`) running entirely on Metal. A single
Metal kernel (`encode_pass`) builds an `MTLIndirectCommandBuffer` for all
layers, so the host executes prefill in one call and decode in one call.
No dependencies beyond Metal, Foundation, and SwiftUI.

## Files

```
bonsai.h       C API (llm_open, llm_feed, llm_chat, llm_bench, ...)
bonsai.c       GGUF loader, BPE tokenizer, sampler, Metal ICB host, CLI
bonsai.metal   PTQ1_0 + Qwen3.5 GDN/Attention/Hadamard kernels + ICB encoder
bonsai.swift   SwiftUI app for macOS and iOS
tests.c        tests; it includes bonsai.c
Makefile       CLI, macOS app, iOS install/bench, Xcode generation
project.yml    XcodeGen spec (macOS + iOS)
```

Build `bonsai.c` with `-DNO_MAIN -x objective-c -fobjc-arc` to embed it as
a library.

## CLI build and run (macOS)

```sh
make check                    # builds bonsai + bonsai.metallib, runs smoke tests
make test                     # tests.c: sampler, parser, chat, thought, state cache
./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --prompt "What is the capital of France?"
./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --prompt "17 * 23?" --think 200
./bonsai Ternary-Bonsai-2-2B-PTQ1_0.gguf --bench --rounds 3
make mac                      # builds and launches bonsai-app (SwiftUI)
```

Works with both `.gguf` and `.ggxf` files for Bonsai 2 2B and 4B (`PTQ1_0`).

`struct llm_reply` takes `top_k`, `presence_penalty`, `frequency_penalty`
and `repetition_penalty`. With `think` set the model thinks first, and the
reply holds the thought up to `</think>`. `think_soft` closes the thought at
the first new line after that many tokens, `think_hard` at that many.
`llm_state_save` and `llm_state_load` keep a long prefix in a file, so a
later prompt that starts with it does not read it again.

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

## Speed and memory (M5 Max, ctx 8192, depth 0)

| Model (`PTQ1_0`) | ICB ops | pp512 | tg128 | RSS | Footprint |
|---|--:|--:|--:|--:|--:|
| Bonsai 2 2B | 442 | 2,859–2,974 t/s | 256–296 t/s | 177 MiB | 290 MiB |
| Bonsai 2 4B | 612 | 1,103–1,146 t/s | 156–158 t/s | 381 MiB | 495 MiB |

On iPhone, Bonsai 2 2B with the same settings, one quick run each:

| Device | pp512 | tg128 | Footprint |
|---|--:|--:|--:|
| iPhone 16e (A18) | ~350 t/s | ~45 t/s | 194 MiB |
| iPhone 12 mini (A14) | 137-165 t/s | 26-35 t/s | 175 MiB |

The A14 slows down as it warms up. The A13 and older do not work: the
prefill kernels need SIMD-group matrices, which start with the A14.

## Credits

The models are
[Ternary Bonsai 2](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
by [PrismML](https://prismml.com), built on
[Qwen3.5](https://huggingface.co/Qwen) by the Qwen team, Alibaba. The
weights are under the Apache-2.0 license and are not part of this repo.

## License

MIT, see [LICENSE](LICENSE).
