# Inkling 2 Mini on Strix Halo under Windows (Vulkan, Lemonade)

> **Snapshot, not maintained.** This is the state of 3 December 2026: one patch against llama.cpp `779b413a6` (30 November 2026), measured on one machine. llama.cpp is changing fast around Inkling, and parts of this patch are already covered by open upstream and fork PRs (see [Related work](#related-work)). Use it as a reference and a data point, not as a product.
>
> The code and the measurements were made with an AI coding agent (Claude, Anthropic) on my machine. I ran it, checked the numbers and use it every day, but I did not write the kernels by hand.

Thinking Machines' [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (24-layer looped MoE, 128 experts, top-8) on an AMD Ryzen AI Max+ PRO 395 (Radeon 8060S, `gfx1151`, 128 GB, 64 GB of it for the GPU) under Windows 11 with the AMD Vulkan driver, served by [Lemonade](https://github.com/lemonade-sdk/lemonade).

Most Strix Halo work on Inkling targets Linux (RADV or ROCm). This is the Windows path: the AMD proprietary Vulkan driver (32.0.32029.2010), llama.cpp, Lemonade Server, and a coding agent (Oh My Pi, `omp`) on top.

## Results

Decode speed in tok/s, on AC power. The first row uses the original IQ4_NL file, all other rows the f16 controller copy of it (see [below](#what-is-in-the-patch)). All runs use `-t 4 --poll 0`.

| Setup | Code | Prose | Tool-call JSON |
|---|---|---|---|
| Lemonade's own llama.cpp build (b12670, late November), original file | 30.5 | 30.5 | 31.5 |
| llama.cpp master `779b413a6`, unpatched (`llama-bench tg128`) | ~34 | | |
| patched, no drafter (`llama-bench tg128`, an earlier state of the patch) | 41.3 | | |
| patched, no drafter (llama-server) | 40.2 | 40.2 | 38.5 |
| **patched, DFlash2 drafter, n-max 3, temperature 1.0** | **60.6** | **39.9** | **66.8** |
| patched, DFlash2 drafter, n-max 3, greedy | 49.1 | 45.4 | 68.0 |
| same as bold row, through Lemonade (port 13305) | 59.5 | 44.7 | 67.1 |

Server numbers are the median of 3 runs of up to 768 tokens (tool-call answers are 38-112 tokens) on a long-lived `llama-server` with one slot, like Lemonade runs it, with `reasoning_effort low`. Prose gains nothing because the drafter guesses free text badly: about 37 % of its proposals are accepted, against about 70 % for code. Prose numbers vary more than the others between runs.

Through the coding agent Oh My Pi (its own ~11k-token system prompt and tools, `reasoning_effort high`, through Lemonade, 2 runs each):

| | Code | Prose | Tool search |
|---|---|---|---|
| no drafter | 34.7 / 34.6 | 34.3 / 34.7 | 35.1 / 34.5 |
| DFlash2, n-max 3 | 60.5 / 57.5 | 30.6 / 43.2 | 59.5 / 50.8 |

Prompt processing is the weak spot: about 700 tok/s for an 11k-token prompt. The server caches the agent's system prompt, so only the first request after loading pays for it.

## Correctness

The patch only changes the order in which floating-point sums are formed. Speculative decoding only proposes tokens, and the target model checks each one.

- KL divergence against unpatched master on the same machine (`llama-perplexity --kl-divergence`), with the original IQ4_NL file. ubatch 1: 7.8e-4, same top token 99.2 %. ubatch 8: 1.8e-3 / 97.6 %. ubatch 512: 2.3e-3 / 97.7 %. 4 parallel sequences: 2.4e-3 / 99.0 %.
- The limit I used (KLD <= 3e-3, same top token >= 97.5 %) sits just outside the difference between the CPU and the Vulkan backend of the unpatched build (2.3-2.8e-3, 97.8-98 %, measured on b12670).
- The f16 controller copy was checked on that older base (b12670): the patch plus the f16 copy, against stock, gave 1.3e-3 / 98.8 % in decode and 2.6e-3 / 97.9 % in prefill.
- The fused kernels are **not byte-identical** to the unfused path, because they sum in a different order. The graph cache and the grouped verify kernel gave identical output in every check I ran: same KLD to the last digit, same accepted-token counts in every run, same greedy text. There was no bitwise comparison.
- `test-backend-ops` on Vulkan0, all passing:
  - MOE_SITU_FUSE and MOE_DOWN_FUSE for 1 to 8 tokens;
  - MUL_MAT_ID 1300/1300, MUL_MAT 2873/2873, MIX_FUSE 270/270, TOPK_MOE 696/696.

## What is in the patch

`patches/opt18.patch`, against llama.cpp `779b413a6`:

1. **Graph per ubatch shape** (`src/llama-context.cpp`).
   - With speculative decoding the server alternates between 1-token decode and (1 + n)-token verify. Each switch rebuilt the graph. On this driver `ggml_vk_graph_optimize` alone took 23.8 ms for Inkling's ~11k nodes, about one token's worth of time.
   - Now the context keeps up to 8 graphs, each with its own scheduler. A switch costs 0.3-2 ms instead of 26-29 ms.
   - At n-max 3 this took prose from about 16 % slower than no speculation (33.9 against 40.2 tok/s) to about the same speed.
   - `LLAMA_GRAPH_CACHE=0` turns it off. Upstream has a more general version in review: ggml-org/llama.cpp#31156.
2. **Grouped MoE verify kernel** (Vulkan, iq4_nl). In a verify batch of 2-8 tokens, each chosen expert is read once for all tokens that chose it. With real text, 4 tokens choose about 19 distinct experts instead of 32. The 4-token verify graph goes from 48.8 to 46.4 ms, +2-4 % end to end. `GGML_VK_DISABLE_MOE_GRP=1` turns it off.
3. **Fused MoE mat-vecs** (Vulkan, iq4_nl).
   - The gate_up of the 8 experts and the SITU activation run in one mat-vec.
   - The down projection and the weighted sum over the experts run in another.
   - The gain is small: +0.7 % per token, measured on an older base (b12670).
   - `GGML_VK_DISABLE_MOE_SITU=1` and `GGML_VK_DISABLE_MOE_DOWN=1` turn them off.
4. **Elementwise fusions** for Inkling's loop architecture (clip, SITU, depth mix, loop gate, short-conv residual scale, extended top-k MoE), with matching changes in `src/models/inkling2.cpp`. This is most of the step from 34 to 40-41 tok/s; both numbers were measured with the f16 controller copy. Several of these overlap with fusions in review in halo-box/strix-llama.cpp.
5. **`--spec-adaptive`** (optional, off by default): at each step it runs either the full draft or no draft, chosen from measured step times. With the graph cache it no longer helps much. A similar idea, driven by the acceptance rate, is in ggml-org/llama.cpp#32773.
6. DSpark drafter: argmax from its sorted top-64 (drafter side only).

**f16 controller copy** (`tools/ctrl_f16.py`): stores the 168 f32 loop-controller and router tensors of the GGUF as f16. The largest relative error is 3e-7. It saves about 142 MB of reads per token: +2.2 %, measured on b12670.

## How to reproduce

1. **Build** in an MSYS2 UCRT64 shell (no admin rights needed): `bash scripts/build.sh <work-dir>`. The result is in `<work-dir>/llama.cpp/build-rel/bin`.
   - The binaries are static and run outside MSYS2.
   - `-DGGML_NATIVE=ON` ties them to the CPU of the build machine.
   - The web UI is not built.
2. **Model**: download `Inkling-2-Mini-IQ4_NL.gguf` and `mmproj-Inkling-2-Mini-Q8_0.gguf` from [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF). Then, with a normal Windows Python that has numpy:
   `python tools/ctrl_f16.py <work-dir>/llama.cpp/gguf-py Inkling-2-Mini-IQ4_NL.gguf Inkling-2-Mini-IQ4_NL-ctrlf16.gguf`
3. **Drafter**: convert [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2). Run `pip install -r requirements.txt` in the llama.cpp tree first. The patch does not touch the converter.
   ```
   python convert_hf_to_gguf.py <DFlash2 download> --target-model-dir <thinkingmachines/Inkling-2-Mini download> --outtype q8_0 --outfile dflash2-Inkling-2-Mini-Q8_0.gguf
   ```
   The converter needs the target's `config.json`, its tokenizer and `model.llm.embed_norm.weight`.
   - A ready-made alternative is the DSpark drafter in [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/`).
   - I did not measure DSpark on the final patch. Before the graph cache it gained less than DFlash2 on code and more on tool calls.
4. **Lemonade** (tested with 2026.47.1). Lemonade Server must be running (port 13305). Then, in a normal PowerShell window:
   `powershell -ExecutionPolicy Bypass -File scripts/lemonade-enable.ps1 -Bin <build-rel\bin> -Model <...ctrlf16.gguf> -Mmproj <mmproj.gguf> -Draft <drafter.gguf>`
   - `llamacpp.vulkan_bin` is global, so every llamacpp model in Lemonade uses this build. Gemma-4-26B-A4B runs fine on it (72.9 tok/s).
   - All numbers above used `-t 4 --poll 0`, which I set globally with `lemonade config set "llamacpp.vulkan_args=-t 4 --poll 0"`. The script does not change it.
   - Keep the drafter outside Lemonade's `extra_models_dir`. Otherwise it shows up as a chat model in the model list.
   - Text, image input, tool calls and `reasoning_effort high` work with the drafter.
   - `scripts/lemonade-disable.ps1` puts Lemonade back on its own build.
5. **Oh My Pi**: the new model needs a `modelOverrides` entry with `input: [text, image]` in `models.yml`. Without it, `omp` rejects images. Then run `omp models refresh`.

## Limits

- Windows and the AMD Vulkan driver only. Not tested on Linux, RADV, ROCm or any other GPU.
- The MoE kernels only cover iq4_nl experts. Other quantizations (Q4_K_XL, NVFP4, ...) use the normal path.
- `--parallel` greater than 1 is not tested.
- With backend sampling in the target, the graph cache is bypassed. This is correct but gains nothing.
- `scripts/lemonade-enable.ps1` is a cleaned-up version of the script I use. The cleaned-up version itself has not been run yet.
- `test-backend-ops` has no cases yet for some edge layouts of the grouped kernel:
  - an ids view whose row stride differs from the slot count;
  - a fixed seed for the random ids.

## Related work

- [ggml-org/llama.cpp#31156](https://github.com/ggml-org/llama.cpp/pull/31156): graph arenas per topology (the general form of item 1).
- [ggml-org/llama.cpp#32773](https://github.com/ggml-org/llama.cpp/pull/32773): Inkling DSpark measurements for 16 GB cards, adaptive pausing.
- [halo-box/strix-llama.cpp](https://github.com/halo-box/strix-llama.cpp): the Strix Halo llama.cpp fork, with Inkling fusions in review (#329, #331, #333).
- [ericflo/inkling-2-mini-loom](https://github.com/ericflo/inkling-2-mini-loom): Inkling-2-Mini on Strix Halo via AMD Loom (NVFP4 + Q8_0 + DSpark).

## License

MIT, like llama.cpp. The patch modifies llama.cpp source files, which stay under llama.cpp's MIT license.
