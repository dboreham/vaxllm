# vaxllm

LLMs seemed to come to humanity in a forehead-slapping moment around 2018, followed
by a fairly short ramp up in model size and inference hardware performance until they
took all our jobs away in 2026. Having lived through the preceding decades of computing
and "not very useful AI" since the 1970s, this very quick emergence of the technology
made me wonder why nobody had conceived of the LLM structure much earlier. There didn't
seem to be any particular profound reason why it took until 2018. Could there, perhaps
in an alternative branch of the multiverse have been some very clever person who 
could have come up with the general idea in, say, 1990? Of course using hardware of the
day, even "big iron", they could only have trained and run a very small model.
But that would have been ok, right? That person would have been able to say "hey this 
is pretty crappy, but it shows the way to do AI, and I bet that by...oh...2026
computers will be so much bigger and faster that something like this could do all your jobs".
Perhaps in that universe that person gets put in prison...

Anyway, inspired by the thought of getting in the time machine back to those olden days,
I and my "Dr Who companion" Claude embarked on this project to see if we could run inference
with any sort of model on a VAX. By chance we happened to have a VAX handy, and Claude
turns out to be a wiz at VMS sysadmin, so allow me to present:

Running small modern language models on a 1990s VAX.

This project asks a counterfactual question: if the transformer and the training recipe
had been known in the 1980s, could the hardware of the time have *run* a language model?
To find out, it runs Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c)
TinyStories models, real Llama-2 architecture transformers trained to write children's
stories, on OpenVMS VAX. They run both under emulation and on a real VAXstation 4000/60.

![A session on the emulated MicroVAX: logging in, a one-shot story from stories260K, a few
turns of interactive story writing, then the 42M model](docs/demo.gif)

*Recorded on the MicroVAX 3900 emulator, which runs about 4–5× faster than the real
VAXstation. Pauses are shortened, and the stories42M run is sped up about 20× (the real
emulator speed is in its tok/s line).*

## Results

All figures are for int8-quantized models with greedy decoding. They were measured on a
VAXstation 4000/60 (KA46, 80 MB, OpenVMS VAX 7.3, Compaq C V6.4) and on an open-simh
MicroVAX 3900 emulator running on a modern PC.

| Model | Params | Weights (int8) | Run-time memory | VAXstation 4000/60 | Emulator |
|---|---|---|---|---|---|
| stories260K | 0.26 M | 0.28 MB | < 1 MB | 3.26 tok/s | ~15 tok/s |
| stories15M | 15 M | 16 MB | 18 MB | 0.085 tok/s (11.8 s/token) | 0.36 tok/s |
| stories42M | 42 M | 44 MB | 47 MB | 0.031 tok/s (32 s/token) | 0.128 tok/s |

- **stories260K** is small enough to have fit in the memory of a
  [VAX-11/780](https://gunkies.org/wiki/VAX-11/780), DEC's original 1977 VAX. Typical
  11/780s had 8 or 16 MB of memory, but the machine could in theory take 64 MB. A very
  wealthy owner could therefore have approached the 47 MB that stories42M needs.
- **stories42M** is the largest model that fits in the VAXstation's 80 MB. It ran with
  CPU time close to wall time and no paging trouble (peak working set ≈ 46 MB).
- **The emulator** is about 4–5× faster than the real 4000/60.
- **Output matches across machines:** the real VAX's int8 output is byte-for-byte
  identical to the emulator's. Against Linux, the float path differs by about 1e-4 in the
  logits because the math libraries differ. Int8 quantization occasionally turns that
  difference into a different token, so a VAX story can drift from the Linux one partway
  through.
- **Quantization speed:** int8 runs at about the same speed as float (about 12% faster
  on the real VAX, slightly slower in the emulator). Its value is the 4× memory saving,
  which is what lets stories42M fit at all.

### Extrapolating to a VAX-11/780

By definition the 11/780 is rated at 1 VUP (VAX Unit of Performance). The VAXstation
4000/60 is rated at 12 VUPs, with SPECint89 11.1 and SPECfp89 12.6 (figures from
gunkies.org). Dividing the measured 4000/60 speeds by 12 gives a rough estimate for an
11/780 with the FP780 floating-point accelerator:

| Model | Memory needed | Fits a typical 8–16 MB 11/780? | Est. time per token | Est. story turn (~40 tokens) |
|---|---|---|---|---|
| stories260K | < 1 MB | Yes | ~4 s | ~2.5 min |
| stories15M | 18 MB | No: needs a larger memory configuration | ~2.5 min | ~1.5 hours |
| stories42M | 47 MB | Only near the 64 MB maximum | ~6.5 min | ~4–5 hours |

These are estimates, not measurements:

- **The scale factor:** VUP ratings come from general benchmarks, not from this code, so
  treat the factor of 12 as good to within perhaps ±30%. The workload is mostly integer
  multiply-adds on int8 weights, so SPECint is the better guide.
- **Without the FP780,** the floating-point instructions ran in microcode, so the float
  parts of the computation would be several times slower. These are the attention,
  normalization, softmax and per-group scaling steps.
- **Memory bandwidth is not the limit:** even stories42M reads its 44 MB of weights once
  per token. That is a few seconds over the 11/780's memory bus, which is small next to the
  minutes of arithmetic.

Even at these speeds, stories260K would have been an interactive (if slow) story
partner on a 1977 machine. The largest model is a run-overnight proposition, but it is a
working one.

## How it works

`src/vaxrun.c` is a port of llama2.c's `run.c` to C89, so that it builds with the VAX C
compilers of the era:

- **C89 throughout:** declarations at the top of each block, no `//` comments, and no
  64-bit integers. Sampling uses a 32-bit xorshift RNG.
- **No `mmap`:** the checkpoint is read into `malloc`'d memory.
- **VAX floating point:** the weights are stored as IEEE-754 and converted to VAX
  F_floating at load time (an exponent rebias plus a 16-bit word swap).
- **No overflow traps:** `exp()` arguments are clamped, because the VAX traps on
  floating overflow.
- **Int8 weights:** VQ8 files hold Q8_0-style group quantization (groups of 64), in the
  manner of llama2.c's `runq.c`. Dot products are done in integer arithmetic.
  Embedding rows are dequantized on demand.
- **KV cache:** it is sized to the number of steps actually requested, not the model's full
  context. This is what makes stories42M fit.

The same source builds and runs on Linux, which is useful for comparing output.

## Layout

| Path | What it is |
|---|---|
| `src/vaxrun.c` | The inference engine. It handles float `.bin` and int8 `.vq8` checkpoints, in one-shot or interactive story mode. |
| `src/demo.com` | DCL procedure for one-shot generation: `@DEMO [SMALL\|MEDIUM\|LARGE] [prompt] [steps] [temp]` |
| `src/story.com` | DCL procedure for interactive story writing: `@STORY [SMALL\|MEDIUM\|LARGE] [temp] [memory]` |
| `scripts/quantize.py` | Converts a llama2.c float checkpoint to VQ8 int8 format. |
| `scripts/mkkitiso.py` | Packs files into an ISO 9660 image that VMS can mount, used to move files into the emulator. |
| `scripts/vaxcon.py` | Drives the SIMH console over telnet. |
| `scripts/vmsrun.py` | Logs in to a VMS system over telnet, runs DCL commands and logs out. |
| `scripts/vmscast.py`, `scripts/castcut.py` | Record the demo session as an asciinema cast and shorten its pauses. The GIF is rendered with [agg](https://github.com/asciinema/agg). |
| `vms/` | The MicroVAX 3900 emulator configuration (`vax.ini`, `run.sh`). |
| `vs4000/` | A VAXstation 4000/60 emulator configuration, for booting an image of a real disk. |

Not in the repository: OpenVMS media and layered product kits (`kits/`, `images/`),
license PAKs (`licenses/`), disk images, the models (`models/`) and the emulator build
(`tools/`). You need to supply your own OpenVMS VAX installation and hobbyist licenses.

## Getting the models

Download from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas) and the
llama2.c repository:

```sh
mkdir -p models && cd models
curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin
curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
curl -LO https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
curl -LO https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
```

Quantize them to int8 (this needs numpy):

```sh
for m in stories260K stories15M stories42M; do
    python3 scripts/quantize.py models/$m.bin models/$m.vq8
done
```

## Trying it on Linux

```sh
gcc -O2 -o vaxrun src/vaxrun.c -lm
./vaxrun models/stories15M.vq8 -z models/tokenizer.bin -n 128 -i "Once upon a time"
./vaxrun models/stories260K.vq8 -z models/tok512.bin -m story -n 512
```

Options: `-t` temperature (0 = greedy), `-p` top-p, `-s` seed, `-n` steps (or story memory
in story mode), `-i` prompt, `-z` tokenizer, `-m story` interactive mode, and `-d 1` to
print each greedy token's id, logit and margin.

## Running on VMS

Copy these files into one directory. Use binary FTP, or an ISO image for the emulator.
VMS shortens the names to 8.3, so rename them on the way:

| Local file | VMS name |
|---|---|
| `src/vaxrun.c` | `VAXRUN.C` |
| `src/demo.com`, `src/story.com` | `DEMO.COM`, `STORY.COM` |
| `models/stories260K.vq8` | `S260K.VQ8` |
| `models/stories15M.vq8` | `S15M.VQ8` |
| `models/stories42M.vq8` | `S42M.VQ8` |
| `models/tok512.bin`, `models/tokenizer.bin` | `TOK512.BIN`, `TOKENIZER.BIN` |

Text files must end up as stream-LF. If they arrive in another format, fix them with
`SET FILE/ATTRIBUTES=RFM:STMLF`. Binary files can be left as they arrive.

Then build and run:

```
$ CC/OPTIMIZE VAXRUN
$ LINK VAXRUN
$ @DEMO SMALL "Once upon a time"
$ @STORY LARGE
```

### Story mode

`@STORY` turns the model into a writing partner:

- **Taking turns:** type a line and the VAX continues the story for a sentence or two.
- **Continuing alone:** press Return on an empty line to let the VAX carry on by itself.
- **Stopping:** type `QUIT` or press Ctrl-Z.
- **Starting over:** when the story memory fills, or the model ends the story, it prints
  `[The End]` and starts a new one.
- **Progress:** after each turn it prints the token count, the CPU time and how much of the
  story memory is used.

Typical turn times on the 4000/60 are 15–25 s for SMALL, several minutes for MEDIUM and
20–35 minutes for LARGE. The VAX also spends time reading each word you type, at about
the same cost as writing one.

### Memory and quotas

stories42M needs about 47 MB of virtual memory and a working set to match. On the
VAXstation that took:

- **System parameters:** `VIRTUALPAGECNT` and `WSMAX` raised, with a 400,000-page page file.
- **Process quotas:** `PGFLQUOTA` around 300,000 pages and `WSEXTENT` around 137,000 pages.

The emulator is configured with 128 MB, and `MODPARAMS.DAT` sets `PHYSICALPAGES=262144`
so VMS uses all of it.

## The emulator

`vms/run.sh` starts an open-simh MicroVAX 3900 with 128 MB of memory. Its ports are:

- **2300:** the console.
- **2301:** the SIMH remote console.
- **2323 and 2121:** telnet and FTP, forwarded to the guest.

The TOY clock is kept in `vms/toy.dat`, so the guest keeps its own date rather than taking
the host's. That matters because the hobbyist PAKs have an expiry date.

## Credits

The model architecture, the TinyStories checkpoints and the original `run.c` are by
Andrej Karpathy ([llama2.c](https://github.com/karpathy/llama2.c), MIT License). The
TinyStories dataset is by Ronen Eldan and Yuanzhi Li. The emulation uses
[open-simh](https://github.com/open-simh/simh).
