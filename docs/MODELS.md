# Models

163 tokenizers of published models were compared with the libraries that their formats come
from, in December 2026. Models that share the same file are only there once.

| File | Tokenizers | Compared with |
|---|---|---|
| `tokenizer.json` | 146 | `tokenizers` 0.23.2 |
| `tokenizer.model` | 7 | `sentencepiece` 0.2.3 |
| `tiktoken.model` | 5 | `tiktoken` 0.14.0 |
| `tekken.json` | 2 | `tiktoken` 0.14.0 |
| `vocab.json` and `merges.txt` | 1 | `tokenizers` 0.23.2 |
| `tokenizer.jsonl` | 2 | its rules in Python, see below |

For each one, about 45,000 texts in many languages, code, and random characters went
through `encode` and `escape`. For `tokenizer.json`, up to 600 prompts with control
tokens were also compared. Every ninth result was decoded again, at once and token by
token. The table counts all of these.

PLaMo and Apertus 1.5 had fewer texts, about 10,000 checks each. The library for PLaMo's files is
the code next to its models, so its rules were written down again in
[`reference.py`](../tests/reference.py), and compared with those.

**158 of 163 gave the same tokens and the same text for everything.** The others differ on
purpose. [TODO.md](TODO.md#where-it-differs-on-purpose) says more.

| Model | Different | Why |
|---|---|---|
| HuggingFaceTB/SmolLM3-3B | 3 of 45,666 | Its chat template has `<code>` in a sentence, so it counts as a control token here |
| IFM/Amber | 6 of 44,260 | Special tokens such as `</s>` stay in the decoded text there |
| sarvamai/sarvam-1 | 3 of 45,842 | Users can write `[INST]` and `<<SYS>>` there |
| soketlabs/EKA-1 | 96 of 45,842 | Users can write control tokens such as `<summary>` there |
| internlm/internlm3-8b-instruct | 2 of 47,522 | `escape` cuts the word `</s>` in another place than `encode` |

These texts had only a few control tokens in them. With others, such as `<｜User｜>` in the
middle of a text, more models differ for the same reason: DeepSeek-R1 does not mark that
token as special, so users can write it with `tokenizers`, but not here.

## All

| Publisher | Models |
|---|---|
| ai-sage | GigaChat-20B-A3B-instruct, GigaChat3.1-10B-A1.8B-bf16, GigaChat3.1-Audio-10B-A1.8B, GigaChat3.5-432B-A28B |
| ai21labs | AI21-Jamba-Reasoning-3B |
| Aleph-Alpha | Bienenelfe-1.1, Pharia-1-LLM-7B-control-aligned-hf |
| allenai | OLMo-2-0425-1B-Instruct, OLMoE-1B-7B-0125-Instruct, Olmo-3-7B-Instruct, olmicro-275m-base |
| Amazon-FMR | Ergo |
| arcee-ai | AFM-4.5B, Llama-3.1-SuperNova-Lite, Trinity-Mini |
| baidu | ERNIE-4.5-0.3B-PT, ERNIE-4.5-21B-A3B-Thinking, ERNIE-5.5-Flash-Preview |
| ByteDance-Seed | BFS-Prover-V2-7B, Cola2, Seed-Coder-8B-Instruct, Seed-OSS-36B-Instruct, academic-ds-9B |
| CohereLabs | North-Mini-Code-1.0 |
| deepseek-ai | DeepSeek-R1-Distill-Qwen-32B, DeepSeek-R1, DeepSeek-V3.2, DeepSeek-V4-Flash-0731, DeepSeek-V4.1-Flash |
| dots-studio | dots.llm1.inst, dots.ocr, dots.vlm1.inst, dots3-note-prev |
| google | cellgemma-e4b, gemma-4-12B-it-assistant, gemma-4-12b-it, gemma-4-26B-A4B-it-assistant |
| HuggingFaceTB | SmolLM2-135M, SmolLM3-3B, nanowhale-100m-base |
| ibm-granite | granite-3.1-1b-a400m-instruct, granite-3b-code-base-2k, granite-4.0-h-micro, granite-docling-258M |
| IFM | Amber, CrystalChat, Jais-ASR-W4A16-AWQ, K2-Horizon-7B |
| inclusionAI | LLaDA2.0-mini, Ling-3.0-tiny, Ling-mini-2.0, Ming-3.0-asr-tiny, Ming-3.0-tts-0.5B |
| internlm | internlm-chat-7b, internlm2-chat-7b, internlm3-8b-instruct |
| jdopensource | JoyAI-LLM-Flash |
| JetBrains | Mellum-4b-base, Mellum2.1-12B-A2.5B-Thinking |
| kakaocorp | kanana-1.5-15.7b-a3b-instruct, kanana-1.5-8b-instruct-2505, kanana-2-30b-a3b-instruct-2601, kanana-2-3b-instruct, kanana-2-o-1.3b |
| KRAFTON | Raon-1-mini, KORani-v3-13B |
| LGAI-EXAONE | EXAONE-3.5-7.8B-Instruct, EXAONE-4.0-32B, K-EXAONE-236B-A23B |
| LiquidAI | LFM2.5-230M-Base, LFM2.5-8B-A1B, LFM3-1.7B |
| meituan-longcat | LongCat-2.5, LongCat-Flash-Chat, LongCat-Next |
| microsoft | Phi-3.5-vision-instruct, Phi-4-mini-instruct, Phi-4-multimodal-instruct, phi-2, DialoGPT-medium |
| MiniMaxAI | MiniMax-H3-Image-PE, MiniMax-M1-40k, MiniMax-M2.5, MiniMax-Text-01-hf |
| mistralai | Mistral-7B-Instruct-v0.2, Mistral-7B-Instruct-v0.3, Mistral-Small-3.2-24B-Instruct-2506, Voxtral-Mini-3B-2507 |
| moonshotai | Kimi-K2-Instruct, Kimi-K3.1-Pro, Kimi-Linear-48B-A3B-Instruct, Moonlight-16B-A3B-Instruct |
| Motif-Technologies | Motif-3 |
| Nanbeige | Nanbeige4.3-33B |
| naver-hyperclovax | HyperCLOVAX-SEED-Omni-8B, HyperCLOVAX-SEED-Text-Instruct-0.5B, HyperCLOVAX-SEED-Vision-Instruct-3B |
| nex-agi | DeepSeek-V3.1-Nex-N1, Nex-N2.5-mini |
| nvidia | Gemma-4-26B-A4B-NVFP4, NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4, Qwen3.6-35B-A3B-NVFP4, Kimi-K2-Thinking-NVFP4 |
| openai | circuit-sparsity, gpt-oss-20b |
| openbmb | MiniCPM4-0.5B, MiniCPM5-15B-A2.5B |
| poolside | Laguna-S-2.1-NVFP4 |
| Qwen | Qwen3-0.6B |
| RecursiveSI | flint-int4 |
| reflection | Beam-1.0-501B-A23B |
| sarvamai | sarvam-1, sarvam-105b, sarvam-m |
| skt | A.X-3.1-Light, A.X-K1, kogpt2-base-v2 |
| soketlabs | EKA-1, bhasha-7b-8k-hi, gemma-3-dhvani, pragna-1b, sarthi-agri-v1 |
| stepfun-ai | Step-3.5-Flash, Step-Audio-2-mini, step3 |
| swiss-ai | Apertus-8B-Instruct-2509, Apertus-v1.5-8B |
| Tele-AI | telechat-7B |
| tencent | Hunyuan-A13B-Instruct, Hy-MT2-1.8B, Hy3-preview, Hy4-flash |
| tiiuae | Falcon-H1-Tiny-90M-Instruct, Falcon-Perception, Falcon3-1B-Instruct, falcon-7b, falcon-mamba-tiny-dev |
| trillionlabs | Gravity-30B-A5B-Preview, Tri-21B-Think, Tri-7B, Trida-7B, TxGravity-30B-A5B-Open |
| upstage | SOLAR-10.7B-Instruct-v1.0, Solar-Open-100B, Solar-Open2-250B, solar-pro-preview-instruct |
| XHToken | Spark-X2.6-4B |
| XiaomiMiMo | MiMo-V2.5-ASR, MiMo-V2.6-Flash-MOPD |
| XingChen-AGI | Xing4.1-Preview-NVFP4, Xing4.0-29B-A4B |
| yandex | AliceAI-Foundation-80B-A3B-Base, Yandex-8B-WMT26 |
| zai-org | GLM-4-9B-0414, GLM-4.5, GLM-4.7-Flash |
| Zyphra | ZAYA1-VL-8B, ZAYA1.5-8B-Diffusion, ZR1-1.5B, Zamba-7B-v1, Zamba2-7B-Instruct |
