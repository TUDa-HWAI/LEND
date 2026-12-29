# LEND

### Ultra-Long-Context Speculative Decoding Needs Only One Reader

[![Paper](https://img.shields.io/badge/arXiv-2612.45079-b31b1b.svg)](https://arxiv.org/abs/2612.45079)
[![Project page](https://img.shields.io/badge/Project-page-2f6fe4.svg)](https://tuda-hwai.github.io/projects/LEND/)

Xiaolin Lin<sup>1</sup>, Jingcun Wang<sup>1</sup>, Kai-Chiang Wu<sup>2</sup>, Bing Li<sup>3</sup>, Grace Li Zhang<sup>1</sup>

<sup>1</sup>TU Darmstadt, <sup>2</sup>NYCU, <sup>3</sup>TU Ilmenau

> **Code coming soon.** We will release our code, the complete evaluation suite and the reproduction scripts in this repository shortly. (The release may be delayed: our servers are currently shut down for security reasons, and we will upload everything once they are back online.)

![Figure 1 of the paper: acceptance length and KV cache up to 128K tokens](assets/teaser.png)

*Figure 1 of the paper (Qwen3.5-4B; drafters trained on at most 4K tokens).* (a) Tokens accepted per step on short inputs and on inputs of 32K, 64K and 128K tokens. (b) The drafter's own KV cache per request.

In speculative decoding, a small drafter predicts several tokens ahead, and the target model checks them in one pass. On long inputs, the drafter usually reads the whole input again, although the target has already read it. **LEND** (learn near, borrow far) trains the drafter to read only the last 128 tokens and lets it borrow **one group of the target's attention heads** to find everything else in the target's KV cache.

With Qwen3.5-4B and training inputs of up to 4K tokens, LendSpark (DSpark built on LEND)

- averages **4.91 tokens accepted per step** over 20 long-input sets from 32K to 1M tokens, against 1.87 for DSpark,
- keeps **2.5 MiB of KV cache** at every input length, against 20 GiB for DSpark at 1M tokens,
- decodes **3.1–3.4× as fast as the target alone** from 32K to 1M tokens in SGLang,
- needs **no selection during training**, yet supports it at inference with the same weights: reading only 1,024 selected positions of the target's KV cache instead of all of them changes acceptance by at most 0.02 tokens per step on average at each length from 32K to 128K tokens.

## Speed

**Drafting takes about the same time at every input length.** The draft pass of LendSpark takes 1.89 ms with 4K input tokens and 1.97 ms with 1M, while that of DSpark grows from 1.63 to 8.66 ms. Apart from the target's own pass, a decoding round of LendSpark costs as much at 1M tokens as at 4K.

<img src="assets/round.png" alt="Figure 5 of the paper: cost of a decoding round at 1M tokens" width="640">

*Figure 5 of the paper: cost of a decoding round on RULER at 1M tokens (Qwen3.5-4B in SGLang on one H100 GPU, a single request open).* (a) Time of a round, split into the target's verification pass and the drafter's pass. (b) Time per output token.

<img src="assets/concurrency.png" alt="Figure 6 of the paper: decoding speedup with up to 16 requests open" width="640">

*Figure 6 of the paper: decoding speedup with up to 16 requests open (Qwen3.5-4B in SGLang on one H100 GPU), over the target alone at the same number of requests, without the prefill.* In (b), every request generates 4,096 tokens.

## Supported Models

<table>
  <tr>
    <th rowspan="2">Target model</th>
    <th colspan="3"><a href="https://arxiv.org/abs/2612.45079">Paper</a></th>
    <th colspan="2">Upcoming</th>
  </tr>
  <tr>
    <th>LendFlash<br>(DFlash)</th>
    <th>LendSpark<br>(DSpark)</th>
    <th>LendFly2<br>(DFly2)</th>
    <th>LendMTP<br>(DMTP)</th>
    <th>LendSpine2<br>(DSpine2)</th>
  </tr>
  <tr>
    <td><a href="https://huggingface.co/Qwen/Qwen3.5-4B">Qwen3.5-4B</a></td>
    <td align="center">✅</td>
    <td align="center">✅</td>
    <td align="center">✅</td>
    <td align="center">–</td>
    <td align="center">–</td>
  </tr>
  <tr>
    <td><a href="https://huggingface.co/Qwen/Qwen3.5-9B">Qwen3.5-9B</a></td>
    <td align="center">✅</td>
    <td align="center">✅</td>
    <td align="center">✅</td>
    <td align="center">–</td>
    <td align="center">–</td>
  </tr>
  <tr>
    <td><a href="https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B">MiniCPM5-15B-A2.5B</a></td>
    <td align="center">–</td>
    <td align="center">✅</td>
    <td align="center">–</td>
    <td align="center">–</td>
    <td align="center">–</td>
  </tr>
  <tr>
    <td><a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a></td>
    <td align="center">–</td>
    <td align="center">–</td>
    <td align="center">–</td>
    <td align="center"><em>Coming soon</em></td>
    <td align="center"><em>Coming soon</em></td>
  </tr>
</table>

**Trained only on sequences of up to 4K tokens, and only on [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend).** This holds for every drafter marked ✅: the prompts come from Open-PerfectBlend, each target writes the responses for its own drafters with thinking off, and no long-context data is used. We estimate that this is about 0.59B tokens per epoch, or about 1.8B tokens over the three epochs of training. The same drafters handle inputs of up to 1M tokens.

✅: trained and evaluated in the paper. We will upload the drafter weights to Hugging Face and link them in this table. In parentheses: the drafter that is built on LEND.

## Method

![Figure 3 of the paper: the method](assets/method.png)

*Figure 3 of the paper: LEND at inference (target Qwen3.5-4B).* (a) Near read (orange): every draft layer reads the last 128 tokens with its own trained heads. Far read (purple): it reads the whole input with frozen copies of one head group of target layer 19, using the keys and values that the target has cached. (b) Inside a draft layer, the far read is repeated to 16 heads, scaled by a gate computed from the near read, and added to the near read. Snowflakes: frozen; flames: trainable; dashed: optional. Gate values and picked cells are schematic.

Parallel drafters such as DFlash and DSpark can be built on LEND without changing their training.

## Citation

```bibtex
@misc{lin2026lend,
  title         = {{LEND}: Ultra-Long-Context Speculative Decoding Needs Only One Reader},
  author        = {Lin, Xiaolin and Wang, Jingcun and Wu, Kai-Chiang and Li, Bing and Zhang, Grace Li},
  year          = {2026},
  eprint        = {2612.45079},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

## Acknowledgements

LEND builds on many open-source projects. We thank their authors and communities.

**Training and drafters**

- [DeepSpec](https://github.com/deepseek-ai/DeepSpec): the training and evaluation framework that our code extends, with DSpark and DFlash
- [AngelSpec](https://github.com/Tencent/AngelSpec): the Muon optimizer, the learning-rate schedule and the components of DFly2
- [SpecForge](https://github.com/sgl-project/SpecForge): parts of the training code, through DeepSpec and LongSpark; its loss kernel draws on [Unsloth](https://github.com/unslothai/unsloth) and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
- [DFlash](https://github.com/z-lab/dflash): the drafter behind LendFlash
- [LongSpark](https://github.com/Hao-Yuan-He/LongSpark): a baseline with a fixed-cost drafter, and the CodeSpan evaluation set

**Serving and kernels**

- [SGLang](https://github.com/sgl-project/sglang): the serving engine in which we run LEND and measure its speed
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [SGLang's version of it](https://github.com/sgl-project/sgl-flash-attn): the attention kernel into which we build the selection of far positions
- [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention): the linear-attention layers of Qwen3.5
- [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers) and [Triton](https://github.com/triton-lang/triton)
- [YaRN](https://github.com/jquesnelle/yarn): the context extension for inputs beyond the native window

**Models and training data**

- [Qwen3.5](https://huggingface.co/Qwen) and [MiniCPM5](https://huggingface.co/openbmb): the target models
- [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend): the training prompts
- [LongAlign](https://github.com/THUDM/LongAlign): the long-context training data of the baselines marked "+ LongAlign" in the paper

**Evaluation sets**

- General-purpose: [GSM8K](https://github.com/openai/grade-school-math), [MATH-500](https://github.com/openai/prm800k), [AIME 2025](https://maa.org/maa-invitational-competitions/), [MBPP](https://github.com/google-research/google-research/tree/master/mbpp), [HumanEval](https://github.com/openai/human-eval), [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), [MT-Bench](https://github.com/lm-sys/FastChat), [Alpaca](https://github.com/tatsu-lab/stanford_alpaca), [Arena-Hard v2](https://github.com/lmarena/arena-hard-auto)
- Long inputs: [LongSpec](https://github.com/sail-sg/LongSpec), [CodeSpan](https://github.com/Hao-Yuan-He/LongSpark), [LongSWE (LongCodeBench)](https://openreview.net/forum?id=GFPoM8Ylp8), [AgentLongBench](https://arxiv.org/abs/2601.20730), [SWE-bench](https://github.com/SWE-bench/SWE-bench), [RULER](https://github.com/NVIDIA/RULER), [MemAgent](https://github.com/BytedTsinghua-SIA/MemAgent)
