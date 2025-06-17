# 1. Introduction
Welcome to the CXL-accelerated LLM serving wiki! Here, we explore how cutting-edge memory-expansion techniques can dramatically improve the performance and cost-efficiency of large-language-model (LLM) inference services.

In our experiments, we focused on **offloading prompt-related KV cache to Compute Express Link(CXL) memory—a lower-cost, high-capacity resource tier—to alleviate on-GPU and host DRAM memory pressure.** Using two leading open-sourced serving engines, vLLM V1 and LMCache, we demonstrated that integrating CXL memory into the serving stack raises the prompt cache hit ratio significantly. As cache hits climb, we observe notable reductions in time-to-first-token (TTFT), ensuring faster initial responses.

By leveraging CXL to extend the available memory footprint for prompt caching – much like expanding GPU and host DRAM pools—we effectively enlarge the cache capacity itself. This enlarged cache allows the serving system to retain more prompt context closer to the compute, reducing cache misses and smoothing out bursty workloads without risking GPU-side timeouts. 

In practical terms, this approach means handling peak traffic with more cost-effective memory resources, maintaining steady throughput and low latency, and ultimately driving down infrastructure expenses. Whether you’re running an on-premise cluster or a cloud-based AI service, these findings chart a clear path to scaling smarter, and more economically.

# 2. Background and Motivation
## Prompt (Prefix) Caching
Prompt (Prefix) caching is storing recently used prompt key-value pairs in GPU memory to reduce redundant re-computation and accelerate subsequent LLM queries.
![image](https://github.com/user-attachments/assets/309f9871-acfd-43f2-bd6b-e6b4b294520d)

## Prompt (Prefix) Cache Offloading
Self-attention in Transformer-based LLMs computes pairwise interactions among all tokens, so its compute cost grows quadratically as O(n2) with sequence length. Generating KV states is relatively lightweight in GPU compute, but produces a memory footprint that also grows with O(n) as context windows lengthen. Without prompt cache offloading, per-request KV states quickly overwhelm limited GPU memory. While offloading to CPU DRAM can temporarily relieve GPU pressure, long-context requests (e.g., multi-turn conversations) and high concurrency can exhaust even high-end host memory, leading to repeated cache misses, redundant re-computation, and potential timeouts under peak load.

## Cache Time-To Live (TTL) 
OpenAI’s default prompt cache TTL is approximately 5-10 minutes of inactivity, with a typical default of 5 minutes before unused entries expire. Within this TTL window, cached entries must reside entirely within available GPU or host DRAM capacity in order to yield cache hits on subsequent requests. Meanwhile, GPU compute throughput continues to improve at rapid rate—Nvidia GPUs have historically achieved over 1.7 performance growth per year under Huang’s Law—outpacing memory capacity expansions. By contrast, host DRAM sizes in high-performance inference servers have plateaued around 1TB, leaving limited headroom to buffer growing KV cache footprints. As a result, when workload intensity and context lengths increase, cache hit ratios inevitably decline unless additional memory tiers such as CXL are introduced to extend total cache capacity beyond both GPU and DRAM limits.

## CXL-based Memory Expansion
While host DRAM capacity is constrained to finite number of DIMM sockets on a motherboard, CXL memory modules install into standard PCIe slots alongside GPUs and require no extra chipset support. Aggregating multiple CXL modules through PCIe switches creates a memory pool much larger than the host’s DIMM slots permit. CXL.mem ensures cache-coherent access over PCIe, so CPUs and GPUs treat the expanded pool as a local memory, making it ideal for large prompt caches without software changes. By leveraging CXL as a further tier of expandable, coherent memory, serving systems maintain higher cache hit ratios, reduce TTFT, and stabilize throughput when both GPU and DRAM are fully committed.

# 3. Experimental Setup
## Environment
**[Software]**
* vLLM v0.9.1 V1 core
* LMCache v0.3.1.dev45
* CUDA 12.9

**[Hardware]**
* Intel Xeon Gold 6430/ NVIDIA A100 GPU 80GB/ 1TB Host Memory/ CMM-DDR5 96GB/ xFusion
* Intel Xeon Gold 6548Y+/ NVIDIA H100 GPU 80GB/ 1TB Host Memory/ CMM-DDR5 96GB/ SuperMicro

![image](https://github.com/user-attachments/assets/f179e708-86a6-4899-b612-a5521d8ede9f)
In modern servers, the number of PCIe lanes available on the CPU is inherently limited, so CXL memory modules cannot connect directly to the processor and instead attach to a shared PCIe switch (Figure 2). This PCIe switch serves as a hub, linking the CPUs, GPUs, and CXL memory modules together over the same high-speed fabric. On latest platforms such as Dell XE9680 and SuperMicro SYS-821GE-TNHR, you’ll find PCIe switches positioned between the CPU and GPUs; these switches also expose additional ports for NICS, NVMe drives, and, in the near future, CXL memory devices which enable seamless expansion of the system’s coherent memory pool without overloading CPU PCIe resources.

## Model
We use Qwen3-14B in FP16 formatted version.
https://huggingface.co/Qwen/Qwen3-14B 

## Comparisons
To evaluate the effectiveness of prompt caching on CXL memory modules, we conducted experiments across four different memory-ratio and configuration setups. 
1. 80GB of Host DRAM per GPU
2. 80GB of Host DRAM and 80GB of CXL Memory per GPU (Total 160GB per GPU) 
3. w/o prefix caching 
4. 125GB of Host DRAM and 125GB of CXL Memory per GPU (Total 250GB per GPU)

For setups ①, ②, and ③, we compared the average cache hit ratio, average TTFT and the throughput across varying queries per second (QPS) levels. For the ④-th experiment, we mirrored the most common deployment – a server with 1TB of host memory and eight GPUs (125GB of host memory per GPU)—and, since our next-generation CXL memory modules each offer 128GB, we based the test on a ~128GB CXL expansion.

# 4. Evaluation
## Scenario / Benchmark #1
![image](https://github.com/user-attachments/assets/613d195d-e85a-439d-89ea-fe77a38e979d)

