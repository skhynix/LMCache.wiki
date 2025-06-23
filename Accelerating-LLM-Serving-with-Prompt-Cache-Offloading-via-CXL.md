# 1. Introduction
Welcome to the CXL-accelerated LLM serving wiki!😊 <br />
Here, we explore how cutting-edge memory-expansion techniques can dramatically improve the performance and cost-efficiency of large-language-model (LLM) inference services.

In our experiments, we focused on **offloading prompt-related KV cache to Compute Express Link (CXL) memory—a lower-cost, high-capacity resource tier—to alleviate on-GPU and host DRAM memory pressure.** Using two leading open-sourced serving engines, vLLM V1 and LMCache, we demonstrated that integrating CXL memory into the serving stack raises the prompt cache hit ratio significantly. As cache hits climb, we observe a notable reduction in time-to-first-token (TTFT), leading to faster initial responses, and a corresponding improvement in overall throughput.

By leveraging CXL to extend the available memory footprint for prompt caching—much like expanding GPU and host DRAM pools—we effectively enlarge the cache capacity itself. This enlarged cache allows the serving system to retain more prompt context closer to the compute, reducing cache misses and smoothing out bursty workloads without risking GPU-side timeouts. 

In practical terms, **this approach means handling peak traffic with more cost-effective memory resources, maintaining steady throughput and low latency, and ultimately driving down infrastructure expenses.** Whether you're running an on-premise cluster or a cloud-based AI service, these findings chart a clear path to scaling smarter, and more economically.

# 2. Background and Motivation
## Prompt (Prefix) Caching
Prompt (Prefix) caching is storing recently used prompt key-value pairs in GPU memory to reduce redundant re-computation and accelerate subsequent LLM queries.
<p align="center"><img src="https://github.com/user-attachments/assets/b6efee21-0495-4dc5-836f-3aa55b41700f", width="800"></p>
<div align="center"><em> Figure 1. Prompt Caching Example </em></div>  
<br />

## Prompt (Prefix) Cache Offloading
Self-attention in Transformer-based LLMs computes pairwise interactions among all tokens, so its compute cost grows quadratically as O(n<sup>2</sup>) with sequence length. Generating KV states is relatively lightweight in GPU compute, but produces a memory footprint that also grows with O(n) as context windows lengthen. Without prompt cache offloading, per-request KV states quickly overwhelm limited GPU memory. While offloading to CPU DRAM can temporarily relieve GPU pressure, long-context requests (e.g., multi-turn conversations) and high concurrency can exhaust even high-end host memory, leading to repeated cache misses, redundant re-computation, and potential timeouts under peak load.

## Cache Time-To Live (TTL) 
OpenAI's default prompt cache TTL is approximately 5-10 minutes of inactivity, with a typical default of 5 minutes before unused entries expire. Within this TTL window, cached entries must reside entirely within available GPU or host DRAM capacity in order to yield cache hits on subsequent requests. 

Meanwhile, GPU compute throughput continues to improve at rapid rate—NVIDIA GPUs have historically achieved over 1.7 performance growth per year under Huang's Law—outpacing memory capacity expansions. By contrast, host DRAM sizes in high-performance inference servers have plateaued around 1TB, leaving limited headroom to buffer growing KV cache footprints. As a result, when workload intensity and context lengths increase, cache hit ratios inevitably decline unless additional memory tiers such as CXL are introduced to extend total cache capacity beyond both GPU and host DRAM limits.

## CXL-based Memory Expansion
While host DRAM capacity is constrained to finite number of DIMM sockets on a motherboard, CXL memory modules install into standard PCIe slots alongside GPUs and require no extra chipset support. Aggregating multiple CXL modules through PCIe switches creates a memory pool much larger than the host's DIMM slots permit. CXL.mem ensures cache-coherent access over PCIe, so CPUs and GPUs treat the expanded pool as a local memory, making it ideal for large prompt caches without software changes.

By leveraging CXL as a further tier of expandable, coherent memory, serving systems maintain higher cache hit ratios, reduce TTFT, and stabilize throughput when both GPU and host DRAM are fully committed. **SK hynix's CXL 2.0-based CMM-DDR5** lineup includes a 96GB module that has completed customer validation, a 128GB variant now undergoing validation, and a 256GB CXL 2.0 DRAM module currently in active development.

<p align="center"><img src="https://github.com/user-attachments/assets/5cb5b5f2-b3e1-48ee-836c-7cab300d91ba" width="400"></p>
<div align="center"><em> Figure 2. SK hynix CMM-DDR5 </em></div>  
<br />

# 3. Experimental Setup 🔍 
## Environment
**[Software]**
* vLLM v0.9.1 V1 core
* LMCache v0.3.1.dev45
* CUDA 12.9

**[Hardware]**
* Intel Xeon Gold 6430/ NVIDIA A100 GPU 80GB/ 1TB Host Memory/ SK hynix CMM-DDR5 96GB/ xFusion
* Intel Xeon Gold 6548Y+/ NVIDIA H100 GPU 80GB/ 1TB Host Memory/ SK hynix CMM-DDR5 96GB/ SuperMicro

<p align="center"><img src="https://github.com/user-attachments/assets/66204c72-5703-499d-b398-428138963460", width="1000"></p>
<div align="center"> <em> Figure 3. CXL-accelerated LLM Serving Architecture </em> </div>  
<br />
In modern servers, the number of PCIe lanes available on the CPU is inherently limited, so in our setup, CXL memory modules are attached to a shared PCIe switch instead of being directly connected to the processor (<u>Figure 3</u>).
This PCIe switch serves as a hub, linking the CPUs, GPUs, and CXL memory modules together over the same high-speed fabric. On latest platforms such as Dell XE9680 and SuperMicro SYS-821GE-TNHR, you'll find PCIe switches positioned between the CPU and GPUs; these switches also expose additional ports for NICS, NVMe drives, and in the near future, CXL memory devices which enable seamless expansion of the system's coherent memory pool without overloading CPU PCIe resources.

## Model
We use Qwen3-14B in FP16 formatted version.\
🔗 https://huggingface.co/Qwen/Qwen3-14B 

## Comparisons
To evaluate the effectiveness of prompt caching on CXL memory modules, we conducted experiments across four different memory-ratio and configuration setups. 
1. 80GB of Host DRAM per GPU
2. 80GB of Host DRAM and 80GB of CXL memory per GPU (Total 160GB per GPU) 
3. w/o prefix caching
4. 125GB of Host DRAM per GPU
5. 125GB of Host DRAM and 125GB of CXL memory per GPU (Total 250GB per GPU)

For setups 1, 2, and 3, we compared the average cache hit ratio, average TTFT and the throughput across varying queries per second (QPS) levels. For the 4th experiment, we mirrored the most common deployment—a server with 1TB of host memory and 8 GPUs (125GB of host memory per GPU)—and since our next-generation CXL memory modules each offer 128GB, we based the test on a ~128GB CXL expansion.

# 4. Evaluation
## ✅ Scenario / Benchmark #1 - Typical Chatbot (Multi-turn Conversations) 

<u>Figure 4</u> illustrates the multi-turn conversation workload used in the experiment. Drawing on OpenAI's and Anthropic's prompt-cache TTL guidelines, we set the interval between turns in each conversations to 300 seconds. Additionally, we specified 600 concurrent users (conversations). 

For performance evaluation, we simulate real-world chat scenarios by replaying multi-turn conversations drawn from ShareGPT dataset. After filtering out traces that began with the GPT's prior response, those containing consecutive questions before receiving a GPT response, or any instance in which a question or response exceeded the Qwen3-14B's maximum sequence length, we narrowed the original 90,000+ ShareGPT traces down to 60,000+ for our evaluation. These retained multi-turn conversations that average 3.42 turns each and span roughly 513 tokens per turn.

<p align="center"><img src="https://github.com/user-attachments/assets/613d195d-e85a-439d-89ea-fe77a38e979d"></p>
<div align="center"> <em> Figure 4. Scenario #1. Multi-turn Conversations </em> </div>  

### **Results**
<u>Figure 5</u> compares the per-request TTFT between 80GB host DRAM-only configuration and the 160GB host+CXL configuration. As shown in <u>Figure 6</u>, offloading prompt cache to both host DRAM and CXL memory **boosted the cache hit rate by 31.2x and cut average TTFT by 32.9%** compared to host DRAM-only offloading.

<p align="center"><img src="https://github.com/user-attachments/assets/145039f8-d3c0-41b7-a94d-97c05ebe358b"></p>
<div align="center"> <em> Figure 5. TTFT Comparison: host 80GB vs. host+CXL 160GB </em> </div>  
<br />

<p align="center"><img src="https://github.com/user-attachments/assets/a91e73d5-e48c-45db-8b60-27de68fe28c4", width="900"></p>
<div align="center"> <em> Figure 6. (a) Cache Hit Rate, (b) Average TTFT </em> </div>  
<br />

<u>Figure 7 and 8</u> show results under a 125GB host memory per GPU configuration, comparing the 125GB host-only setup to a host+CXL setup with 250GB of total memory per GPU. Building on the experimental setup described above—in a typical server deployment with 125GB of host memory per GPU—we found that, compared to host-only offloading, using both host and CXL for prompt cache offloading delivered a **4.1x increase in cache hit rate, and a 27% reduction in average TTFT**. Although increasing host memory from 80GB to 125GB did enhance cache hit rates and lower TTFT, the performance improvement delivered by CXL-driven memory expansion remained substantial.

<p align="center"><img src="https://github.com/user-attachments/assets/2c542d6a-ef81-49c1-98e5-a7e126657959"></p>
<div align="center"> <em> Figure 7. TTFT Comparison: host 125GB vs. host+CXL 250GB </em> </div>  
<br />

<p align="center"><img src="https://github.com/user-attachments/assets/35833897-555d-4425-b6f7-42a5808d0bad", width="900"></p>
<div align="center"> <em> Figure 8. (a) Cache Hit Rate, (b) Average TTFT </em> </div>  
<br />

## ✅ Scenario / Benchmark #2 - Agent-type Chatbot
OpenAI enables prompt caching only when the accumulated token count reaches at least 1,000, and as LLM services evolve into multi-agent architectures, sequence lengths continue to grow. In light of these LLM service trends, we developed a micro benchmark based on a multi-agent chatbot and incorporated it into our experiments. Additionally, with emerging code agents and long-document QA agents pushing context windows to 128K tokens (even up to 1M tokens in recent models), prompt lengths are expected to expand dramatically. 

Leveraging LMCache's multi-round QA benchmark as a foundation, we set the shared system prompt and each user's history prompt to 1K and 2K respectively. We then curated the ShareGPT dataset to include only multi-turn conversations with five or more turns for the final workload. <u>Figure 9</u> represents the case when QPS is 0.6 and the number of users is 160. Under this configuration, the TTL is approximately 266 seconds.

<p align="center"><img src="https://github.com/user-attachments/assets/fe208130-8a1e-464a-9077-ef8839533cdd"></p>
<div align="center"> <em> Figure 9. Scenario #2. Agent-type Chatbot </em> </div>  

### **Results**

<u>Figure 10</u> compares the per-request TTFT between 80GB host DRAM-only configuration and the 160GB host+CXL configuration. As shown in <u>Figure 11</u>, offloading prompt cache to both host DRAM and CXL memory **boosted the cache hit rate by 1.5x and cut average TTFT by 25.3%** compared to host DRAM-only offloading. We also evaluated a no-prompt-caching scenario; in that case, using 160GB of combined host+CXL memory reduced average TTFT by 77% compared to having prompt caching disabled.

<p align="center"><img src="https://github.com/user-attachments/assets/5541a32b-895c-4806-9913-0764e75bc4c9"></p>
<div align="center"> <em> Figure 10. TTFT Comparison: host 80GB vs. host+CXL 160GB vs. w/o prompt caching </em> </div>  
<br />

<p align="center"><img src="https://github.com/user-attachments/assets/1bf97748-9386-431e-a87a-d6e5029ba630", width="900"></p>
<div align="center"> <em> Figure 11. (a) Cache Hit Rate, (b) Average TTFT (160 users, 5 rounds each) </em> </div>  
<br />

<u>Figure 12 and 13</u> show results under a 125GB host memory per GPU configuration, comparing the 125GB host-only setup to a host+CXL setup with 250GB of total memory per GPU. For this experiment, we doubled the number of users from 160 to 320 relative to the previous setup. Building on the experimental setup described above—in a typical server deployment with 125GB of host memory per GPU—we found that, compared to host-only offloading, using both host and CXL for prompt cache offloading delivered a **2.2x increase in cache hit rate, and a 46% reduction in average TTFT. Moreover, relative to a no-prompt-caching baseline, the host+CXL configuration reduced TTFT by 58%.**

<p align="center"><img src="https://github.com/user-attachments/assets/d2db7551-a555-4ff4-8d85-e422dc0b3b3f">
<div align="center"> <em> Figure 12. TTFT Comparison: host 125GB vs. host+CXL 250GB </em> </div>  
<br />

<p align="center"><img src="https://github.com/user-attachments/assets/d783f6f8-55a8-40ee-af8c-fe1a13e1ba27", width="900"></p>
<div align="center"> <em> Figure 13. (a) Cache Hit Rate, (b) Average TTFT (320 users, 5 rounds each) </em> </div>  
<br />

<u>Figure 14</u> compares the TTFT over 30-minute run of user requests at various QPS levels, contrasting an 80GB host-only configuration with a 160GB host+CXL memory setup. In every scenario, once roughly 200 requests have been launched, all users complete their initial turn, triggering prompt cache hits and a temporary drop in TTFT. However, as request continue to queue, the system becomes bound by GPU processing throughput, causing TTFT to diverge upward. Notably, at 1.6 QPS, the curve for the host+CXL configuration diverges far more slowly—demonstrating that the added CXL-backed cache capacity not only **raises service throughput under load** but also **leverages a lower-cost resource tier to prevent GPU timeouts during peak traffic, thereby enhancing overall LLM service system reliability.**  

<p align="center"><img src="https://github.com/user-attachments/assets/45b4688c-2ad9-41b0-a907-8e839789c7b3"></p>
<div align="center"> <em> Figure 14. TTFT Comparison across varying QPS levels : host 80GB vs. host+CXL 160GB </em> </div>  
<br />

<u>Figure 15</u> compares throughput (output tokens/sec, higher the better) and TPOT (ms/token, lower the better) at various QPS levels for an 80GB host-only configuration versus a 160GB host+CXL setup. Under host+CXL, throughput continues to climb as QPS rises, whereas with only 80GB of host memory, throughput plateaus once QPS exceeds 1.6, causing TPOT to increase in tandem. Although the host+CXL curve will eventually exhibit similar saturation at higher QPS, its breakpoint occurs at a significantly higher request rate than host-only setup. **This makes CXL-backed cache an attractive option for LLM service deployments that demand scalable, low-latency performance under growing load.**

<p align="center"><img src="https://github.com/user-attachments/assets/aca837da-3b4d-4978-a217-8313d3f7b57e", width="800"></p>
<div align="center"> <em> Figure 15. Throughput (tokens/sec) vs. Average TPOT (ms/token) </em> </div>  
<br />

<u>Figure 16</u> shows TTFT and cache hit rate at the same time. In this benchmark, every query includes a combined system + user prompt before the actual conversation. The system prompt is 1K tokens and identical across all requestsso there is a single, shared prompt cache entry. On the other hand, the user prompt is 2K tokens and unique to each query, resulting in a separate prompt cache entry per user request.

<p align="center"><img src="https://github.com/user-attachments/assets/a23751a3-e299-4123-ae86-35a708400255", width="1000"></p>
<div align="center"> <em> Figure 16. Average TTFT and Cache Hit Rate </em> </div>  
<br />

After initial turn, cache hits occur on the combined system+user prompt. As QPS increases, the working set grows and consumes more memory. At 1.6 QPS with 80GB of host memory, the accumulated working set exceeds available capacity after roughly 200 requests, causing cache hits to decline and TTFT to spike. In contrast, with 160GB of host + CXL memory, the working set does not exceed capacity. Consequently, expanding memory capacity sustains prompt-cache benefits across more requests and boosts overall system throughput. 

# 5. To-be updated
* NVIDIA recently released Dynamo inference framework, which includes support for prompt cache offloading. In this documentation, we utilize vLLM as the serving system and LMCache for prompt caching. An evaluation using Dynamo is currently in progress and the the results will be shared in a future update <em>(~ Mid August)</em>.

* DeepSeek supports prompt caching by leveraging a storage-based system, where the KV data for prompt cache is offloaded to the storage. In prior studies like <em>FlashGen</em>, although KV data resides on storage, host memory serves as an effective hot cache. As demonstrated in Figure 15 of the <em>FlashGen</em>, increasing memory capacity leads to higher cache hit rates. As a third scenario, we consider a hybrid configuration in which both host memory and storage are utilized for prompt caching. This setup aims to evaluate the impact of memory capacity on overall caching performance <em>(~ End of July)</em>.

* We are currently conducting experiments on the NVIDIA H100, the result of which will be updated soon. The NVIDIA H200 is being set up <em>(~ End of July)</em>, with plans to deploy the NVIDIA B200 next year. All of the evaluation results will be continuously updated on this wiki page. 

* Experiments on 64K, 128K long context workloads targeting code agents and long-document QA agents <em>(~ Mid August)</em>.

# 6. Reference
* vLLM: https://docs.vllm.ai/en/latest/ 
* LMCache: https://docs.lmcache.ai/ 
* NVIDIA Dynamo: https://docs.nvidia.com/dynamo/index.html 
* CXL: https://computeexpresslink.org/ 
* SK hynix CXL Expander: https://news.skhynix.com/sk-hynix-develops-ddr5-dram-cxltm-memory-to-expand-the-cxl-memory-ecosystem/
* ShareGPT dataset: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
* Qwen3-14B model: https://huggingface.co/Qwen/Qwen3-14B/tree/main
* FlaghGen: Jinwoo Jeong and Jeongseob Ahn. "Accelerating LLM Serving for Multi-turn Dialogues with Efficient Resource Management." In Proc. of ACM ASPLOS. 2025.
* Liu, Aixin, et al. "Deepseek-v3 technical report." arXiv preprint arXiv:2412.19437. 2024.
