# 1. Introduction
Welcome to the Storage-backed Prompt Caching wiki!😊 <br />
This wiki explores how prompt caching is changing the performance bottlenecks of Large Language Model (LLM) serving systems and why storage bandwidth is becoming increasingly important. We summarize our findings on Storage-backed prompt caching, discuss practical optimization techniques for approaching memory-class latency, and outline future architectural directions including KVSSD and flash-near-GPU architectures. 

# 2. Executive Summary
**Key Findings**
* Prompt caching shifts the prefill bottleneck from GPU computation to Key-Value (KV) transfer bandwidth
* Storage bandwidth becomes a critical factor in serving performance as reusable KV working sets grow beyond practical DRAM capacity.
* Exploiting SSD internal and external parallelism enables SSD-backed prompt caching to approach DRAM-class latency.
* Multi-SSD scaling reduces TTFT by 42%, while SSD-aware I/O optimization provides an additional 45% reduction.
* Software optimization alone may not fully close the remaining storage-to-accelerator bandwidth gap.
* Future Systems may benefit from KVSSD, flash-near-GPU architectures, and tighter memory-storage-accelerator co-design.

# 3. Why Prompt Caching Changes the Rules
Prompt caching eliminates redundant prefill computation by reusing previously generated KV states.
Historically, prefill latency has been dominated by GPU computation. As a result, faster GPUs directly translated to lower Time-To-First-Token (TTFT).
Prompt caching fundamentally changes this behavior.
Once reusable KV states are retrieved from memory or storage rather than recomputed, the bottleneck shifts from GPU computation to KV transfer bandwidth. Under high cache-hit conditions, the effectiveness of the storage-to-GPU data path becomes increasingly important.
This observation has important implications for future AI infrastructure.
Improving compute throughput alone may no longer be sufficient for reducing end-to-end serving latency.

Figure. 1 summarizes FP16 compute throughput, memory bandwidth, and device interconnect bandwidth for NVIDIA A100, H100, and GH200 GPUs, and compares TTFT under two prefill scenarios: Recompute and Prompt Cache. During prefill, the model processes the input prompt, generates its KV states, and stores them for reuse when future requests share a prefix. In the Recompute case, no prefix match exists, and the entire KV state is regenerated on the GPU. In contrast, in the Prompt Cache case, we assume a 100% prefix hit, and the KV states are reused from host memory or SSDs instead of being recomputed.

Without prompt caching (Fig. 1a), prefill is compute-bound; the GPU must regenerate all KV states, and TTFT scales with FP16 throughput. Higher FLOPS directly translate to lower latency. With prompt caching (Fig. 1b), the bottleneck shifts from computation to data movement. Instead of recomputing KV states, the system fetches cached KV data over the device-to-GPU interconnect and performs minimal computation. **KV transfer over the device-to-GPU interconnect alone accounts for 34–62% of total TTFT, indicating that cached prefill is primarily interconnect-bound rather than compute-bound.**

Overall, as the prefix hit rate increases, the prefill bottleneck progressively shifts from GPU compute to interconnect bandwidth. Achieving low TTFT therefore requires maximizing effective interconnect bandwidth utilization and minimizing data transfer overhead.

<p align="center"><img width="589" height="305" alt="image" src="https://github.com/user-attachments/assets/7dc0062e-f07e-4ac4-9231-09fdab1147c7" />
<div align="center"><em> Figure 1. TTFT comparison across GPUs under non-cached (compute-bound) and cached (bandwidth-bound) prefill for an input sequence of 4K tokens. </em></div>  
<br />


# 4. Why SSDs Matter
Prompt caching is increasingly used in:
* Multi-turn conversations
* Long-context applications
* Agentic workflows
* Retrieval-Augmented Generation (RAG)

These workloads continuously expand reusable KV working sets.
With practical cache Time-To-Live (TTL) policies, reusable KV data can rapidly exceed available GPU memory and host DRAM capacity. SSDs therefore become an attractive extension tier due to  their significantly lower cost and larger capacity. However, existing serving frameworks often treat SSDs as passive storage devices, leaving substantial bandwidth unused. The challenge is no longer whether SSDs can store KV data. The challenge is whether SSDs can deliver KV data fast enough to behave like memory.

# 5. Understanding SSD Parallelism

Modern NVMe SSDs employ a multi-level internal parallelism, comprising channel-, die-, and plane-level parallelism, as illustrated in Figure. 2. This internal hierarchy enables SSD controllers to decompose and distribute concurrent I/O requests across parallel units, enabling high aggregate
throughput. However, this parallelism is not automatically realized by applications. **Without I/O patterns that sufficiently activate these parallel units, the delivered throughput can fall far below the available device-to–GPU interconnect bandwidth, significantly increasing TTFT than the ideal case.**

<p align="center"><img width="621" height="250" alt="image" src="https://github.com/user-attachments/assets/7fec23ad-aada-4c81-af49-ac5df433ca52" />
<div align="center"><em> Figure 2. Internal and external SSD parallelism. </em></div>  
<br />

In this work, we systematically analyze both internal and external factors that determine SSD performance for LLM prompt caching. Through extensive empirical evaluation, we identify parameter configurations that fully exploit device-level parallelism and maximize effective SSD bandwidth, avoiding common under-utilization pitfalls. By carefully tuning I/O parameters, optimizing file granularity, and leveraging multi-SSD parallelism, we design an SSD-based prompt cache that approaches the practical device-to-GPU interconnect bandwidth limit—achieving near memory-class TTFT even when KV data reside on SSDs.

**Internal Parallelism**

Within a single SSD, throughput depends heavily on:
* I/O request size
* Queue depth
* Multi-threaded request issuance
* File granularity

These factors determine how effectively SSD channels, dies, and planes are utilized.

**External Parallelism**

Additional throughput can be obtained by scaling across multiple SSDs.
A PCIe Gen5 x16 GPU can consume significantly more bandwidth than a single PCIe x4 SSD can provide.
Multi-SSD configurations therefore become necessary for maximizing storage bandwidth.

# 6. Achieving Memory-Class Latency with SSDs
Using the optimized SSD configuration, we evaluate both synthetic and realistic LLM serving workloads.
All experiments are conducted using SSD-based prompt cache offloading with **LMCache v0.3.1** integrated into the **vLLM v0.9.1** serving stack.
We use the **Qwen3-14B** model on a **single NVIDIA H100 (PCIe) GPU**. The GPU connects via a PCIe Gen5 x16 interface, providing a theoretical peak bandwidth of 64 GB/s per direction. The storage backend consists of NVMe SSDs attached to the same PCIe 5.0 fabric.

**Microbenchmark Results**

Under 100% cache-hit conditions:
* SSDx4 reduces TTFT by 42% compared with SSDx1. 
* Additional SSD I/O optimizations provide a further 45% reduction.
* Optimized SSD-backed prompt caching closely approaches DRAM-backed prompt caching.

<p align="center">
<img width="343" height="235" alt="image" src="https://github.com/user-attachments/assets/18cf7f6e-dec0-4e07-b7fa-686ca98dae9e" />
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<img width="244" height="231" alt="image" src="https://github.com/user-attachments/assets/b6677cf3-e86e-476a-a8dd-4a05df720355" />
</p>

<p align="center">
<em>
Figure 3. Key factors affecting SSD internal parallelism.
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
Figure 4. Increasing parallelism across multiple SSDs.
</em>
</p>
<br /> 

**ShareGPT Evaluation**

Using realistic multi-turn workloads:
* SSD-backed caching achieves TTFT within 0.97x-1.05x of DRAM.
* Throughput saturation occurs at the same Queries Per Second (QPS) as DRAM.
* Mixed cache-hit workloads preserve the same scalability characteristics as memory-based caching.

<p align="center">
<img width="353" height="230" alt="image" src="https://github.com/user-attachments/assets/2fffcdfc-b544-4129-a2e4-930b7ad0d12a" />
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<img width="362" height="230" alt="image" src="https://github.com/user-attachments/assets/5df22f79-d66d-4c50-a895-1a3d8628a9e6" />
</p>

<p align="center">
<em>
Figure 5. Microbenchmark TTFT evaluation (OPT: All SSD-aware optimizations)
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
Figure 6. Macrobenchmark TTFT evaluation (ShareGPT)
</em>
</p>
<br /> 


# 7. SSD Endurance in Real Deployments
Performance alone is not sufficient for practical deployment.
Prompt caching continuously writes KV states to SSDs, making endurance a critical consideration.
We analyze:
* Daily write volume
* Drive Writes Per Day (DWPD) requirements
* Endurance-bound capacity
* Over-Provisioning (OP)
* Zoned Namespace (ZNS)

Our analysis shows that endurance-aware SSD sizing can support practical LLM serving workloads while maintaining sustainable SSD lifetime characteristics.

<p align="center"><img width="608" height="245" alt="image" src="https://github.com/user-attachments/assets/761e99c4-eb17-4a94-972f-74f1ee6e49ad" />
<div align="center"><em> Figure 7. Minimum SSD capacity required to satisfy endurance constraints as a function of daily write volume (in purple).

The pink lines in (b) and (c) show the reduced Cbound achieved by OP and ZNS, respectively. </em></div>  
<br />

# 8. Beyond Software Optimizations
Although SSD optimizations significantly improve TTFT, some limitations remain.
Our evaluation reveals:
* Non-uniform SSD service times
* Queue-depth fluctuations
* Residual storage-side latency variability

These behaviors persist even after aggressively exploiting SSD internal and external parallelism.
The remaining gap suggests that software optimization alone may not fully eliminate storage-to-accelerator inefficiencies.

<p align="center"><img width="636" height="238" alt="image" src="https://github.com/user-attachments/assets/a727d4e8-b2b9-4d14-adf2-134d4a2d891a" />
<div align="center"><em> Figure 8. I/O latency behavior under optimized SSD retrieval:

(a) per-chunk I/O latency showing non-uniform service times, and (b) time-varying I/O queue depth showing initial queue buildup and irregular request completion intervals. </em></div>  
<br />

# 9. Future Directions: From SSD Optimization to Hardware Co-Design
The next stage of prompt caching infrastructure may require architectural innovation rather than additional software tuning.

Several promising directions emerge:

**KVSSD**

Expose KV-aware interfaces rather than conventional block interfaces.

**Faster Host Interfaces**

Leverage future interconnects such as PCIe Gen6 and PCIe Gen7.

**Flash-Near-GPU architectures**

Reduce data movement overhead by placing flash storage tier closer to acclerators.

**Heterogeneous KV cache architectures**

Combine DRAM, CXL-attached memory, and SSD tiers according to workload characteristics.

We believe AI infrastructure will increasingly depend on tighter memory-storage-accelerator co-design, where storage evolves from a passive capacity tier into an active performance tier.
# 10. References 