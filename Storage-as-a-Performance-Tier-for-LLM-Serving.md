# 1. Introduction
Welcome to the Storage-backed Prompt Caching wiki!😊 <br />
This wiki explores how prompt caching is changing the performance bottlenecks of Large Language Model (LLM) serving systems and why storage bandwidth is becoming increasingly important. We summarize our findings on Storage-backed prompt caching, discuss practical optimization techniques for approaching memory-class latency, and outline future architectural directions including KVSSD and flash-near-GPU architectures. 

# 2. Executive Summary
**Key Findings**
* Prompt caching shifts the prefill bottleneck from GPU computation to Key-Value (KV) transfer bandwidth.
* Storage bandwidth becomes a critical factor in serving performance as reusable KV working sets grow beyond practical DRAM capacity.
* Exploiting SSD internal and external parallelism enables SSD-backed prompt caching to approach DRAM-class latency.
* Multi-SSD scaling reduces TTFT by 42%, while SSD-aware I/O optimization provides an additional 45% reduction.
* Software optimization alone may not fully close the remaining storage-to-accelerator bandwidth gap.
* Future Systems may benefit from KVSSD, flash-near-GPU architectures, and tighter memory-storage-accelerator co-design.

# 3. Why Prompt Caching Changes the Rules :sparkles:
Prompt caching eliminates redundant prefill computation by reusing previously generated KV states.
Historically, prefill latency has been dominated by GPU computation. As a result, faster GPUs directly translated to lower Time-To-First-Token (TTFT).
Prompt caching fundamentally changes this behavior.
Once reusable KV states are retrieved from memory or storage rather than recomputed, the bottleneck shifts from GPU computation to KV transfer bandwidth. Under high cache-hit conditions, the effectiveness of the storage-to-GPU data path becomes increasingly important.
This observation has important implications for future AI infrastructure.
Improving compute throughput alone may no longer be sufficient for reducing end-to-end serving latency.

Figure. 1 summarizes FP16 compute throughput, memory bandwidth, and device interconnect bandwidth for NVIDIA A100, H100, and GH200 GPUs, and compares TTFT under two prefill scenarios: Recompute and Prompt Cache. During prefill, the model processes the input prompt, generates its KV states, and stores them for reuse when future requests share a prefix. In the Recompute case, no prefix match exists, and the entire KV state is regenerated on the GPU. In contrast, in the Prompt Cache case, we assume a 100% prefix hit, and the KV states are reused from host memory or SSDs instead of being recomputed.

Without prompt caching (Fig. 1a), prefill is compute-bound; the GPU must regenerate all KV states, and TTFT scales with FP16 throughput. Higher FLOPS directly translate to lower latency. With prompt caching (Fig. 1b), the bottleneck shifts from computation to data movement. Instead of recomputing KV states, the system fetches cached KV data over the device-to-GPU interconnect and performs minimal computation. **KV transfer over the device-to-GPU interconnect alone accounts for 34–62% of total TTFT, indicating that cached prefill is primarily interconnect-bound rather than compute-bound.**

Overall, as the prefix hit rate increases, the prefill bottleneck progressively shifts from GPU compute to interconnect bandwidth.** Achieving low TTFT therefore requires maximizing effective interconnect bandwidth utilization and minimizing data transfer overhead.**

<p align="center"><img width="589" height="305" alt="image" src="https://github.com/user-attachments/assets/7dc0062e-f07e-4ac4-9231-09fdab1147c7" />
<div align="center"><em> Figure 1. TTFT comparison across GPUs under non-cached (compute-bound)

and cached (bandwidth-bound) prefill for an input sequence of 4K tokens. </em></div>  
<br />


# 4. Why SSDs Matter
Prompt caching is increasingly used in:
* Multi-turn conversations
* Long-context applications
* Agentic workflows
* Retrieval-Augmented Generation (RAG)

These workloads continuously expand reusable KV working sets.
With practical cache Time-To-Live (TTL) policies, reusable KV data can rapidly exceed available GPU memory and host DRAM capacity. SSDs therefore become an attractive extension tier due to their significantly lower cost and larger capacity. However, existing serving frameworks often treat SSDs as passive storage devices, leaving substantial bandwidth unused. The challenge is no longer whether SSDs can store KV data. **The challenge is whether SSDs can deliver KV data fast enough to behave like memory.**

# 5. Understanding SSD Parallelism

Modern NVMe SSDs employ a multi-level internal parallelism, comprising channel-, die-, and plane-level parallelism, as illustrated in Figure. 2. This internal hierarchy enables SSD controllers to decompose and distribute concurrent I/O requests across parallel units, enabling high aggregate
throughput. However, this parallelism is not automatically realized by applications. **Without I/O patterns that sufficiently activate these parallel units, the delivered throughput can fall far below the available device-to–GPU interconnect bandwidth, significantly increasing TTFT than the ideal case.**

<p align="center"><img width="621" height="250" alt="image" src="https://github.com/user-attachments/assets/7fec23ad-aada-4c81-af49-ac5df433ca52" />
<div align="center"><em> Figure 2. Internal and external SSD parallelism. </em></div>  
<br />

In this work, we systematically analyze both internal and external factors that determine SSD performance for LLM prompt caching. Through extensive empirical evaluation, **we identify parameter configurations that fully exploit device-level parallelism and maximize effective SSD bandwidth, avoiding common under-utilization pitfalls.** By carefully tuning I/O parameters, optimizing file granularity, and leveraging multi-SSD parallelism, **we design an SSD-based prompt cache that approaches the practical device-to-GPU interconnect bandwidth limit—achieving near memory-class TTFT even when KV data reside on SSDs.**

## :pushpin:**Internal Parallelism**

Within a single SSD, throughput depends heavily on:
* I/O request size
* Queue depth
* Multi-threaded request issuance
* File granularity

These factors determine how effectively SSD channels, dies, and planes are utilized.

## :pushpin:**External Parallelism**

Additional throughput can be obtained by scaling across multiple SSDs.
A PCIe Gen5 x16 GPU can consume significantly more bandwidth than a single PCIe x4 SSD can provide.
Multi-SSD configurations therefore become necessary for maximizing storage bandwidth.

# 6. Achieving Memory-Class Latency with SSDs
Using the optimized SSD configuration, we evaluate both synthetic and realistic LLM serving workloads.
All experiments are conducted using SSD-based prompt cache offloading with **LMCache v0.3.1** integrated into the **vLLM v0.9.1** serving stack.
We use the **Qwen3-14B** model on a **single NVIDIA H100 (PCIe) GPU**. The GPU connects via a PCIe Gen5 x16 interface, providing a theoretical peak bandwidth of 64 GB/s per direction. The storage backend consists of NVMe SSDs attached to the same PCIe 5.0 fabric.

## :pushpin:**Microbenchmark Results**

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

Achieving high SSD performance requires configuring I/O parameters to effectively exploit the device’s internal parallelism. **The main factors affecting throughput are I/O request size (Block Size), queue depth (I/O Depth), and the number of issuing threads (Thread).** In Figure. 3, we evaluate each parameter by sweeping them independently and progressively applying the best-performing configuration from left to right. Subsequent columns apply the optimal Block Size, then I/O Depth, and finally the best overall configuration including multi-threading. For the I/O parameters sweeping, we modified the baseline LMCache implementation, whose original single-threaded `POSIX read()` implementation cannot achieve high queue depth or multi-threaded
issuance. We therefore **extended LMCache with the Linux `io_uring` interface**, enabling deeply queued, asynchronous, and multi-threaded I/O that exploits the SSD’s internal parallelism. Results show that **throughput improves substantially with large block sizes (1MB), deeper queues (16), and multiple issuing threads (8). These settings better utilize channel-, die-, and plane-level parallelism within the SSD.**

File size further influences throughput. As shown in Figure. 3, larger files achieve higher bandwidth because requests are more likely to be distributed across multiple internal flash units. To leverage this effect, we increase LMCache’s chunk size, thereby enlarging the effective file size. **Scaling the chunk size from the default 256 to 1K tokens yields an effective file size of approximately 160MB,** further improving effective file I/O bandwidth.

Performance can be further improved by scaling across multiple SSD devices. The NVIDIA H100 (PCIe) GPU in our experiments connects via a PCIe 5.0 x16 interface, while each SSD occupies a PCIe x4 link. As shown in Figure. 4, **attaching our SSDs and interleaving KV data across them achieves the highest aggregate throughput.**

## :pushpin:**ShareGPT Evaluation**

Using realistic multi-turn workloads:
* SSD-backed caching achieves TTFT within 0.97x-1.05x of DRAM.
* Throughput saturation occurs at the same Queries Per Second (QPS) as DRAM.
* Mixed cache-hit workloads preserve the same scalability characteristics as memory-based caching.

<p align="center">
<img width="353" height="230" alt="image" src="https://github.com/user-attachments/assets/2fffcdfc-b544-4129-a2e4-930b7ad0d12a" />
<div align="center"><em> Figure 5. Microbenchmark TTFT evaluation (OPT: All SSD-aware optimizations). </em></div>  
<br />

We report normalized TTFT under a controlled microbenchmark in Figure. 5, where all prefilling tokens are guaranteed cache-hits. We compare DRAM-backed prompt caching against SSD offloading using one to four NVMe SSD devices, and further include an optimized configuration that incorporates all internal and external parallelism techniques identified above.
Using more SSDs directly reduces TTFT by increasing aggregate bandwidth. **Scaling from one to four drives progressively narrows the gap to DRAM as the storage bandwidth approaches the GPU’s PCIe x16 link bandwidth.** However, raw device scaling alone is insufficient. Once the SSD count matches the GPU lane budget (four SSDs x PCIe x4), applying our optimizations including deeper queueing, multi-threaded request issuance, and large file sizes unlocks the full parallelism of the SSD array.

Under this optimized (OPT in Figure. 5) configuration, the effective KV-transfer bandwidth becomes high enough that cached prefill latency approaches the DRAM baseline. Compared with the external-parallelism-only configuration using four SSDs (SSDx4 in Figure. 5), OPT reduces TTFT to 0.55x (an additional 45% decrease), demonstrating that **SSD-based prompt caching can achieve memory-class TTFT when internal and external device parallelism are fully utilized.**

<p align="center">
<img width="362" height="230" alt="image" src="https://github.com/user-attachments/assets/5df22f79-d66d-4c50-a895-1a3d8628a9e6" />
<div align="center"><em> Figure 6. Macrobenchmark TTFT evaluation (ShareGPT). </em></div>  
<br />
 
In Figure. 6, we present the macrobenchmark evaluation using the **ShareGPT dataset**, where we sweep the request rate from 0.1 to 0.5 QPS and compare SSD-backed prompt caching with a host DRAM cache baseline. Across all load levels, SSD caching achieves TTFT within 0.97x to 1.05x of DRAM, confirming that the optimized SSD configuration sustains near-memory latency under realistic multi-turn workloads. As QPS increases, both systems show the same saturation point at which throughput plateaus and request queues begin to accumulate. **The onset of TTFT divergence occurs at identical QPS in both cases, indicating that SSD-based caching preserves the same load-handling characteristics and scalability as the DRAM baseline.**

# 7. SSD Endurance in Real Deployments
Performance alone is not sufficient for practical deployment.
Prompt caching continuously writes KV states to SSDs, making endurance a critical consideration.
we analyze endurance using real multiturn LLM service traces (Qwen-Bailian) to estimate realistic daily write volumes. We then relate these workloads
to the Drive Writes Per Day (DWPD) ratings of SLC, TLC, and QLC SSDs, and derive practical guidelines for selecting and configuring SSDs suitable for endurance-aware prompt caching. Finally, we analyze how over-provisioning (OP) and Zoned Namespace (ZNS) can reduce write amplification, extend device lifetime, and lower the overall cost of prompt cache deployment.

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

The endurance of an SSD is typically specified by its DWPD rating, which indicates how many full-drive writes can be performed per day throughout the warranty period. To ensure that the daily write volume remains within the rated endurance budget, we define the Endurance-Bound Capacity (Cbound) as the minimum SSD capacity required to sustain the expected daily write load under the given DWPD constraint:

<p align="center"><img width="501" height="79" alt="image" src="https://github.com/user-attachments/assets/3e1a79b0-406c-470c-8169-4ab5b6a8809e" />

We illustrate the relationship between daily write volume and the corresponding Cbound in Figure. 7, using enterprise SSD specifications for evaluation. **Assuming one GPU paired with four SSDs and DWPD values of 50, 1, and 0.5 for SLC, TLC, and QLC SSDs,** we evaluate endurance using the Qwen-Bailian workload.** For the Qwen3-14B model, this corresponds to roughly 57.5 TB of daily writes per GPU.** Applying the equation above with four SSDs yields **Cbound values of 0.29 TB, 14.4 TB, and 28.8 TB for SLC, TLC, and QLC SSDs, respectively.**

An SSD’s lifetime endurance is generally expressed as Terabytes Written (TBW), which reflects how much data can be written over its warranted lifespan. TBW is determined by NAND Program/Erase (P/E) cycles, Write Amplification Factor (WAF), and DWPD. Reducing WAF improves both TBW and DWPD by lowering the amount of internal writes. In the following, we examine how over-provisioning (OP) and Zone Namespace (ZNS) can improve SSD endurance and
consequently reduce the required Cbound.

**Over-provisioning (OP)** reserves part of the SSD capacity for internal functions such as Garbage Collection (GC) and wear-leveling. Higher OP improves GC efficiency, reduces WAF, and thereby extends SSD lifetime, which in turn lowers the required Cbound according to equations below. As illustrated in Figure. 7b, for a TLC SSD, increasing OP can effectively raise DWPD from 1 to 3, which lowers the required Cbound from 14.4 TB to 4.8 TB. **In large-scale LLM cache systems, using multiple SSDs with adequate OP is generally more effective than relying on a single large SSD, as it spreads GC load and mitigates thermal and aging variations.**
<p align="center"><img width="463" height="151" alt="image" src="https://github.com/user-attachments/assets/213d069b-018a-4ef5-ba6b-f00ec39f0c8c" />

**Zoned Namespace (ZNS)** enables host-aware data placement to lower WAF and improve SSD endurance. ZNS partitions the logical address space into zones that accept sequential writes, allowing the host to control zone open, close, and reset operations. This drastically reduces internal GC, yielding WAF ≈ 1 and higher DWPD. For example, a 61.4 TB QLC SSD operating in standard NVMe mode exhibits WAF ≈ 2.8, DWPD ≈ 0.58, whereas enabling ZNS lowers WAF to 1 and increases DWPD to 1.64. **As Figure. 7c illustrates, this increase in DWPD reduces Cbound from 28.8 TB to 8.8 TB, indicating that ZNS enables stable operation under the same workload with smaller physical capacity.**

**Consequently, expanding OP space and incorporating ZNS further reduce WAF and improve DWPD for SSD-backed prompt cache offloading**. This approach mitigates the inherent limitations of SSDs and offers superior endurance and scalability at a fraction of memory cost.

# 8. Beyond Software Optimizations
Although SSD optimizations significantly improve TTFT, some limitations remain.
Our evaluation reveals:
* Non-uniform SSD service times
* Queue-depth fluctuations
* Residual storage-side latency variability

**These behaviors persist even after aggressively exploiting SSD internal and external parallelism.**
**The remaining gap suggests that software optimization alone may not fully eliminate storage-to-accelerator inefficiencies.**
Although the proposed SSD-aware optimizations achieve near-memory-class TTFT, **Figure. 8a shows that SSD-backed KV retrieval still exhibits non-uniform per-chunk I/O latency compared to host DRAM retrieval.** While host DRAM retrieval remains relatively consistent, SSD retrieval exhibits service
time fluctuations even under the optimized (OPT) configuration. Figure. 8b further shows the corresponding I/O queue depth over time. We observe an initial queue buildup before the first responses are returned (&#9424;), followed by irregular request completion intervals even for same-sized block requests (&#9425;). These observations suggest that, despite aggressively exploiting SSD internal/external parallelism, **the block-oriented operation and software I/O processing characteristics of current SSD/NVMe stacks can still introduce service time variability.**

<p align="center"><img width="636" height="238" alt="image" src="https://github.com/user-attachments/assets/a727d4e8-b2b9-4d14-adf2-134d4a2d891a" />
<div align="center"><em> Figure 8. I/O latency behavior under optimized SSD retrieval:

(a) per-chunk I/O latency showing non-uniform service times,
<br />
and (b) time-varying I/O queue depth showing initial queue buildup and irregular request completion intervals. </em></div>  
<br />

# 9. Future Directions: From SSD Optimization to Hardware Co-Design
Minimizing the observed variability remains critical for stable and predictable deployment in large-scale AI serving systems, implying additional optimization headroom still exists beyond software-only techniques. Motivated by these findings, **we are exploring tighter hardware/software co-design approaches, including KVSSD-based architectures that expose key-value-aware storage interfaces instead of conventional block interfaces, to further reduce data retrieval overheads and improve service time consistency.**

The next stage of prompt caching infrastructure may require architectural innovation rather than additional software tuning.

Several promising directions emerge:

**1. KVSSD**: Expose KV-aware interfaces rather than conventional block interfaces.

**2. Faster Host Interfaces**: Leverage future interconnects such as PCIe Gen6 and PCIe Gen7.

**3. Flash-Near-GPU architectures**: Reduce data movement overhead by placing flash storage tier closer to accelerators.

**4. Heterogeneous KV cache architectures**: Combine DRAM, CXL-attached memory, and SSD tiers according to workload characteristics.

Despite achieving memory-class TTFT, scalable deployment faces several system-level constraints. First, most servers expose only two PCIe x4 NVMe slots under the GPU-facing PCIe switch, while saturating a a PCIe x16 GPU link requires four SSDs. **Real deployments may therefore remain bandwidth-limited unless future platforms provision more NVMe lanes or adopt denser PCIe switch fabrics.**

Second, architectures such as NVIDIA GH200 offer much higher host-accelerator bandwidth through NVLink-C2C (up to 450GB/s per direction), far exceeding what current PCIe-attached SSDs can deliver. Closing this gap may require faster host interfaces such as PCIe Gen6/Gen7 or redesigned storage tiers that bring flash closer to the GPU. **These implications suggest that while SSDs can already enable near-memory-class prompt caching, fully realizing this potential at scale will depend on co-evolving of GPU interconnects, and storage subsystems.** We also believe future LLM serving systems may adopt heterogeneous KV cache hierarchies incorporating multiple memory/storage tiers. For example, CXL-attached memory may provide advantages for relatively small reusable KV working sets, while SSD-backed tiers remain attractive for large capacity prompt caching. Exploring such heterogeneous architectures together with KVSSD-based approaches remains important future work.

**We believe AI infrastructure will increasingly depend on tighter memory-storage-accelerator co-design, where storage evolves from a passive capacity tier into an active performance tier.**

# 10. References 
[1] I. Gim, G. Chen, S.-s. Lee, N. Sarda, A. Khandelwal, and L. Zhong, “Prompt cache: Modular attention reuse for low-latency inference,” In Proc. of MLSys, 2024.

[2] OpenAI, “Prompt caching in the api,” https://openai.com/index/ api-prompt-caching/.

[3] W. Chen, S. He, H. Qu, R. Zhang, S. Yang, P. Chen, Y. Zheng, B. Huai, and G. Chen, “IMPRESS: An Importance-Informed Multi-Tier prefix KV storage system for large language model inference,” In Proc. of USENIX FAST, 2025.

[4] F. Chen, R. Lee, and X. Zhang, “Essential roles of exploiting internal parallelism of flash memory based solid state drives in high-speed data processing,” In Proc. of IEEE HPCA, 2011.

[5] J. Wang, J. Han, X. Wei, S. Shen, D. Zhang, C. Fang, R. Chen, W. Yu, and H. Chen, “Kvcache cache in the wild: Characterizing and optimizing kvcache cache at a large cloud provider,” In Proc. of USENIX ATC, 2025.