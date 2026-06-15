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

# 4. Why SSDs Matter
Prompt caching is increasingly used in:
* Multi-turn conversations
* Long-context applications
* Agentic workflows
* Retrieval-Augmented Generation (RAG)

These workloads continuously expand reusable KV working sets.
With practical cache Time-To-Live (TTL) policies, reusable KV data can rapidly exceed available GPU memory and host DRAM capacity. SSDs therefore become an attractive extension tier due to  their significantly lower cost and larger capacity. However, existing serving frameworks often treat SSDs as passive storage devices, leaving substantial bandwidth unused. The challenge is no longer whether SSDs can store KV data. The challenge is whether SSDs can deliver KV data fast enough to behave like memory.

# 5. Understanding SSD Parallelism
Modern NVMe SSDs expose substantial parallelism.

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
**Microbenchmark Results**
Under 100% cache-hit conditions:
* SSDx4 reduces TTFT by 42% compared with SSDx1. 
* Additional SSD I/O optimizations provide a further 45% reduction.
* Optimized SSD-backed prompt caching closely approaches DRAM-backed prompt caching. 

**ShareGPT Evaluation**
Using realistic multi-turn workloads:
* SSD-backed caching achieves TTFT within 0.97x-1.05x of DRAM.
* Throughput saturation occurs at the same Queries Per Second (QPS) as DRAM.
* Mixed cache-hit workloads preserve the same scalability characteristics as memory-based caching.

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

# 8. Beyond Software Optimizations
Although SSD optimizations significantly improve TTFT, some limitations remain.
Our evaluation reveals:
* Non-uniform SSD service times
* Queue-depth fluctuations
* Residual storage-side latency variability

These behaviors persist even after aggressively exploiting SSD internal and external parallelism.
The remaining gap suggests that software optimization alone may not fully eliminate storage-to-accelerator inefficiencies.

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