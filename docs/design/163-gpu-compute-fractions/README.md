<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU compute fractions design

**Draft for Alpha review** · [Design #163](https://github.com/kai-scheduler/gpu-fractioning/issues/163) · [Feature #157](https://github.com/kai-scheduler/gpu-fractioning/issues/157) · [MPS integration #201](https://github.com/kai-scheduler/gpu-fractioning/issues/201) · [KAI proposal #2519 at b4078df](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#gpu-fractioning-contract)

<!-- toc -->
- [Summary](#summary)
- [Motivation](#motivation)
  - [Goals](#goals)
  - [Non-Goals](#non-goals)
- [Proposal](#proposal)
  - [Limitations, Risks, and Mitigations](#limitations-risks-and-mitigations)
- [Design Details](#design-details)
  - [API](#api)
    - [Pod request and binding](#pod-request-and-binding)
    - [Compute units and parsing](#compute-units-and-parsing)
    - [Node status and capacity](#node-status-and-capacity)
      - [Candidate ComputeReady reasons](#candidate-computeready-reasons)
    - [Allocation example](#allocation-example)
    - [Nodes with different chunk counts](#nodes-with-different-chunk-counts)
    - [Metric name override](#metric-name-override)
  - [Capability discovery](#capability-discovery)
  - [Container creation and MPS object ownership](#container-creation-and-mps-object-ownership)
  - [MPS enforcement](#mps-enforcement)
    - [SM sharing](#sm-sharing)
      - [SM partition selection](#sm-partition-selection)
    - [Weighted time-slicing](#weighted-time-slicing)
  - [Failure behavior and recovery](#failure-behavior-and-recovery)
  - [Security](#security)
  - [Configuration](#configuration)
  - [Monitoring](#monitoring)
  - [Test Plan](#test-plan)
    - [Hardware validation](#hardware-validation)
  - [Graduation Criteria](#graduation-criteria)
- [Alternatives](#alternatives)
- [Appendix](#appendix)
  - [Open integration questions](#open-integration-questions)
  - [Implementation issues to open](#implementation-issues-to-open)
<!-- /toc -->

## Summary

Workloads can request GPU memory and select a sharing mode today. This proposal adds per-GPU compute requests for streaming multiprocessor (SM) chunks or weighted time slices.
KAI accounts for requests. Each `mpsd` Pod publishes readiness and capacity on its own Node and enforces assignments through NVIDIA Multi-Process Service (MPS).
Each Node advertises the [smallest reservable SM chunk count](#nodes-with-different-chunk-counts) among its assignable GPUs. That value applies to every GPU on that Node. A [separate MPS server](#sm-sharing) handles memory-only clients without reserving SM chunks. Sharing a GPU across servers requires agreement on the scheduling guarantee.
`metricsd` exposes [allocated compute per GPU](#monitoring) as `gpu_fractioning_gpu_compute_allocated_portion` with a [configurable name](#metric-name-override).

## Motivation

[Memory caps and socket selection](../../../fractioning-manager/fractiond/internal/plugin.go#L486) alone cannot reserve SMs for inference or give training a longer turn.

### Goals

Preserve memory limits in both modes, verify assignments before startup and report reservations separately from utilization. Mixed placement can change the compute available to memory-only workloads.

### Non-Goals

Alpha excludes compute quota and fair share, live resizing, unequal requests across GPUs, AMD and Multi-Instance GPU (MIG) compute fractions, and Dynamic Resource Allocation.

## Proposal

| Owner | Responsibility |
|---|---|
| KAI admission | Validate the single fractional container in `NvFractions` mode, derive `shareable` and freeze compute keys at Pod creation. |
| KAI scheduler and binder | Track requests and releases per GPU. Bind only when memory, mode and compute fit. |
| Operator | Deploy daemons, coordinate upgrades and clean up after removal. |
| `fractiond` | Verify container assignments and request allocation or release as containers start and stop. |
| `mpsd` | Check local health and publish Node conditions and the chunk count. Manage MPS partitions, namespaces and weighted servers, including recovery after restarts. |
| `metricsd` | Export the allocated compute fraction per shared GPU under a configurable metric name. |

### Limitations, Risks, and Mitigations

Node status can be stale after a crash. A client using a missing server’s pipe directory can start without MPS enforcement. Require [local verification](#failure-behavior-and-recovery) on every compute start and restart.
Qualify both modes on [real hardware](#hardware-validation) before enabling Alpha.

## Design Details

### API

Reuse Pod annotations and the built-in Node. No new CRD, scheduler RPC or BindRequest field.

#### Pod request and binding

Keep the existing memory keys and mode. Add `gpu-compute.request` and, for SM sharing, an optional `gpu-compute.limit`.

```yaml
metadata:
  annotations:
    nvidia.com/container.worker.gpu-memory.request: "8Gi"
    nvidia.com/container.worker.gpu-memory.limit: "16Gi"
    nvidia.com/container.worker.gpu-compute.mode: sm-sharing
    nvidia.com/container.worker.gpu-compute.request: "2"
    nvidia.com/container.worker.gpu-compute.limit: "4"
```

KAI’s admission webhook adds `nvidia.com/container.worker.gpu-compute.shareable: "true"` because the limit exceeds the request.
KAI knows the assignment after scheduling. It is stable only within that session. The [NvFractions plugin](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/pkg/binder/plugins/nvfractions/nv_fractions.go#L44-L87) prepares `nvidia.com/container.worker.gpus.devices` and translates legacy `gpu-fraction` or `gpu-memory` into a memory request. The [binder patches the Pod before requesting binding](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/pkg/binder/binding/binder.go#L84-L111). The annotation alone cannot confirm placement.
Apply identical requests to each GPU selected via `gpu-fraction-num-devices`.

#### Compute units and parsing

Parse `gpu-compute.mode` **before** the numbers. Only absence defaults to `time-slicing`.
KAI and [fractiond's parser](../../../fractioning-manager/fractiond/internal/annotations/annotations.go) must agree on these cases.

| Mode | `request` per GPU | `limit` | KAI sets `shareable` | MPS settings |
|---|---|---|---|---|
| `sm-sharing` | `r` whole chunks | `r` | `"false"` | `--chunks=r --max-chunks=0` |
| `sm-sharing` | `r` whole chunks | `l > r` | `"true"` | `--chunks=r --max-chunks=l` |
| `sm-sharing` | `r` whole chunks | Omitted | `"true"` | `--chunks=r --max-chunks=unlimited` |
| `time-slicing` | [Relative weight](#weighted-time-slicing) from `0.01` to `0.99` in steps of `0.01` | Forbidden | Absent | `"0.29"` → `--timeslice-pct=29` |

- A chunk is the smallest SM partition unit. Both SM values are positive integers. The limit caps **total** chunks.
  Pass `--shareable` as admitted. A partition can lend only when shareable and free of attached clients. [MPS defines](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#sm-partitions) `--max-chunks=0` as disabling borrowing.
- Convert decimal digits directly to integer percentage points. `"0.5"` and `"0.50"` both mean 50.
  Reject more than two decimal places, overflow and fractional chunks. `"2"` requires explicit SM mode.
- Without a compute request or limit, retain memory-only admission. [KAI Alpha](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519) requires a memory fraction for compute requests. A container requesting both uses one MPS server. Memory limits apply independently of its compute allocation.
  Reject blank, unknown or disabled modes, limit-only input, limits below requests and user-supplied `shareable`.
  `fractiond` verifies `shareable` against the table.
- Check the [63-character annotation name limit](https://kubernetes.io/docs/concepts/overview/working-with-objects/annotations/) before mutation.
  With the default prefix, `request` allows a 33-character container name but `shareable` allows only 31.

#### Node status and capacity

Today the [operator](../../../operator/internal/controller/gpufractioningconfig_controller.go#L435) publishes `Ready`.
On managed NVIDIA nodes, the local `mpsd` Pod takes over `Ready` and publishes `ComputeReady` and `sm-chunks-per-gpu`. Both `Ready` and `ComputeReady` may be true together. Memory limits apply per cgroup and GPU across servers and partitions. One daemon can host both workload types on separate GPUs, so no `MemoryReady` condition is needed.

```yaml
apiVersion: v1
kind: Node
metadata:
  annotations:
    gpu-fractioning.nvidia.com/sm-chunks-per-gpu: "8"
status:
  conditions:
    - type: gpu-fractioning.nvidia.com/Ready
      status: "True"
      reason: AllDaemonsReady
    - type: gpu-fractioning.nvidia.com/ComputeReady
      status: "True"
      reason: ComputeFractionsSupported
```

By default, memory-only Pods require `Ready=True`. Compute Pods require `Ready=True` and `ComputeReady=True`. SM placement also requires a positive count.
Publish the [minimum](#nodes-with-different-chunk-counts) MPS `Total Chunks` across assignable GPUs. The [two-server design](#sm-sharing) reserves zero chunks for memory-only clients. Never subtract running compute requests or add borrowed chunks.

##### Candidate ComputeReady reasons

**Provisional.** Use `status` for placement, `reason` for classification and `message` for details.

| Status | Candidate reason | When it applies |
|---|---|---|
| `True` | `ComputeFractionsSupported` | The node is ready for both compute modes. |
| `False` | `GPUDriverVersionUnsupported` | The driver build is outside the [qualified range](#capability-discovery) for SM isolation, reclaim and multi-GPU startup. |
| `False` | `CUDAVersionUnsupported` | The CUDA driver API is below 13.5. |
| `False` | `GPUArchitectureUnsupported` | A GPU lacks a required compute capability. |
| `False` | `MIGEnabled` | An assignable GPU has MIG enabled. |
| `False` | `SMSharingDisabled` | The installation disables SM sharing. |
| `False` | `RuntimeUnsupported` | The runtime cannot require the NRI plugin. |
| `False` | `ChunkDiscoveryFailed` | An assignable GPU lacks a valid positive reservable count. |
| `False` | `GPUInventoryMismatch` | MPS and the local inventory disagree on GPU identities. |
| `False` | `ComputeProbeFailed` | A local check failed without a more specific reason, such as rejection of the minimum weight. |
| `False` | `ComponentNotReady` | A required node daemon is unhealthy. |
| `False` | `MPSRecovering` | A required MPS server or the control daemon is recovering. |
| `False` | `ReconciliationFailed` | The node could not reconcile MPS state with live containers. |
| `False` | `CapacityChanged` | Capacity changed and the node needs draining and revalidation. |
| `Unknown` | `ProbePending` | The first probe has yet to complete. |
| `Unknown` | `ProbeStale` | The result belongs to an earlier daemon Pod or MPS generation. |
| `Unknown` | `ProbeUnavailable` | `mpsd` cannot obtain a local check result. |

Follow the [existing status convention](../../../operator/internal/common/daemonmgr/status.go#L135-L155). A confirmed failure takes precedence over missing evidence. Both `False` and `Unknown` block compute placement and withhold the chunk count.

#### Allocation example

KAI checks `sum(requests) ≤ capacity` per GPU in one mode (chunks or 100 points). Limits, borrowing and memory-only Pods add no compute charge.

A job needs two chunks per GPU. A has three free. B has one free and two releasing. Bind only after release. If MPS still holds B’s partition, undo setup on A and reject startup.

#### Nodes with different chunk counts

**Product decision.** Use the minimum reservable count across all assignable GPUs on the same Node. Keep `ComputeReady=True` when counts differ and all checks pass. This gives [KAI Alpha](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#capability-discovery) one uniform scheduling capacity per GPU. Extra chunks on larger GPUs stay outside the reservation budget. Each Node computes its own minimum.

For GPUs with 8 and 9 physical chunks, advertise 8 for both. If any count is missing or nonpositive, withhold the annotation and set `ComputeReady=False`. Memory readiness is independent.

#### Metric name override

Add the optional string `spec.metricsAgent.metricNames.gpuComputeAllocatedPortion` to the existing [`GpuFractioningConfig` metric name overrides](../../../api/v1alpha1/gpufractioningconfig_types.go#L161). The default is `gpu_fractioning_gpu_compute_allocated_portion`. To export the name requested by KAI, set these Helm values.

```yaml
metricsAgent:
  metricNames:
    gpuComputeAllocatedPortion: gpu_compute_allocated_portion
```

The operator passes the override to `metricsd` through `--metric-name-gpu-compute-allocated-portion`. Standalone deployments can also set `METRIC_NAME_GPU_COMPUTE_ALLOCATED_PORTION`. A blank value retains the default. Reject invalid or duplicate names at startup. An override renames the gauge without changing its labels or publishing a second series.

### Capability discovery

1. **Health.** Preserve the [existing readiness rule](../../../operator/internal/common/daemonmgr/status.go#L17). Check MPS and the local `fractiond` Pod, including its optional metrics sidecar. Use authenticated local checks with timeouts, independent of Node readiness. Set `Ready=True` only when all required daemons are healthy.
2. **Compute.** Each [MPS start](../../../fractioning-manager/mpsd/internal/supervisor.go) invalidates prior results. Check the full driver version, CUDA driver API ≥ 13.5 and MIG off via NVML. Require `supportSmSharing` and a [qualified build](#hardware-validation) starting at **620.92 on mainline R620** or **630.31 on R630**. Qualify later branches before enabling them. Verify the [minimum weight](#weighted-time-slicing) on every assignable GPU under the configured time policy. Compute failures alone leave [r615 memory support](../../../pkg/driverinfo/driver.go) intact.
3. **Capacity.** Match MPS `device list` by UUID to all assignable GPUs. Require positive reservable capacity on every GPU before publishing the [minimum](#nodes-with-different-chunk-counts).
4. **Publish.** On daemon or compute failure, set `ComputeReady=False` with a reason and remove the count. After recovery, write the count, recheck `Ready=True` and the MPS generation, then publish `ComputeReady=True` last. Use resource-version preconditions, preserve unrelated fields and skip unchanged writes. Retry conflicts with jittered backoff.

Withdraw compute readiness and drain before changing capacity. Unexpected changes block new allocations pending drain and revalidation.

### Container creation and MPS object ownership

Keep both DaemonSets. The proposed transport is a private Unix socket in a dedicated `hostPath` directory shared by the two daemon Pods on each node. Keep it outside workload mounts.
`fractiond` sends typed `Ensure`, `Release` and `Reconcile` requests to `mpsd` over this socket. As the MPS supervisor, `mpsd` can serialize resource changes and coordinate recovery after a restart. It rejects raw commands.

At startup, `mpsd` ensures the [two shared servers](#sm-sharing) are ready before clients attach. Reuse verified servers after a supervisor restart. Creating a server is asynchronous and can stall other commands. Keep server startup outside the Node Resource Interface (NRI) create callback. For SM requests, allow only per-container partition and namespace setup and verification within the measured callback budget.

For weighted requests, `mpsd` waits for the Pod’s `spec.nodeName` to match its node and resolves the assigned devices to GPU UUIDs before preparing a server. Recheck the Pod UID and assignment at container creation. Set a timeout, reject unverified starts and clean up abandoned preparations.

1. In the [create callback](../../../fractioning-manager/fractiond/internal/plugin.go#L460), validate compute keys before memory defaults or early returns. Require valid memory, policy and distinct assigned GPUs even on direct binds. Accept UUIDs, qualified CDI names and unambiguous indices. Reject wildcards.
2. Key allocations by Pod UID and container name, plus GPU UUID for partitions. Bind operations to runtime container ID and MPS generation. Hash identities into stable names. Reuse verified matches and reject conflicting attempts.
3. Verify **every** GPU before [injecting](../../../fractioning-manager/fractiond/internal/injection/injection.go) the client directory at `/tmp/nvidia-mps`. Set `CUDA_MPS_PIPE_DIRECTORY` accordingly. Preserve memory and device injection.
4. On [`StopContainer`](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go#L120) or fallback `RemoveContainer`, confirm exit and detach. Clear assignments before deleting namespaces and partitions, or delete the dedicated server. Ignore stale releases and reject replacements pending cleanup.

### MPS enforcement

#### SM sharing

MPS tracks partitions per server and GPU. Once a partition exists, an unpartitioned client on that server cannot create a CUDA context on that GPU. In the reverse order, fixed drivers reject the first partition while an unpartitioned client is attached. Older builds can allow overlapping SM use.

**Design.** One MPS control daemon per node manages two shared servers for these workloads. Each server can span multiple GPUs.

| Server | Clients | SM allocation |
|---|---|---|
| `memory` | Memory-only containers through `memory/default` | Unpartitioned. No chunks set aside. |
| `shared` | Containers requesting SM chunks and memory | One partition per assigned GPU per container, with a private namespace. |

A container connects to one server. Its memory cap applies independently. [Weighted time-slicing](#weighted-time-slicing) uses additional servers per weighted container.

**Guarantee under contention.** When both servers are busy on one GPU, they take turns. The SM allocation applies during the partitioned server’s turn. A partition on the memory-only server would still leave the servers taking turns. Enable same-GPU placement only if the [KAI contract](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4999100859) permits that behavior.

If continuous SM reservations are required, keep the servers on separate GPUs or use a single server with a default partition for memory-only clients. Separate GPUs restrict placement. A default partition supports coexistence but must be created before clients attach and deducted from advertised capacity even when idle.

Exclude CUDA Graphs with SM load balancing from Alpha. Validate graph workloads with fixed partitions separately.

For each compute container, create a partition per assigned GPU with the [parsed settings](#compute-units-and-parsing). After the first partition, other partitions can remain busy during creation and deletion. Verify `server list` reports `ready` and `sm-partition list --all` reports `created` with the expected policy. Delete only unused partitions after clearing all namespace references.

##### SM partition selection

| Approach | Benefit | Cost or risk |
|---|---|---|
| Inject `CUDA_MPS_SM_PARTITION` with the IDs returned by MPS | Reuses the default socket and avoids namespace setup | Every process must preserve the mapping. A launcher can clear or replace it. |
| **Prefer one MPS namespace per container** | [Server assignments take precedence](https://docs.nvidia.com/deploy/mps/620/mpsv3-namespaces.html) for every connected process on each mapped GPU. No extra server. | Requires a private mount and cleanup. Clients must detach before assignment changes. |

Use `namespace set` before attachment. Verify each device mapping and mount only `shared/<namespace>`.

#### Weighted time-slicing

Set the base time policy before creating any server. Create one server per weighted container restricted to its assigned UUIDs via `--allowed-devices`. For `"0.29"`, set `--timeslice-pct=29` before attaching clients. [MPS scales turn length](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#weighted-timeslicing) and can reject turns below the device minimum. Creation returns before readiness. Verify `ready`, weight and device list before connection.

**Minimum weight.** The API starts at `0.01` (1%). MPS enforces a [minimum turn duration](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#timeslice-duration). On an L4 with driver 620.70.10, the default policy rejected 1–3% and first accepted 4%. With `long`, 1% of a 50 ms turn was 0.5 ms and MPS accepted it. These results depend on the device and policy.

Verify 1% on every assignable GPU before publishing `ComputeReady=True`. Never round up. The base policy affects all servers under the daemon and can change only when no server entries exist. Qualify latency before selecting `long`.

**Compatibility.** Allow weighted and unweighted servers on the same GPU for existing workloads. An unweighted server gets a full base turn. With two busy servers, weights 29 and 100 give the first roughly `29 / 129 ≈ 22.5%` of turn time. Clients on one server split its turn. Idle servers yield time to others. This differs from [KAI’s proposed leftover split](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4950742858).

### Failure behavior and recovery

**Restore enforcement before allowing affected containers to restart.** `mpsd` must monitor individual servers as well as the control daemon. MPS does not restore lost configuration automatically.

| Failure | Scope and recovery |
|---|---|
| One MPS server | Connected clients fail with CUDA error 806 (`CUDA_ERROR_MPS_RPC_FAILURE`) and must restart. The daemon removes the server, partitions and namespaces. Delete any confirmed stale entry still in `server list` before rebuilding that server. Leave other servers and clients running. |
| NVIDIA control daemon | Treat all its servers and clients as lost. On R620, servers may wait for clients to exit. Stop remaining affected clients and wait for old servers to exit. On R630 and later, servers exit immediately and clients may die with `SIGPIPE` (exit 141). Restart the daemon and rebuild all required servers. |
| GPU-fractioning `mpsd` supervisor alone | Invalidate stale readiness. A surviving control daemon remains manageable through the CLI. Verify ownership and live state, then reuse the daemon and resume monitoring. Confirm daemon loss before [removing the control socket](../../../fractioning-manager/mpsd/internal/supervisor.go) or starting a replacement. Block starts while state is uncertain. |

KAI does not detect local allocation failures after binding. GPU-fractioning must report failures and recover locally. A failed start alone does not trigger rescheduling. If recovery keeps failing, block unsafe starts and surface the failure to operators. Pod replacement follows the workload’s recovery policy.

1. **Block.** Withdraw affected readiness and reject starts on unverified routes locally, even if the Node still reports `True`. For compute, `fractiond` requires live verification by `mpsd` even with `failOpen=true`. Reject on [NRI timeout](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go) and recover outside the callback.
2. **Rebuild.** Reconcile live and in-flight containers with their assignments after a failure, uncertain creation or NRI `Synchronize`. [Stop affected survivors](../../../fractioning-manager/fractiond/internal/audit/cri_stopper.go). Recreate required servers, device restrictions, weights, SM partitions and namespace assignments. Remove only confirmed orphans.
3. **Verify.** Check server readiness, partition creation and client routes before restoring readiness. Kubernetes handles retries according to workload policy. Revalidate each retry against the current allocation. A container already connected to a failed server cannot recover by reconnecting.

### Security

- Extend [`mpsd` permissions](../../../operator/charts/templates/daemon-clusterrole.yaml) for Node reads and `nodes/status` patches. For weighted preparation, watch Pods assigned to the local node. A field selector reduces traffic but does not restrict authorization. Before rollout, verify safeguards for Pod reads and limit writes to the caller’s Node and owned fields, including the existing driver label.
- Keep `fractiond` tokenless. Authenticate daemon peers. Expose only verified client paths to workloads. Replace the [pipe-root mount](../../../fractioning-manager/fractiond/internal/injection/injection.go#L110) with an isolated default endpoint before mixed use.
- KAI admission protects compute fields and device assignments against mutation and alternate binding. For review, require `required-plugins.noderesource.dev/container.worker: '["gpu-fractioning"]'`. Preserve other requirements, prohibit exemptions and enable the [NRI validator](https://github.com/containerd/nri/blob/v0.12.5/plugins/default-validator/default-validator.go#L239).

### Configuration

- Upgrade scheduling before accepting new keys. Match annotation prefixes and the [registered plugin name](../../../fractioning-manager/fractiond/internal/plugin.go#L36).
- Use one writer per Node. During a drained upgrade, stop operator writes and clear stale fields before enabling local publication. Drain unpartitioned clients before creating the first SM partition. Recreate clients with isolated pipe mounts and verify memory caps.
- Before downgrade or disabling compute, withdraw compute readiness, drain compute Pods and remove the count. For rollback, stop local writes before returning `Ready` to the operator. On deselection or uninstall, the operator removes owned fields after the local writer stops.

### Monitoring

[`metricsd`](../../../fractioning-manager/metricsd/internal/metrics/exporter.go) exports the [configurable Prometheus gauge](#metric-name-override) `gpu_fractioning_gpu_compute_allocated_portion` once per shared GPU with labels `gpu_uuid` and `mode`. Values range from 0 to 1. A value of `0.75` means 75% of compute capacity is allocated, even when the GPU is idle.

| Mode | Sum verified requests on that GPU | Example |
|---|---|---|
| `sm-sharing` | Divide reserved chunks by the GPU’s physical chunk count. | 12 of 16 chunks → `0.75` |
| `time-slicing` | Divide allocated weight points by 100. | 25 + 50 points → `0.75` |

Extend the [container mapping](../../../fractioning-manager/common/mapping/fsstore/record.go) with verified allocations and capacity. Count each allocation once per GPU. Exclude limits and borrowed chunks. On GPUs with 8 and 9 physical chunks, 8 requested chunks on each yield `1.0` and `0.889` respectively at full schedulable capacity. Report zero for memory-only sharing and omit stale or unknown values until resync. Keep existing per-Pod metrics unchanged.

### Test Plan

- **Driver eligibility.** With CUDA driver API 13.5, verify that 620.70.10 and pre-630.31 R630 builds yield `ComputeReady=False` with `GPUDriverVersionUnsupported`. Withhold the chunk annotation and preserve memory readiness. Test each branch minimum with the remaining checks passing and failing.
- **Parsing.** Share fixtures for modes, defaults, boundaries, key lengths, device formats and admission mutations.
- **Metrics.** Verify per-GPU totals in both modes, idle and memory-only workloads, release and resync. Test default, custom, blank, invalid and duplicate names through the operator and exporter.
- **Publication.** Test stale generations, sidecar failures, concurrent updates and writer handoff. Reject cross-node or unrelated writes. Crash `mpsd` during publication and interrupt API access.
- **Capacity.** For GPUs with 8 and 9 chunks, expect 8 on both before and after memory-only clients attach and after restart. Check that missing or zero capacity blocks compute. Metrics still use each GPU’s physical count.
- **Binding.** Patch the device annotation, fail binding and retry on another node. Verify only the bound node prepares a server. Test a delayed Pod watch and a failed start while the Node stays healthy.
- **Scale.** Simulate 20,000 nodes. Measure rollout bursts, retries and stale readiness duration. Expect no writes for unchanged state.
- **[Cluster](../../../test/e2e).** Verify release ordering, rollback, metrics cleanup, version skew and memory compatibility. Measure server cost and p99 setup time against the NRI deadline.
- **[Fake MPS](../../../hack/fake-mps/main.go).** Fail GPU two, lose replies and replay old cleanup during restarts. Check for leaks, double allocation and deletion of live routes.

#### Hardware validation

**Multi-GPU startup.** On two L4s with 620.70.10, GPU 0 had SM partitions and GPU 1 had none on the same MPS server. MPS reported the GPU 1 client as `ACTIVE`, but the test timed out after five seconds waiting for its first successful CUDA readback. The CUDA 13.5 hotfix is reported to address this issue starting at the [driver versions above](#capability-discovery). Hardware verification is pending.

**Other L4 results.** On one GPU, clients on separate servers completed in both start orders. This establishes coexistence only. The lab could not start cgroup memory accounting, and a client exceeded its memory limit. Repeat through the full NRI path with accounting active before enabling Alpha.

Qualify each supported driver branch for first-partition isolation, SM reclaim and multi-GPU startup. Record GPU, chunks, driver, CUDA, runtime, toolkit and MPS flags.

| Risk | Required evidence | If it fails |
|---|---|---|
| Multi-GPU startup | On one server, partition GPU 0 only. Start an unpartitioned client on GPU 1. Verify a 4 MiB write and readback and successful exit within the test timeout. Swap GPUs and repeat. | Exclude the build and retain per-call CUDA timings and MPS logs. |
| Memory limits | Verify limits per cgroup on both compute paths and for memory-only clients. Test both start orders on one GPU and on different GPUs under one daemon. | Block the failing configuration. |
| SM isolation | Test both start orders. Verify that memory-only clients use their own server. Reject first partition creation next to an unpartitioned client on the same server. Add and delete unused partitions while neighbors run. Check for overlap on [older builds](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4982477390). | Exclude unsafe driver builds. |
| Separate servers | Run both client types in both start orders on one GPU. Measure turn sharing under contention. Repeat on different GPUs under the same daemon. | Require a default partition or separate GPUs if continuous SM reservations are required. |
| Reclaim | Attach a new fixed partition while its SMs are borrowed. Verify no overlap, no indefinite wait under continuous launches and completion of in-flight work. Test CUDA Graphs with load balancing separately. | Exclude unsupported combinations. |
| Startup | Measure p99 from creation through readiness for concurrent, multi-GPU and cold starts. Include live partition creation, command stalls and NRI timeouts. | Move slow setup outside the callback. |
| Bypass | Test both selectors across processes and GPUs with conflicting variables and alternate sockets. | Reject unsafe routing. |
| Weighted turns | Compare 1–4% acceptance and latency under default and `long`. Test 99%, 50/25, idle redistribution, 100 one-point servers and 29 points against an unweighted server. | Reject configurations that cannot enforce the advertised range. |
| Server crash | Fail one of two busy servers. Verify only its clients restart, including an early retry while its pipe is missing. | Block rollout if any client runs without enforcement or the healthy server is disrupted. |
| Daemon and supervisor crashes | Crash the control daemon and `mpsd` separately under load. Test daemon survival and resumed supervision without duplicate startup. Verify cleanup and restart ordering on R620 and R630. | Keep unverifiable routes blocked. |
| Runtime failure | Verify memory caps on both routes. Disconnect `fractiond` before and during creation. Test failure between NRI verification and CUDA attachment. | Exclude unsafe configurations. The [audit](../../../fractioning-manager/fractiond/internal/audit/detector.go) runs after launch. |

### Graduation Criteria

Enable Alpha only after both modes pass, local health checks match existing Pod readiness, and tests verify write isolation, recovery and rollout load.

## Alternatives

| Choice | Benefit | Cost |
|---|---|---|
| **Prefer direct publication by `mpsd`** | Distributes checks and writes across nodes. No central watch for compute updates. | Requires restricted Node access and local health checks. A crash can leave stale status. |
| Operator publishes Node conditions and capacity | Retains existing Pod health checks and can detect a failed publisher. | Requires an internal `gpu-fractioning.nvidia.com/compute-probe` Node annotation from `mpsd`. The operator watches updates and rejects stale Pod UIDs or MPS generations. |
| Derive `shareable` locally instead of at admission | Removes a redundant annotation. | Both projects must agree on the derivation and change the proposed contract. |

We ruled out running the MPS CLI in `fractiond`. It would avoid a local RPC, but would add NVIDIA tooling to the [minimal plugin image](../../../fractioning-manager/fractiond/build/Dockerfile) and split responsibility for MPS recovery across both daemons.

## Appendix

### Open integration questions

1. **KAI SM sharing.** Can memory-only and SM workloads share a GPU if the requested SMs are available only during the SM workload’s turn? Until agreed, keep these workloads on separate GPUs.
2. **KAI time-slicing.** Can the mixed [time-slicing](#weighted-time-slicing) contract specify a full base turn per unweighted server and relative weights under contention? The current proposal promises memory-only clients a split of the leftover time that MPS cannot enforce automatically.

### Implementation issues to open

After design review, file and link these work items under #157 before closing #163.

1. Qualify the hardware and runtime, including the daemon-wide time policy. Publish shared parser fixtures and test the Node API with KAI.
2. Implement local health checks, restricted Node writes, discovery, ownership transfer and cleanup.
3. Track MPS lifecycle, routing and NRI recovery in [#201](https://github.com/kai-scheduler/gpu-fractioning/issues/201).
4. Add allocation metrics, cluster tests and rollout documentation.
