<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU compute fractions design

**Design draft** · [Design #163](https://github.com/kai-scheduler/gpu-fractioning/issues/163) · [Feature #157](https://github.com/kai-scheduler/gpu-fractioning/issues/157) · [MPS integration #201](https://github.com/kai-scheduler/gpu-fractioning/issues/201) · [KAI proposal #2519 at b4078df](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#gpu-fractioning-contract)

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
    - [Node-local RPC](#node-local-rpc)
    - [Allocation lifecycle](#allocation-lifecycle)
  - [MPS enforcement](#mps-enforcement)
    - [Server routing and limits](#server-routing-and-limits)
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
The linked KAI draft predates the placement and lending rules below. KAI accounts for requests. Each `mpsd` Pod publishes readiness and capacity on its own Node and enforces assignments through NVIDIA Multi-Process Service (MPS).
Each Node advertises the [minimum SM chunk count](#nodes-with-different-chunk-counts) across its assignable GPUs. KAI separates memory-only workloads, SM reservations and weighted time-slicing by GPU. All three can run on the same node.
`metricsd` exposes [allocated compute per GPU](#monitoring) as `gpu_fractioning_gpu_compute_allocated_portion` with a [configurable name](#metric-name-override).

## Motivation

[Memory caps and socket selection](../../../fractioning-manager/fractiond/internal/plugin.go#L486) alone cannot reserve SMs for inference or give training a longer turn.

### Goals

Preserve memory limits in both modes, verify assignments before startup and report reservations separately from utilization. Preserve existing memory-only routing without setting aside SM chunks.

### Non-Goals

This design excludes compute quota and fair share, live resizing, unequal requests across GPUs, AMD and Multi-Instance GPU (MIG) compute fractions, and Dynamic Resource Allocation.

## Proposal

| Owner | Responsibility |
|---|---|
| KAI admission | Validate the single fractional container in `NvFractions` mode and protect the request, limit, mode and assigned devices against changes. |
| KAI scheduler and binder | Enforce [GPU separation](#allocation-example) and track requests and releases per GPU. Bind only when memory, mode and compute fit. |
| Operator | Deploy daemons, host gpu-fractioning admission for `shareable`, coordinate upgrades and clean up after removal. |
| `fractiond` | Handle NRI events, verify allocations before injecting client endpoints and report container exits. |
| `mpsd` | Publish Node readiness and capacity. Own MPS preparation, verification, cleanup and recovery. |
| `metricsd` | Export the allocated compute fraction per shared GPU under a configurable metric name. |

### Limitations, Risks, and Mitigations

Node status can be stale after a crash. A client using a missing server’s pipe directory can start without MPS enforcement. Require [local verification](#failure-behavior-and-recovery) on every compute start and restart.
Per-GPU weights alone can overbook the [node’s server budget](#server-routing-and-limits). Qualify both modes on [real hardware](#hardware-validation) before enabling compute fractions.

## Design Details

### API

Reuse Pod annotations and the built-in Node. No new CRD, scheduler RPC or BindRequest field.

#### Pod request and binding

Keep the existing memory keys and mode. Add `gpu-compute.request`. SM jobs can also set `gpu-compute.limit` and `gpu-compute.shareable`. Set these annotations on the Pod or the Job’s `spec.template.metadata.annotations`.

```yaml
metadata:
  annotations:
    nvidia.com/container.worker.gpu-memory.request: "8Gi"
    nvidia.com/container.worker.gpu-memory.limit: "16Gi"
    nvidia.com/container.worker.gpu-compute.mode: sm-sharing
    nvidia.com/container.worker.gpu-compute.request: "2"
    nvidia.com/container.worker.gpu-compute.limit: "4"
    nvidia.com/container.worker.gpu-compute.shareable: "false"
```

This job reserves two chunks per GPU and can borrow up to two more. It never lends its own chunks. **Lending and borrowing are [independent MPS controls](https://docs.nvidia.com/deploy/mps/latest/mpsv3-interface.html#sm-partition-load-balancing).**

**Pod admission.** For an SM request, gpu-fractioning preserves the `gpu-compute.shareable` setting when supplied as `"true"` or `"false"`. If omitted, it writes the [proposed default](#compute-units-and-parsing) to the Pod at creation. The effective value is immutable for that Pod. KAI neither writes nor consumes this annotation. Its value never changes placement or accounting.

KAI knows the assignment after scheduling. It is stable only within that session. The [NvFractions plugin](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/pkg/binder/plugins/nvfractions/nv_fractions.go#L44-L87) prepares `nvidia.com/container.worker.gpus.devices` and translates legacy `gpu-fraction` or `gpu-memory` into a memory request. The [binder patches the Pod before requesting binding](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/pkg/binder/binding/binder.go#L84-L111). The annotation alone cannot confirm placement.
Apply identical requests to each GPU selected via `gpu-fraction-num-devices`.

#### Compute units and parsing

Parse `gpu-compute.mode` **before** the numbers. Only absence defaults to `time-slicing`.
KAI and [fractiond's parser](../../../fractioning-manager/fractiond/internal/annotations/annotations.go) must agree on these cases.

| Mode | `request` per GPU | `limit` | Default `shareable` if omitted | MPS settings |
|---|---|---|---|---|
| `sm-sharing` | `r` whole chunks | `r` | `"false"` | `--chunks=r --max-chunks=0` |
| `sm-sharing` | `r` whole chunks | `l > r` | `"true"` | `--chunks=r --max-chunks=l` |
| `sm-sharing` | `r` whole chunks | Omitted | `"true"` | `--chunks=r --max-chunks=unlimited` |
| `time-slicing` | [Relative weight](#weighted-time-slicing) from `0.01` to `0.99` in steps of `0.01` | Forbidden | Absent | `"0.29"` → `--timeslice-pct=29` |

- A chunk is the smallest SM partition unit. Both SM values are positive integers. The limit caps **total** chunks.
  `fractiond` reads the persisted `shareable` and `mpsd` passes it as `--shareable=<true|false>` on every assigned GPU. An explicit value overrides any SM default above. Even a fixed-size partition can [lend](#sm-sharing) when enabled. The limit controls borrowing only. [MPS defines](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#sm-partitions) `--max-chunks=0` as disabling borrowing.
- Convert decimal digits directly to integer percentage points. `"0.5"` and `"0.50"` both mean 50.
  Reject more than two decimal places, overflow and fractional chunks. `"2"` requires explicit SM mode.
- Without a compute request or limit, retain memory-only admission. [KAI proposal](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519) requires a memory fraction for compute requests. A container requesting both uses one MPS server. Memory limits apply independently of its compute allocation.
  Reject blank, unknown or disabled modes, limit-only input, limits below requests, and `shareable` outside an SM request. Accept only the exact strings `"true"` and `"false"` for this key.
  An explicit mode alone does not constitute a compute request.
- Validate the [63-character annotation name limit](https://kubernetes.io/docs/concepts/overview/working-with-objects/annotations/). With the default prefix, `gpu-compute.request` allows 33 characters for the container name. SM requests require at most 31 so the `shareable` key fits even when defaulted.

#### Node status and capacity

Today the [operator](../../../operator/internal/controller/gpufractioningconfig_controller.go#L435) publishes `Ready`.
On managed NVIDIA nodes, the local `mpsd` Pod takes over `Ready` and publishes `ComputeReady` and `sm-chunks-per-gpu`. Both `Ready` and `ComputeReady` may be true together. Memory limits apply per cgroup and GPU across servers and partitions. No separate `MemoryReady` condition is needed.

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
Publish the [minimum](#nodes-with-different-chunk-counts) MPS `Total Chunks` across assignable GPUs. No chunks are set aside for memory-only clients. Never subtract running requests or add borrowed chunks.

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

**KAI never places a memory-only Pod on a GPU with compute requests**, even when both specify the same `gpu-compute.mode`. **Pods with different compute sharing modes never share a GPU.** Apply both rules per device in either arrival order. A container requesting memory and compute together is a compute client.

| Current GPU occupants | Eligible new workloads |
|---|---|
| None | Any supported workload that fits |
| Memory only | Memory only with the same effective mode |
| SM requests | Other SM requests within the chunk budget |
| Weighted time-slicing | Other weighted requests within 100 points |

KAI checks `sum(requests) ≤ capacity` per GPU. Limits and borrowed chunks add no compute charge. Memory-only clients charge zero compute and exclude compute placement on that GPU.

A job needs two chunks per GPU. A has three free. B has one free and two releasing. Bind only after release. If MPS still holds B’s partition, undo setup on A and reject startup.

#### Nodes with different chunk counts

**Product decision.** Use the minimum reservable count across all assignable GPUs on the same Node. Keep `ComputeReady=True` when counts differ and all checks pass. This gives [KAI proposal](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#capability-discovery) one uniform scheduling capacity per GPU. Extra chunks on larger GPUs stay outside the reservation budget. Each Node computes its own minimum.

For GPUs with 8 and 9 physical chunks, advertise 8 for both. A node with two 29-chunk GPUs advertises 29 per GPU. If any count is missing or nonpositive, withhold the annotation and set `ComputeReady=False`. Memory readiness is independent.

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
2. **Compute.** Each [MPS start](../../../fractioning-manager/mpsd/internal/supervisor.go) invalidates prior results. Check the full driver version, CUDA driver API ≥ 13.5 and MIG off via NVML. Require [Ampere or newer for static SM partitions](https://docs.nvidia.com/deploy/mps/620/when-to-use-mps.html), `supportSmSharing` and a [qualified build](#hardware-validation) starting at **620.92 on mainline R620** or **630.31 on R630**. Qualify later branches before enabling them. Verify the [minimum weight](#weighted-time-slicing) on every assignable GPU under the configured time policy. Compute failures alone leave [r615 memory support](../../../pkg/driverinfo/driver.go) intact.
3. **Capacity.** Match MPS `device list` by UUID to all assignable GPUs. Require positive reservable capacity on every GPU before publishing the [minimum](#nodes-with-different-chunk-counts).
4. **Publish.** On daemon or compute failure, set `ComputeReady=False` with a reason and remove the count. After recovery, write the count, recheck `Ready=True` and the MPS generation, then publish `ComputeReady=True` last. Use resource-version preconditions, preserve unrelated fields and skip unchanged writes. Retry conflicts with jittered backoff.

Withdraw compute readiness and drain before changing capacity. Unexpected changes block new allocations pending drain and revalidation.

### Container creation and MPS object ownership

Keep both DaemonSets.

**Proposed admission path.** Host mutating and validating Pod admission webhooks in the existing operator behind one Service with TLS. On CREATE, default missing `shareable` for SM requests only. Validate the final value on CREATE and reject changes or removal on UPDATE. Match only creates with SM requests or `shareable` and updates that change the key, including additions and removals. Fail closed for matching requests and leave existing memory-only Pods unaffected. This requires no Pod patch permission for the daemons.

#### Node-local RPC

Today both Pods mount `/run/nvidia-mps`. [`fractiond` selects a directory](../../../fractioning-manager/fractiond/internal/injection/injection.go#L109-L118) for CUDA clients. It has no direct allocation API to `mpsd`.

**Proposed transport.** `fractiond` calls `mpsd` over a private Unix socket at `/run/gpu-fractioning/ipc/mpsd.sock` using versioned gRPC and Protocol Buffers. The operator mounts the [parent directory](../../../operator/internal/fractioningmanager/components/fractiond/fractiond.go#L292-L301) in both Pods as a `hostPath` with `DirectoryOrCreate`. Either Pod can start first. If `mpsd` replaces the socket, `fractiond` can reconnect at the same path. No PVC or network Service is needed.

- **Server.** `mpsd` takes an exclusive node-local lock, verifies that any stale socket has no live owner, removes it and binds the listener. On shutdown, stop accepting requests, drain within a deadline, close and unlink the owned listener, then release the lock.
- **Client.** `fractiond` opens a dedicated connection following the [existing CRI client pattern](../../../fractioning-manager/fractiond/internal/audit/cri_stopper.go#L105-L150), reconnects with backoff outside NRI callbacks and closes its connection on exit. A disconnect alone leaves MPS servers and allocations intact. Reconcile before authorizing new compute starts.

| Proposed RPC | Contract |
|---|---|
| `EnsureAllocation` | Verify the bound Pod, container, GPU UUIDs and admitted compute settings. Return the verified client directory and MPS generation only when every GPU is ready. |
| `ReleaseAllocation` | Report a stopped container attempt. `mpsd` checks ownership and detachment before cleanup. Duplicate and stale releases are harmless. |
| `Reconcile` | On reconnect or NRI `Synchronize`, compare runtime containers, bound Pods and live MPS state. An incomplete snapshot cannot authorize deletion. |

#### Allocation lifecycle

At node startup, `mpsd` starts or reuses the [two shared servers](#server-routing-and-limits) and checks readiness before clients attach. The Pod watch and the Node Resource Interface (NRI) callback can run in either order. **Preparation reduces latency. Every compute start still requires `EnsureAllocation`.**

1. **After binding.** `mpsd` watches Pods assigned to its node. Once `spec.nodeName` matches and device UUIDs are verified, prepare a dedicated server for each weighted container in the background. Device annotations alone cannot establish binding.
2. **On demand.** In [`CreateContainer`](../../../fractioning-manager/fractiond/internal/plugin.go#L460), `fractiond` validates compute keys before memory defaults or early returns. Require valid memory, an admitted lending flag for SM requests, compatible occupants and distinct GPUs even on direct binds. Accept UUIDs, qualified CDI names and unambiguous indices. Reject wildcards. Call `EnsureAllocation` with a [deadline](https://grpc.io/docs/guides/deadlines/) shorter than the runtime callback timeout.
3. **Before launch.** `fractiond` mounts only the verified endpoint at `/tmp/nvidia-mps` and sets `CUDA_MPS_PIPE_DIRECTORY`. Preserve memory and device injection. Never fall back to an unrestricted endpoint.
4. **On exit.** [`StopContainer`](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go#L120) or fallback `RemoveContainer` triggers `ReleaseAllocation`. After exit and detachment, clear assignments before deleting private namespaces and partitions, or delete the dedicated server. Retain shared servers. Reconcile missed releases and abandoned preparations.

| State at `EnsureAllocation` | `mpsd` behavior |
|---|---|
| Ready | Revalidate the assignment, policy and live resources before returning the endpoint. |
| Preparing | Join the existing operation within the caller’s remaining budget. |
| Missing | Verify binding and start one operation. Create SM partitions and a namespace on demand. Queue weighted server startup outside the callback, even if the Pod watch is late. |
| Failed or unverifiable | Return the reason and block this start. Reconcile uncertain or partial results before retrying. |

**Late watch.** On a cache miss, `mpsd` queues a bounded Pod lookup outside NRI. Verify the UID, node, assignment and policy before allocating. If verification is delayed, return pending and let the caller retry. Never rely solely on a socket path or device annotation.

**Idempotency.** Both paths use one operation per Pod UID and container name, with partitions keyed by GPU UUID. Derive stable MPS names from these identities. Match releases to the runtime container ID and MPS generation. On a retry with a new container ID, verify the prior attempt is inactive before reusing resources. Reject conflicting assignments.

**Timeout.** If `mpsd` reports pending or the RPC times out, `fractiond` fails this creation attempt before the NRI deadline. It does not loop inside the callback. While the binding remains valid, `mpsd` continues preparation under its own deadline. [Kubelet can retry with backoff](https://github.com/kubernetes/kubernetes/blob/v1.35.0/pkg/kubelet/pod_workers.go#L1417-L1430). The next `EnsureAllocation` verifies or joins the same work, including after a lost response. A single slow allocation does not invalidate the whole node.

### MPS enforcement

#### Server routing and limits

One control daemon manages two persistent servers per node plus one dedicated server per weighted container. A multi-GPU container uses a single route. Memory limits apply independently per cgroup and GPU.

| Workload | MPS route | Per-container resources |
|---|---|---|
| Memory only, default or explicit `time-slicing` | Shared unweighted server | No dedicated server or partition |
| Memory only, explicit `sm-sharing` | SM server’s default namespace on an unpartitioned GPU | No partition or individual chunk guarantee |
| Memory plus SM request | Shared SM server | Private namespace and one partition per assigned GPU |
| Memory plus time-slicing weight | [Dedicated weighted server](#weighted-time-slicing) | One server spanning the assigned GPUs |

**Concurrency.** Clients on one server can run concurrently. Memory-only clients on the unweighted server have no compute isolation from one another. MPS schedules turns between busy servers on the same GPU. Each independently weighted container therefore needs its own server.

| MPS resource | Limit and design impact |
|---|---|
| Servers | 127 per control daemon across all GPUs, with no separate per-GPU cap. Two shared servers leave at most **125 dedicated servers per node** if no other servers exist. |
| Client CUDA contexts | Per server **and** GPU, 60 on Ampere and newer, 48 on older GPUs such as T4. No aggregate MPS limit across servers. One Pod may create several contexts. |
| GPU memory | Each server creates a context on every allowed GPU. An idle server uses memory there even when it takes no GPU time. Restrict dedicated servers to assigned UUIDs with `--allowed-devices` and measure memory overhead before setting headroom. |

**Capacity guard.** Two GPUs with 63 separate one-point jobs each fit their weight budgets but need 128 servers including the shared pair. Before creating a server, `mpsd` must reserve a slot atomically across the daemon. Count existing servers and pending creations once, reconcile after restart and release slots only after confirmed deletion or failed creation. At capacity, reject new weighted starts with a clear error and preserve existing routes. [Pre-bind prevention](#open-integration-questions) needs agreement with KAI.

**Switching GPU use.** KAI enforces [separation](#allocation-example) at scheduling. Before switching, `mpsd` blocks new starts on that GPU, including in-flight preparations. Wait for workloads on the old route to exit, then poll `client list` across servers for that GPU until empty. A process can attach after a check if it has yet to create its first context. Remove old private resources and verify cleanup before reopening the GPU. Keep it blocked on timeout and let unrelated GPUs continue.

#### SM sharing

Partitions belong to one server and GPU. On [fixed drivers](#capability-discovery), unpartitioned clients on that pair block creation of its **first** partition. Older drivers can allow overlapping SM use. Once partitioned, clients on the pair need an assigned partition to create a context. Other servers and GPUs are unaffected.

**Lending.** A shareable SM partition can [lend its chunks](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#sm-partition-load-balancing) only while it has no live client CUDA contexts. An idle context still prevents lending. Borrowers may use unallocated chunks and eligible loans up to their limits. MPS reclaims loaned SMs when the owner attaches. CUDA Graphs use only the partition’s own chunks.

For each SM request, create one partition per assigned GPU with the [parsed settings](#compute-units-and-parsing). Additional partitions can be created while others have clients if enough chunks remain. Verify `server list` reports `ready` and `sm-partition list --all` reports `created` with the expected policy. Delete a partition only after its clients detach and all namespace references are cleared. Other partitions can remain busy.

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

**Contention.** With two busy weighted servers, weights 25 and 50 give the first roughly `25 / 75 ≈ 33.3%` of turn time. Clients on one server can run concurrently during its turn. Idle servers yield time to others. KAI keeps unweighted memory-only clients on separate GPUs.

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

- Extend [`mpsd` permissions](../../../operator/charts/templates/daemon-clusterrole.yaml) for Node reads and `nodes/status` patches. For preparation and binding checks, watch Pods assigned to the local node and allow targeted Pod reads on cache misses. A field selector reduces traffic but does not restrict authorization. Before rollout, verify safeguards for Pod reads and limit writes to the caller’s Node and owned fields, including the existing driver label.
- Keep `fractiond` tokenless. Restrict the RPC directory to the daemon Pods, authenticate peers and accept only typed requests. Reject raw MPS commands and incompatible protocol versions. Expose only verified client paths to workloads. Replace the [pipe-root mount](../../../fractioning-manager/fractiond/internal/injection/injection.go#L110) with an isolated default endpoint before enabling compute.
- KAI admission protects mode, request, limit and device assignments against mutation and alternate binding. For review, require `required-plugins.noderesource.dev/container.worker: '["gpu-fractioning"]'`. Preserve other requirements, prohibit exemptions and enable the [NRI validator](https://github.com/containerd/nri/blob/v0.12.5/plugins/default-validator/default-validator.go#L239).

### Configuration

- Deploy and verify gpu-fractioning admission and upgrade scheduling before accepting new keys. Match annotation prefixes and the [registered plugin name](../../../fractioning-manager/fractiond/internal/plugin.go#L36).
- Use one writer per Node. During a drained upgrade, stop operator writes and clear stale fields before enabling local publication. Drain unpartitioned clients before creating the first SM partition. Recreate clients with isolated pipe mounts and verify memory caps.
- Before downgrade or disabling compute, withdraw compute readiness, drain compute Pods and remove the count. For rollback, stop local writes before returning `Ready` to the operator. On deselection or uninstall, the operator removes owned fields after the local writer stops.

### Monitoring

[`metricsd`](../../../fractioning-manager/metricsd/internal/metrics/exporter.go) exports the [configurable Prometheus gauge](#metric-name-override) `gpu_fractioning_gpu_compute_allocated_portion` once per shared GPU with labels `gpu_uuid` and `mode`. Values range from 0 to 1. A value of `0.75` means 75% of compute capacity is allocated, even when the GPU is idle.

| Mode | Sum verified requests on that GPU | Example |
|---|---|---|
| `sm-sharing` | Divide reserved chunks by the GPU’s physical chunk count. | 12 of 16 chunks → `0.75` |
| `time-slicing` | Divide allocated weight points by 100. | 25 + 50 points → `0.75` |

Extend the [container mapping](../../../fractioning-manager/common/mapping/fsstore/record.go) with verified allocations and capacity. Count each allocation once per GPU. Exclude limits and borrowed chunks. On GPUs with 8 and 9 physical chunks, 8 requested chunks on each yield `1.0` and approximately `0.889` respectively at full schedulable capacity. Report zero for memory-only sharing and omit stale or unknown values until resync. Keep existing per-Pod metrics unchanged.

### Test Plan

- **Driver eligibility.** With CUDA driver API 13.5, verify that 620.70.10 and pre-630.31 R630 builds yield `ComputeReady=False` with `GPUDriverVersionUnsupported`. Withhold the chunk annotation and preserve memory readiness. Test each branch minimum with the remaining checks passing and failing. On pre-Ampere GPUs such as T4, verify `GPUArchitectureUnsupported` when the driver qualifies.
- **Admission and parsing.** Test both explicit values and omission for every SM row. Check persisted values and MPS flags on each GPU after restart. Reject malformed values, other modes, updates and overlong keys. Test webhook outages and unaffected memory-only Pods. Share fixtures for defaults, boundaries and device formats.
- **Metrics.** Verify per-GPU totals in both modes, idle and memory-only workloads, release and resync. Test default, custom, blank, invalid and duplicate names through the operator and exporter.
- **Publication.** Test stale generations, sidecar failures, concurrent updates and writer handoff. Reject cross-node or unrelated writes. Crash `mpsd` during publication and interrupt API access.
- **Capacity.** For GPUs with 8 and 9 chunks, expect 8 on both before and after restart. Check that missing or zero capacity blocks compute. Metrics still use each GPU’s physical count.
- **Binding.** Patch the device annotation, fail binding and retry on another node. Verify only the bound node prepares a server. Delay the Pod watch until after NRI. Race both paths and verify a single allocation. Time out the first attempt, retry with a new container ID and replay the old release. Delete a Pod during preparation and check for leaks.
- **RPC recovery.** Start the Pods in either order. Replace a stale socket, reject a second listener and reconnect after a lost response. Verify existing clients survive a transport outage and new compute starts require live verification.
- **Server budget.** Race two weighted preparations for the last slot. Verify only one succeeds. Test multi-GPU requests, retries, restart and failed deletion without double counting or leaking slots.
- **Scale.** Simulate 20,000 nodes. Measure rollout bursts, retries and stale readiness duration. Expect no writes for unchanged state.
- **[Cluster](../../../test/e2e).** Verify release ordering, rollback, metrics cleanup, version skew and memory compatibility. Measure server cost and p99 setup time against the NRI deadline.
- **[Fake MPS](../../../hack/fake-mps/main.go).** Fail GPU two, lose replies and replay old cleanup during restarts. Check for leaks, double allocation and deletion of live routes.

#### Hardware validation

**Server startup.** On L4 with 620.70.10, sampled server readiness took roughly 85–246 ms. Creation can stall other MPS commands. Keep it off the NRI path and measure p99 under contention before setting deadlines.

**Multi-GPU startup.** On two L4s with 620.70.10, GPU 0 had SM partitions and GPU 1 had none on the same MPS server. MPS reported the GPU 1 client as `ACTIVE`, but the test timed out after five seconds waiting for its first successful CUDA readback. The CUDA 13.5 hotfix is reported to address this issue starting at the [driver versions above](#capability-discovery). Hardware verification is pending.

**Other L4 results.** On one GPU, clients on separate servers completed in both start orders. That experiment tested MPS behavior outside the supported placement policy. The lab could not start cgroup memory accounting, and a client exceeded its memory limit. Repeat through the full NRI path with accounting active before enabling compute fractions.

Qualify each supported driver branch for first-partition isolation, SM reclaim and multi-GPU startup. Record GPU, chunks, driver, CUDA, runtime, toolkit and MPS flags.

| Risk | Required evidence | If it fails |
|---|---|---|
| Multi-GPU startup | On one server, partition GPU 0 only. Start an unpartitioned client on GPU 1. Verify a 4 MiB write and readback and successful exit within the test timeout. Swap GPUs and repeat. | Exclude the build and retain per-call CUDA timings and MPS logs. |
| Memory limits | Verify per-cgroup limits for each of the four routes. Exercise separate GPUs under one daemon. | Block the failing configuration. |
| SM isolation | Test the first partition with attached clients on the same and different server/GPU pairs. Create additional partitions under load. Reject deletion with attached clients or namespace references. | Exclude unsafe builds. |
| Placement | Exercise memory-only versus compute in both arrival orders for each mode, including identical mode strings, direct binds and partial multi-GPU fits. Verify separation and reuse after cleanup. | Block conflicting starts. |
| GPU reuse | Delay the first CUDA context until after a drain begins. Verify an empty client list cannot allow a premature switch. Test timeouts and other GPUs under load. | Keep the affected GPU blocked. |
| Context capacity | Verify client limits per server and GPU, including multi-process jobs. Measure idle server memory on allowed and excluded GPUs and under peak server count. | Adjust memory headroom or reduce supported density. |
| Reclaim | Verify borrowing between SM workloads, safe reclaim on first attachment and no lending with an idle context. Verify lending resumes after the last context is destroyed. | Exclude unsafe configurations. |
| CUDA Graphs | Compare graph replay and regular launches under contention. Check that graphs stay on base chunks. | Block unsupported combinations. |
| Startup | Measure p99 from creation through readiness for concurrent, multi-GPU and cold starts. Include live partition creation, command stalls and NRI timeouts. | Move slow setup outside the callback. |
| Bypass | Test both selectors across processes and GPUs with conflicting variables and alternate sockets. | Reject unsafe routing. |
| Weighted turns | Compare 1–4% acceptance and latency under default and `long`. Test 99%, 50/25, idle redistribution, and 100 one-point servers where supported. | Reject configurations that cannot enforce the advertised range. |
| Server crash | Fail one of two busy servers. Verify only its clients restart, including an early retry while its pipe is missing. | Block rollout if any client runs without enforcement or the healthy server is disrupted. |
| Daemon and supervisor crashes | Crash the control daemon and `mpsd` separately under load. Test daemon survival and resumed supervision without duplicate startup. Verify cleanup and restart ordering on R620 and R630. | Keep unverifiable routes blocked. |
| Runtime failure | Verify memory caps on all four routes. Disconnect `fractiond` before and during creation. Test failure between NRI verification and CUDA attachment. | Exclude unsafe configurations. The [audit](../../../fractioning-manager/fractiond/internal/audit/detector.go) runs after launch. |

### Graduation Criteria

Verify the placement contract against KAI before rollout. Keep API units, reservations and coexistence rules stable across release stages. Expand rollout only after both modes pass hardware, recovery, write isolation and scale tests and local health checks match existing Pod readiness.

## Alternatives

| Choice | Benefit | Cost |
|---|---|---|
| **Prefer direct publication by `mpsd`** | Distributes checks and writes across nodes. No central watch for compute updates. | Requires restricted Node access and local health checks. A crash can leave stale status. |
| Operator publishes Node conditions and capacity | Retains existing Pod health checks and can detect a failed publisher. | Requires an internal `gpu-fractioning.nvidia.com/compute-probe` Node annotation from `mpsd`. The operator watches updates and rejects stale Pod UIDs or MPS generations. |

| Allocation timing | Benefit | Cost |
|---|---|---|
| **Prefer early weighted preparation with on-demand fallback** | Overlaps server startup with Pod startup and handles a late watch. | Requires Pod watch access and deduplication. |
| On demand only | Removes the preparation watch. | Every cold server start risks a failed creation attempt and kubelet backoff. |
| Pod watch with read-only lookup | Keeps provisioning out of the callback. | A missing allocation must wait for the watch or a separate reconciliation pass. |

We ruled out running the MPS CLI in `fractiond`. It would avoid a local RPC, but would add NVIDIA tooling to the [minimal plugin image](../../../fractioning-manager/fractiond/build/Dockerfile) and split responsibility for MPS recovery across both daemons.

## Appendix

### Open integration questions

1. **KAI placement.** Can KAI cap weighted containers per node before binding, counting each multi-GPU container once? With two shared servers, the ceiling is 125. What capacity information does KAI need?
2. **Mode availability.** Should nodes without SM partition support offer weighted time-slicing if verified? The current `ComputeReady` contract requires both modes.
3. **Memory headroom.** How much memory should be held back for MPS server contexts? Measure per GPU and server count.
4. **Local recovery.** What timeout and retry budget keeps NRI callbacks short when preparation is delayed? How should persistent failures be surfaced after binding?

### Implementation issues to open

After design review, file and link these work items under #157 before closing #163.

1. Qualify the hardware and runtime, including the daemon-wide time policy. Publish shared parser fixtures and test the Node API with KAI.
2. Implement admission, local health checks, restricted Node writes, discovery, ownership transfer and cleanup.
3. Track MPS lifecycle, routing and NRI recovery in [#201](https://github.com/kai-scheduler/gpu-fractioning/issues/201).
4. Add allocation metrics, cluster tests and rollout documentation.
