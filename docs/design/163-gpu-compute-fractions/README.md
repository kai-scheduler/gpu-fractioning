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
  - [Open decisions for Product and KAI](#open-decisions-for-product-and-kai)
  - [Implementation issues to open](#implementation-issues-to-open)
<!-- /toc -->

## Summary

Workloads can request GPU memory and select a sharing mode today. This proposal adds per-GPU compute requests for streaming multiprocessor (SM) chunks or weighted time slices.
KAI accounts for requests. Each `mpsd` Pod publishes readiness and capacity on its own Node and enforces assignments through NVIDIA Multi-Process Service (MPS).
We propose advertising the minimum reservable SM chunk count across the Node's GPUs. [How memory-only workloads share a GPU with compute workloads](#sm-sharing) remains open.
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

After a daemon crash, Node status can be stale. Require live [local verification](#failure-behavior-and-recovery) on every compute start.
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
The binder writes `nvidia.com/container.worker.gpus.devices` and translates legacy `gpu-fraction` or `gpu-memory` into a memory request.
Apply identical requests to each GPU selected via `gpu-fraction-num-devices`.

#### Compute units and parsing

Parse `gpu-compute.mode` **before** the numbers. Only absence defaults to `time-slicing`.
KAI and [fractiond's parser](../../../fractioning-manager/fractiond/internal/annotations/annotations.go) must agree on these cases.

| Mode | `request` per GPU | `limit` | KAI sets `shareable` | MPS settings |
|---|---|---|---|---|
| `sm-sharing` | `r` whole chunks | `r` | `"false"` | `--chunks=r --max-chunks=0` |
| `sm-sharing` | `r` whole chunks | `l > r` | `"true"` | `--chunks=r --max-chunks=l` |
| `sm-sharing` | `r` whole chunks | Omitted | `"true"` | `--chunks=r --max-chunks=unlimited` |
| `time-slicing` | `0.01`–`0.99`, at most two decimal places | Forbidden | Absent | `"0.29"` → `--timeslice-pct=29` |

- A chunk is the smallest SM partition unit. Both SM values are positive integers. The limit caps **total** chunks.
  Pass `--shareable` as admitted. A partition can lend only when shareable and free of attached clients. [MPS defines](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#sm-partitions) `--max-chunks=0` as disabling borrowing.
- Convert decimal digits directly to integer percentage points. `"0.5"` and `"0.50"` both mean 50.
  Reject excess precision, overflow and fractional chunks. `"2"` requires explicit SM mode.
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
    gpu-fractioning.nvidia.com/sm-chunks-per-gpu: "7"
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
Publish **reservable chunks per GPU**. For each assignable GPU, take MPS `Total Chunks` minus any chunks set aside for [memory-only clients](#sm-sharing). Publish the [minimum](#nodes-with-different-chunk-counts) of those results. Never subtract running compute requests or add borrowed chunks. The example assumes 8 physical chunks and 1 set aside, leaving 7. No reservation size has been agreed.

##### Candidate ComputeReady reasons

**Provisional.** Use `status` for placement, `reason` for classification and `message` for details.

| Status | Candidate reason | When it applies |
|---|---|---|
| `True` | `ComputeFractionsSupported` | The node is ready for both compute modes. |
| `False` | `GPUDriverVersionUnsupported` | The driver build lacks the required SM isolation or borrowing fixes. |
| `False` | `CUDAVersionUnsupported` | The CUDA driver API is below 13.5. |
| `False` | `GPUArchitectureUnsupported` | A GPU lacks a required compute capability. |
| `False` | `MIGEnabled` | An assignable GPU has MIG enabled. |
| `False` | `SMSharingDisabled` | The installation disables SM sharing. |
| `False` | `RuntimeUnsupported` | The runtime cannot require the NRI plugin. |
| `False` | `ChunkDiscoveryFailed` | An assignable GPU lacks a valid positive reservable count. |
| `False` | `GPUInventoryMismatch` | MPS and the local inventory disagree on GPU identities. |
| `False` | `ComputeProbeFailed` | A local check failed without a more specific reason. |
| `False` | `DaemonsNotReady` | A required node daemon is unhealthy. |
| `False` | `MPSRecovering` | MPS restarted and recovery is still in progress. |
| `False` | `ReconciliationFailed` | The node could not reconcile MPS state with live containers. |
| `False` | `CapacityChanged` | Capacity changed and the node needs draining and revalidation. |
| `Unknown` | `ProbePending` | The first probe has yet to complete. |
| `Unknown` | `ProbeStale` | The result belongs to an earlier daemon Pod or MPS generation. |
| `Unknown` | `ProbeUnavailable` | `mpsd` cannot obtain a local check result. |

For review, should missing evidence use `Unknown` or `False`? Could [`ComponentNotReady`](../../../operator/internal/common/daemonmgr/status.go) cover `DaemonsNotReady`?

#### Allocation example

KAI checks `sum(requests) ≤ capacity` per GPU in one mode (chunks or 100 points). Limits, borrowing and memory-only Pods add no compute charge.

A job needs two chunks per GPU. A has three free. B has one free and two releasing. Bind only after release. If MPS still holds B’s partition, undo setup on A and reject startup.

#### Nodes with different chunk counts

**Proposed, pending KAI agreement.** Keep `ComputeReady=True` when counts differ but all are positive and other checks pass. [KAI Alpha](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#capability-discovery) assumes equal counts. Publishing the minimum preserves a single value per Node. Requiring equal counts would disable both modes even for a one-chunk difference.

For GPUs with 8 and 9 physical chunks, setting aside 1 on each leaves 7 and 8. Advertise 7 for both. KAI can reserve 14 of the 15 remaining chunks. If any count is missing or nonpositive, withhold the annotation and set `ComputeReady=False`. Memory readiness is independent.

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
2. **Compute.** Each [MPS start](../../../fractioning-manager/mpsd/internal/supervisor.go) invalidates prior results. Check the full driver version, CUDA driver API ≥ 13.5 and MIG off via NVML. Require `supportSmSharing` and a qualified r620 or later build that passes the [SM isolation and reclaim tests](#hardware-validation). A driver major version alone is insufficient. Compute failures alone leave [r615 memory support](../../../pkg/driverinfo/driver.go) intact.
3. **Capacity.** Match MPS `device list` by UUID to all assignable GPUs. Verify any configured default partition before subtracting its size. Require positive reservable capacity on every GPU before publishing the [minimum](#nodes-with-different-chunk-counts).
4. **Publish.** On daemon or compute failure, set `ComputeReady=False` with a reason and remove the count. After recovery, write the count, recheck `Ready=True` and the MPS generation, then publish `ComputeReady=True` last. Use resource-version preconditions, preserve unrelated fields and skip unchanged writes. Retry conflicts with jittered backoff.

Withdraw compute readiness and drain before changing capacity. Unexpected changes block new allocations pending drain and revalidation.

### Container creation and MPS object ownership

Keep both DaemonSets. The proposed transport is a private Unix socket in a dedicated `hostPath` directory shared by the two daemon Pods on each node. Keep it outside workload mounts.
`fractiond` sends typed `Ensure`, `Release` and `Reconcile` requests to `mpsd` over this socket. As the MPS supervisor, `mpsd` can serialize resource changes and coordinate recovery after a restart. It rejects raw commands.

Start shared servers in `mpsd` before clients attach. Creating a server is asynchronous and can stall other commands. Keep server startup outside the Node Resource Interface (NRI) create callback. For SM requests, allow only per-container partition and namespace setup and verification within the measured callback budget. For weighted requests, prepare the server after binding and before container creation. The trigger is open. Bound the wait, reject unverified starts and clean up abandoned preparations.

1. In the [create callback](../../../fractioning-manager/fractiond/internal/plugin.go#L460), validate compute keys before memory defaults or early returns. Require valid memory, policy and distinct assigned GPUs even on direct binds. Accept UUIDs, qualified CDI names and unambiguous indices. Reject wildcards.
2. Key allocations by Pod UID and container name, plus GPU UUID for partitions. Bind operations to runtime container ID and MPS generation. Hash identities into stable names. Reuse verified matches and reject conflicting attempts.
3. Verify **every** GPU before [injecting](../../../fractioning-manager/fractiond/internal/injection/injection.go) the client directory at `/tmp/nvidia-mps`. Set `CUDA_MPS_PIPE_DIRECTORY` accordingly. Preserve memory and device injection.
4. On [`StopContainer`](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go#L120) or fallback `RemoveContainer`, confirm exit and detach. Clear assignments before deleting namespaces and partitions, or delete the dedicated server. Ignore stale releases and reject replacements pending cleanup.

### MPS enforcement

#### SM sharing

MPS tracks partitions per server and GPU. Once a partition exists, an unpartitioned client on that server cannot create a CUDA context on that GPU. In the reverse order, fixed drivers reject the first partition while an unpartitioned client is attached. Older builds can allow overlapping SM use.

The [KAI proposal](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4999100859) expects memory-only clients to use the remaining SMs. MPS does not assign those SMs automatically. The placement policy is open.

| Memory-only placement | Benefit | Cost |
|---|---|---|
| One default partition per GPU on `shared` | Preserves continuous SM reservations for compute clients in either start order. | Reduces advertised capacity even when unused. Memory-only clients share a fixed pool. |
| Two servers under one node daemon, one for memory-only clients and one for SM partitions | Both servers can span multiple GPUs. Either client type can start first without setting aside chunks. | On a busy GPU the servers take turns. SM reservations hold only during the partitioned server’s turn. This conflicts with KAI’s one-mode-per-GPU policy and continuous SM guarantees. |
| Separate GPUs under the same daemon | Keeps full capacity on compute GPUs. | KAI must enforce separation in both arrival orders. Less placement flexibility. |

If using a default partition, create it on each GPU before clients attach, bind it to `shared/default` and route memory-only SM clients there. Keep borrowing and lending off for this pool initially. Exclude CUDA Graphs with SM load balancing from Alpha. Validate graph workloads with fixed partitions separately.

For each compute container, create a partition per assigned GPU with the [parsed settings](#compute-units-and-parsing). After the first partition, other partitions can remain busy during creation and deletion. Verify `server list` reports `ready` and `sm-partition list --all` reports `created` with the expected policy. Delete only unused partitions after clearing all namespace references.

##### SM partition selection

| Approach | Benefit | Cost or risk |
|---|---|---|
| Inject `CUDA_MPS_SM_PARTITION` with the IDs returned by MPS | Reuses the default socket and avoids namespace setup | Every process must preserve the mapping. A launcher can clear or replace it. |
| **Prefer one MPS namespace per container** | [Server assignments take precedence](https://docs.nvidia.com/deploy/mps/620/mpsv3-namespaces.html) for every connected process on each mapped GPU. No extra server. | Requires a private mount and cleanup. Clients must detach before assignment changes. |

Use `namespace set` before attachment. Verify each device mapping and mount only `shared/<namespace>`.

#### Weighted time-slicing

Set the base time policy before creating any server. Create one server per weighted container restricted to its assigned UUIDs via `--allowed-devices`. For `"0.29"`, set `--timeslice-pct=29` before attaching clients. [MPS scales turn length](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#weighted-timeslicing) and can reject turns below the device minimum. Creation returns before readiness. Verify `ready`, weight and device list before connection.

An unweighted server gets a full base turn. With two busy servers, weights 29 and 100 give the first roughly `29 / 129 ≈ 22.5%` of turn time. Clients on one server split its turn. Idle servers yield time to others. This differs from [KAI’s proposed leftover split](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4950742858). Mixing improves placement flexibility. Separating weighted workloads by GPU avoids competition with full-length turns.

### Failure behavior and recovery

- **Restart.** On MPS exit, `mpsd` blocks setup and withdraws readiness. If `mpsd` itself crashes, stale `True` can persist until restart and API recovery. On restart invalidate stale readiness and recheck all applicable conditions. Persistent failures may strand bound Pods.
- **Fail closed.** `fractiond` rejects compute starts without live verification by the current `mpsd`, even with `failOpen=true`. Preserve memory-only behavior. Budget queueing and response time within the [NRI deadline](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go). On timeout inspect uncertain outcomes, undo only this attempt and retry busy cleanup asynchronously.
- **Recover.** After restart, uncertain creation or NRI `Synchronize`, reconcile against a complete runtime snapshot including in-flight creates. Delete only confirmed orphans. [Stop workloads](../../../fractioning-manager/fractiond/internal/audit/cri_stopper.go) that lost enforcement. Verify routes before restoring readiness.

### Security

- Extend [`mpsd` permissions](../../../operator/charts/templates/daemon-clusterrole.yaml) for Node reads and `nodes/status` patches. Shared RBAC alone cannot limit writes to the caller’s Node and owned fields. Before rollout, verify a safeguard such as admission checks against the caller’s bound Pod identity, including for the existing driver label.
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

Extend the [container mapping](../../../fractioning-manager/common/mapping/fsstore/record.go) with verified allocations and capacity. Count each allocation once per GPU. Exclude limits, borrowed chunks and the default partition. For example, 7 requested chunks on an 8-chunk GPU with 1 set aside yield `0.875` at full schedulable capacity. Report zero for memory-only sharing and omit stale or unknown values until resync. Keep existing per-Pod metrics unchanged.

### Test Plan

- **Parsing.** Share fixtures for modes, defaults, boundaries, key lengths, device formats and admission mutations.
- **Metrics.** Verify per-GPU totals in both modes, idle and memory-only workloads, release and resync. Test default, custom, blank, invalid and duplicate names through the operator and exporter.
- **Publication.** Test stale generations, sidecar failures, concurrent updates and writer handoff. Reject cross-node or unrelated writes. Crash `mpsd` during publication and interrupt API access.
- **Capacity.** For GPUs with 8 and 9 chunks, expect 8 without a default partition and 7 with one chunk reserved per GPU, including after restart. Check that missing or zero capacity blocks compute. Metrics still use each GPU’s physical count.
- **Scale.** Simulate 20,000 nodes. Measure rollout bursts, retries and stale readiness duration. Expect no writes for unchanged state.
- **[Cluster](../../../test/e2e).** Verify release ordering, rollback, metrics cleanup, version skew and memory compatibility. Measure server cost and p99 setup time against the NRI deadline.
- **[Fake MPS](../../../hack/fake-mps/main.go).** Fail GPU two, lose replies and replay old cleanup during restarts. Check for leaks, double allocation and deletion of live routes.

#### Hardware validation

Datacenter testing is pending. Start qualification with mainline 620.92 or later 620.x builds and 630.31 or later 630.x builds for the first-partition and SM reclaim fixes. Verify the behavior on each build before enabling compute. Record GPU, chunks, driver, CUDA, runtime, toolkit and MPS flags.

| Risk | Required evidence | If it fails |
|---|---|---|
| Memory limits | Verify limits per cgroup on both compute paths and for memory-only clients. Test both start orders on one GPU and on different GPUs under one daemon. | Block the failing configuration. |
| SM isolation | Test both start orders. Verify any default partition precedes clients. Reject first partition creation next to an unpartitioned client on the same server. Add and delete unused partitions while neighbors run. Check for overlap on [older builds](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4982477390). | Exclude unsafe driver builds. |
| Separate servers | Run both client types in both start orders on one GPU. Measure turn sharing under contention. Repeat on different GPUs under the same daemon. | Require a default partition or separate GPUs if continuous SM reservations are required. |
| Reclaim | Attach a new fixed partition while its SMs are borrowed. Verify no overlap, no indefinite wait under continuous launches and completion of in-flight work. Test CUDA Graphs with load balancing separately. | Exclude unsupported combinations. |
| Startup | Measure p99 from creation through readiness for concurrent, multi-GPU and cold starts. Include live partition creation, command stalls and NRI timeouts. | Move slow setup outside the callback. |
| Bypass | Test both selectors across processes and GPUs with conflicting variables and alternate sockets. | Reject unsafe routing. |
| Weighted turns | Test 1%, 29%, 99%, 50/25, idle redistribution, 100 one-point servers and 29 points against an unweighted server. | Agree on minima, concurrency and mixing before rollout. |
| Runtime failure | Verify memory caps on both routes. Disconnect `fractiond` before and during creation. Restart MPS under load. | Exclude unsafe configurations. The [audit](../../../fractioning-manager/fractiond/internal/audit/detector.go) runs after launch. |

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

### Open decisions for Product and KAI

1. **Node API.** Can KAI accept `ComputeReady` and the [minimum reservable count](#nodes-with-different-chunk-counts) in `sm-chunks-per-gpu`?
2. **SM guarantees.** Must reservations remain continuous? If so, how many chunks should [the default partition](#sm-sharing) reserve, or should KAI separate GPUs? Otherwise, can KAI allow two servers to take turns on one GPU?
3. **Compute-only requests.** Keep the Alpha memory prerequisite or define how KAI accounts for memory when omitted?
4. **Time-slicing.** Accept [relative server weights](#weighted-time-slicing) for mixed workloads or separate weighted and unweighted workloads by GPU?
5. **Binding.** Which signal reliably identifies assigned GPU UUIDs after binding and before the NRI create callback?
6. **Failure recovery.** Who retries a failed allocation after binding, and when should that component trigger rescheduling?

### Implementation issues to open

After design review, file and link these work items under #157 before closing #163.

1. Qualify the hardware and runtime. Resolve the KAI questions and publish shared parser fixtures.
2. Implement local health checks, restricted Node writes, discovery, ownership transfer and cleanup.
3. Track MPS lifecycle, routing and NRI recovery in [#201](https://github.com/kai-scheduler/gpu-fractioning/issues/201).
4. Add allocation metrics, cluster tests and rollout documentation.
