<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU compute fractions design

**Draft for Alpha review** · [Design #163](https://github.com/kai-scheduler/gpu-fractioning/issues/163) · [Feature #157](https://github.com/kai-scheduler/gpu-fractioning/issues/157) · [KAI proposal #2519 at b4078df](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#gpu-fractioning-contract)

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
      - [Conditional MemoryReady for separate nodes](#conditional-memoryready-for-separate-nodes)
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
  - [Question for the NVIDIA MPS team](#question-for-the-nvidia-mps-team)
  - [Questions for KAI Scheduler](#questions-for-kai-scheduler)
  - [Implementation issues to open](#implementation-issues-to-open)
<!-- /toc -->

## Summary

Workloads can request GPU memory and select a sharing mode today. This proposal adds per-GPU compute requests for streaming multiprocessor (SM) chunks or weighted time slices.
KAI accounts for requests. Each `mpsd` Pod publishes readiness and capacity directly on its own Node and enforces assignments through NVIDIA Multi-Process Service (MPS).
`metricsd` exposes [allocated compute per GPU](#monitoring) as `gpu_fractioning_gpu_compute_allocated_portion` with a [configurable name](#metric-name-override).

## Motivation

[Memory caps and socket selection](../../../fractioning-manager/fractiond/internal/plugin.go#L486) alone cannot reserve SMs for inference or give training a longer turn.

### Goals

Preserve memory-only behavior, verify every assignment before startup and report reservations separately from utilization.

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
- With no new keys, keep today's behavior. Otherwise require memory and an explicit compute request.
  Reject blank, unknown or disabled modes, limit-only input, limits below requests and user-supplied `shareable`.
  `fractiond` verifies `shareable` against the table.
- Check the [63-character annotation name limit](https://kubernetes.io/docs/concepts/overview/working-with-objects/annotations/) before mutation.
  With the default prefix, `request` allows a 33-character container name but `shareable` allows only 31.

#### Node status and capacity

Today the [operator](../../../operator/internal/controller/gpufractioningconfig_controller.go#L435) publishes `Ready`.
On managed NVIDIA nodes, the local `mpsd` Pod takes over `Ready` and publishes `ComputeReady` and `sm-chunks-per-gpu`. Add [`MemoryReady`](#conditional-memoryready-for-separate-nodes) only if MPS requires separate nodes for memory-only and compute Pods.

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
The count is reservable capacity per GPU, independent of current usage.

##### Conditional MemoryReady for separate nodes

[MPS v3](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#features) can enable memory accounting and context sharing together. [Test coexistence](#hardware-validation) in both start orders. If only same-GPU mixing fails, KAI must separate the workloads by GPU. No extra Node condition is needed in that case.

If both workload types work independently but cannot coexist even on different GPUs on one node, introduce **`gpu-fractioning.nvidia.com/MemoryReady`** in `Node.status.conditions[]`. In this configuration, `mpsd` publishes both workload conditions according to the node’s assigned role and local health. `Ready` remains the common daemon health check. `MemoryReady` controls **memory-only placement**. Compute Pods still require working memory limits.

| `Ready` | `MemoryReady` | `ComputeReady` | Eligible workloads when separate nodes are required |
|---|---|---|---|
| True | True | False | Memory-only Pods |
| True | False | True | Compute Pods with memory limits |
| True | False | False | None, including during a role change |
| True | True | True | None. Conflicting roles. |
| False | Any | Any | None |

Missing or unknown conditions block placement under this policy. A compute failure cannot switch a node to memory-only use. Set both workload conditions to `False` and drain existing workloads before changing roles. Enable separation only after KAI supports these rules. Older schedulers accept memory-only Pods based on `Ready` alone.

##### Candidate ComputeReady reasons

**Provisional.** Use `status` for placement, `reason` for classification and `message` for details.

| Status | Candidate reason | When it applies |
|---|---|---|
| `True` | `ComputeFractionsSupported` | The node is ready for both compute modes. |
| `False` | `GPUDriverVersionUnsupported` | The NVIDIA driver is older than r620. |
| `False` | `CUDAVersionUnsupported` | The CUDA driver API is below 13.5. |
| `False` | `GPUArchitectureUnsupported` | A GPU lacks a required compute capability. |
| `False` | `MIGEnabled` | An assignable GPU has MIG enabled. |
| `False` | `HeterogeneousGPUs` | Chunk counts differ where equality is required. |
| `False` | `SMSharingDisabled` | The installation disables SM sharing. |
| `False` | `RuntimeUnsupported` | The runtime cannot require the NRI plugin. |
| `False` | `ChunkDiscoveryFailed` | An assignable GPU lacks a valid chunk count. |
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

For GPUs with 16, 16, 12 and 12 chunks, assume all other checks pass.

| Policy | Benefit | Cost |
|---|---|---|
| **Prefer equal counts** per [KAI Alpha](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#capability-discovery) | The advertised count matches every GPU on the node. | Remove the count and set `ComputeReady=False` (`HeterogeneousGPUs`). Both modes become unavailable. |
| Publish the minimum across all assignable GPUs | Keep both modes eligible. KAI safely reserves up to 12 per GPU without a UUID map. | Only 48 of 56 chunks are schedulable. Equal counts do not imply equal performance. Requires KAI agreement. |

Both options preserve memory readiness. Validate borrowing of any unadvertised capacity before promising it.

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
2. **Compute.** Each [MPS start](../../../fractioning-manager/mpsd/internal/supervisor.go) invalidates prior results. Check driver ≥ r620, CUDA driver API ≥ 13.5 and MIG off via NVML. Require `supportSmSharing` and a qualified configuration. Compute failures alone leave [r615 memory support](../../../pkg/driverinfo/driver.go) intact.
3. **Capacity.** Match MPS `device list` by UUID to all assignable GPUs. Require positive `Total Chunks` per device and apply the [mixed GPU policy](#nodes-with-different-chunk-counts).
4. **Publish.** On daemon or compute failure, set `ComputeReady=False` with a reason and remove the count. After recovery, write the count, recheck `Ready=True` and the MPS generation, then publish `ComputeReady=True` last. Use resource-version preconditions, preserve unrelated fields and skip unchanged writes. Retry conflicts with jittered backoff.

Withdraw compute readiness and drain before changing capacity. Unexpected changes block new allocations pending drain and revalidation.

### Container creation and MPS object ownership

Keep both DaemonSets. The proposed transport is a private Unix socket in a dedicated `hostPath` directory shared by the two daemon Pods on each node. Keep it outside workload mounts.
`fractiond` sends typed `Ensure`, `Release` and `Reconcile` requests to `mpsd` over this socket. As the MPS supervisor, `mpsd` can serialize resource changes and coordinate recovery after a restart. It rejects raw commands.

**Open decision.** Can preparation begin after binding, before the Node Resource Interface (NRI) create callback? Measure setup latency under concurrent starts before choosing between early preparation and synchronous setup. In either case the callback must return promptly and reject an unverified allocation.

1. In the [create callback](../../../fractioning-manager/fractiond/internal/plugin.go#L460), validate compute keys before memory defaults or early returns. Require valid memory, policy and distinct assigned GPUs even on direct binds. Accept UUIDs, qualified CDI names and unambiguous indices. Reject wildcards.
2. Key allocations by Pod UID and container name, plus GPU UUID for partitions. Bind operations to runtime container ID and MPS generation. Hash identities into stable names. Reuse verified matches and reject conflicting attempts.
3. Verify **every** GPU before [injecting](../../../fractioning-manager/fractiond/internal/injection/injection.go) the client directory at `/tmp/nvidia-mps`. Set `CUDA_MPS_PIPE_DIRECTORY` accordingly. Preserve memory and device injection.
4. On [`StopContainer`](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go#L120) or fallback `RemoveContainer`, confirm exit and detach. Clear assignments before deleting namespaces and partitions, or delete the dedicated server. Ignore stale releases and reject replacements pending cleanup.

### MPS enforcement

#### SM sharing

On the existing `shared` server, run `sm-partition create` per GPU with the [parsed settings](#compute-units-and-parsing).
Require `sm-partition list --all` to show `created` with the correct policy. If the first client must attach to advance from `configured`, this design cannot guarantee enforcement before startup.

##### SM partition selection

| Approach | Benefit | Cost or risk |
|---|---|---|
| Inject `CUDA_MPS_SM_PARTITION` with the IDs returned by MPS | Reuses the default socket and avoids namespace setup | Every process must preserve the mapping. A launcher can clear or replace it. |
| **Prefer one MPS namespace per container** | [Server assignments take precedence](https://docs.nvidia.com/deploy/mps/620/mpsv3-namespaces.html) for every connected process on each mapped GPU. No extra server. | Requires a private mount and cleanup. Clients must detach before assignment changes. |

Use `namespace set` before attachment. Verify each device mapping and mount only `shared/<namespace>`.
Memory-only SM clients retain `shared/default` subject to the coexistence test.

#### Weighted time-slicing

Create one server per requesting container restricted to its assigned UUIDs.
For `"0.29"`, run `server set <name> --timeslice-pct=29` and verify the weight and device list before attaching clients.
[MPS scales turn length](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#weighted-timeslicing) and can reject turns below the device minimum.
An unset weight uses the base duration. This cannot enforce KAI’s expected leftover split.
Separate placement protects weighted jobs but reduces scheduling flexibility. Mixing improves placement options but requires KAI to accept best-effort competition.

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
- Use one writer per Node. During a drained upgrade, stop operator writes and clear stale fields before enabling local publication. Recreate clients with isolated pipe mounts and verify memory caps.
- Before downgrade or disabling compute, withdraw compute readiness, drain compute Pods and remove the count. For rollback, stop local writes before returning `Ready` to the operator. On deselection or uninstall, the operator removes owned fields after the local writer stops.

### Monitoring

[`metricsd`](../../../fractioning-manager/metricsd/internal/metrics/exporter.go) exports the [configurable Prometheus gauge](#metric-name-override) `gpu_fractioning_gpu_compute_allocated_portion` once per shared GPU with labels `gpu_uuid` and `mode`. Values range from 0 to 1. A value of `0.75` means 75% of compute capacity is allocated, even when the GPU is idle.

| Mode | Sum verified requests on that GPU | Example |
|---|---|---|
| `sm-sharing` | Divide reserved chunks by the GPU’s physical chunk count. | 12 of 16 chunks → `0.75` |
| `time-slicing` | Divide allocated weight points by 100. | 25 + 50 points → `0.75` |

Extend the [container mapping](../../../fractioning-manager/common/mapping/fsstore/record.go) with verified allocations and capacity. Count each allocation once per GPU. Exclude limits and borrowed capacity. Report zero for memory-only sharing and omit stale or unknown values until resync. Keep existing per-Pod metrics unchanged.

### Test Plan

- **Parsing.** Share fixtures for modes, defaults, boundaries, key lengths, device formats and admission mutations.
- **Metrics.** Verify per-GPU totals in both modes, idle and memory-only workloads, release and resync. Test default, custom, blank, invalid and duplicate names through the operator and exporter.
- **Publication.** Test stale generations, sidecar failures, concurrent updates and writer handoff. Reject cross-node or unrelated writes. Crash `mpsd` during publication and interrupt API access.
- **Conditional readiness.** Verify unchanged memory placement without `MemoryReady` by default. With separate nodes, test every [placement combination](#conditional-memoryready-for-separate-nodes), missing conditions, compute failures and role changes during drain.
- **Scale.** Simulate 20,000 nodes. Measure rollout bursts, retries and stale readiness duration. Expect no writes for unchanged state.
- **[Cluster](../../../test/e2e).** Verify release ordering, rollback, metrics cleanup, version skew and memory compatibility. Measure server cost and p99 setup time against the NRI deadline.
- **[Fake MPS](../../../hack/fake-mps/main.go).** Fail GPU two, lose replies and replay old cleanup during restarts. Check for leaks, double allocation and deletion of live routes.

#### Hardware validation

Datacenter testing is pending. Record GPU, chunks, driver, CUDA, runtime, toolkit and MPS flags.

| Risk | Required evidence | If it fails |
|---|---|---|
| Same node, separate GPUs | Run a memory-only Pod on GPU A and a compute Pod on GPU B under one MPS daemon. Test both start orders and each compute mode. Verify CUDA work, memory caps on both Pods and the compute policy. | If each workload passes alone, require [separate nodes with MemoryReady](#conditional-memoryready-for-separate-nodes). Otherwise keep compute disabled. |
| Same GPU, same mode | Repeat on one GPU in both orders for each mode. Check [live partition changes](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#sm-partitions), full reservation and unpartitioned client access ([reported failure](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4982477390)). | Require GPU separation if only mixing fails. |
| Reclaim | Test all three SM policies. Restart an owner during borrowing. In-flight work finishes and the reservation returns without client cooperation. | Block SM support. |
| Bypass | Test both selectors across processes and GPUs with conflicting variables and alternate sockets. | Reject unsafe routing. |
| Weighted turns | Test 1%, 29%, 99%, 50/25, idle redistribution, 100 one-point servers and 70 points against unweighted clients. Set base policy before creating `shared`. | Agree on minima, concurrency and mixing before rollout. |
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

### Question for the NVIDIA MPS team

On r620 or later, can one MPS v3 daemon enforce per-container GPU memory limits for both a memory-only workload and a workload requesting compute on the same GPU, regardless of which starts first?

- **SM sharing.** Can we create a partition while an unpartitioned client is active? Can an unpartitioned client join after a partition exists without reducing the reserved SMs?
- **Weighted time-slicing.** Can an unweighted client coexist with a weighted server, and how is its share determined?

If either combination is unsupported, is separating workloads onto different GPUs under the same daemon sufficient, or must they run on separate nodes?

### Questions for KAI Scheduler

1. **Node API.** Can we finalize `ComputeReady`, `sm-chunks-per-gpu` and the [mixed-count policy](#nodes-with-different-chunk-counts)?
2. **Binding.** When are GPU assignments final and visible so gpu-fractioning can safely start preparing allocations?
3. **Coexistence.** Can KAI separate incompatible workloads by GPU in either arrival order? If separate nodes are required, how will KAI and `mpsd` agree on node roles and activate the [`MemoryReady` rules](#conditional-memoryready-for-separate-nodes)?
4. **Failure recovery.** Who handles a failed allocation after binding? When should a retry on the same node give way to rescheduling, and who triggers it?

### Implementation issues to open

After design review, file and link these work items under #157 before closing #163.

1. Qualify the hardware and runtime. Resolve the KAI questions and publish shared parser fixtures.
2. Implement local health checks, restricted Node writes, discovery, ownership transfer and cleanup.
3. Implement MPS lifecycle, both routing modes and NRI recovery.
4. Add allocation metrics, cluster tests and rollout documentation.
