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
      - [Candidate ComputeReady reasons](#candidate-computeready-reasons)
    - [Allocation example](#allocation-example)
    - [Nodes with different chunk counts](#nodes-with-different-chunk-counts)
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
  - [Questions for KAI Scheduler](#questions-for-kai-scheduler)
  - [Implementation issues to open](#implementation-issues-to-open)
<!-- /toc -->

## Summary

A fractional GPU workload could reserve streaming multiprocessor (SM) capacity or request weighted time slices.
**KAI accounts for requests. gpu-fractioning enforces the assignment through NVIDIA Multi-Process Service (MPS).**
With the proposed [single condition](#alternatives), both modes must pass [hardware and runtime tests](#hardware-validation) before the node advertises support.

## Motivation

Today [fractiond](../../../fractioning-manager/fractiond/internal/plugin.go#L486) sets memory limits and selects a shared or default socket.
An inference service and a training job can request the same memory yet need fixed SMs and longer turns respectively.

### Goals

Advertise reliable capacity, enforce requests on every assigned GPU before startup, preserve memory-only behavior and distinguish allocations from utilization.

### Non-Goals

Alpha excludes compute quota and fair share, live resizing, unequal requests across GPUs, AMD and Multi-Instance GPU (MIG) compute fractions, and Dynamic Resource Allocation.

## Proposal

| Owner | Responsibility |
|---|---|
| KAI admission | Validate the single fractional container in `NvFractions` mode, derive `shareable` and freeze compute keys at Pod creation. |
| KAI scheduler and binder | Track requests and releases per GPU. Bind only when memory, mode and compute fit. |
| `mpsd` and operator | Publish device capacity and readiness. |
| `fractiond` and `mpsd` | Verify assignments and manage MPS objects. |
| `metricsd` | Report allocations for monitoring only. |

### Limitations, Risks, and Mitigations

Live partition changes, mixed workloads and missed container launches can invalidate guarantees.
Withhold support until the [validation plan](#hardware-validation) demonstrates safe behavior.

## Design Details

### API

Use Pod annotations and Node data. No new CRD, scheduler RPC or BindRequest field is needed.

#### Pod request and binding

The `worker` container requests two chunks and can use up to four per GPU.

```yaml
metadata:
  annotations:
    nvidia.com/container.worker.gpu-memory.request: "8Gi"
    nvidia.com/container.worker.gpu-compute.mode: sm-sharing
    nvidia.com/container.worker.gpu-compute.request: "2"
    nvidia.com/container.worker.gpu-compute.limit: "4"
```

KAI admission adds `nvidia.com/container.worker.gpu-compute.shareable: "true"`.
The binder writes `nvidia.com/container.worker.gpus.devices` and translates legacy `gpu-fraction` or `gpu-memory` into a memory request.
`gpu-fraction-num-devices` repeats the same request on each assigned GPU.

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

The operator publishes one value for all GPUs on a node. The proposed keys extend the existing `Ready` condition.

```yaml
metadata:
  annotations:
    gpu-fractioning.nvidia.com/sm-chunks-per-gpu: "8"
status:
  conditions:
    - {type: gpu-fractioning.nvidia.com/Ready, status: "True", reason: AllDaemonsReady}
    - {type: gpu-fractioning.nvidia.com/ComputeReady, status: "True", reason: ComputeFractionsSupported}
```

Memory-only Pods require `Ready=True`. Compute Pods require both conditions to be `True`.
A missing or unknown required condition blocks placement. KAI also rejects SM placement without a valid positive count.

##### Candidate ComputeReady reasons

**For review.** All `ComputeReady` reason names, including the example above, are provisional.
Use `status` for placement. The operator would publish one machine-readable `reason` and put diagnostic details in `message`.
Only `True` permits new compute work. The operator removes the chunk count when it withdraws readiness.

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
| `False` | `ComputeProbeFailed` | The probe reported a failure without a more specific reason. |
| `False` | `DaemonsNotReady` | A required node daemon is unhealthy. |
| `False` | `MPSRecovering` | MPS restarted and recovery is still in progress. |
| `False` | `ReconciliationFailed` | The node could not reconcile MPS state with live containers. |
| `False` | `CapacityChanged` | Capacity changed and the node needs draining and revalidation. |
| `Unknown` | `ProbePending` | The first probe has yet to complete. |
| `Unknown` | `ProbeStale` | The result belongs to an earlier daemon Pod or MPS generation. |
| `Unknown` | `ProbeUnavailable` | The operator cannot obtain a probe result. |

Two decisions remain open.

- **Missing evidence.** Should the last three reasons use `Unknown` to distinguish missing evidence from a failed check, or use `False` for all three? Both choices block new compute work.
- **Names.** Prefer the [existing constant](../../../operator/internal/common/daemonmgr/status.go) `GPUDriverVersionUnsupported` over `DriverVersionUnsupported`. Could the existing `ComponentNotReady` also cover daemon health, or is `DaemonsNotReady` clearer?

#### Allocation example

**KAI alone** checks `sum(requests) ≤ capacity` per GPU. Each GPU has one mode and either the advertised chunks or 100 points.
Limits, burst and memory-only containers add no compute charge.

A job needs two chunks on each of two GPUs. A has three free, B has one free and two releasing.
KAI can plan placement but waits for release before binding. If MPS still holds B’s old partition, roll back A and reject creation.

#### Nodes with different chunk counts

For GPUs with 16, 16, 12 and 12 chunks, assume all other checks pass.

| Policy | Benefit | Cost |
|---|---|---|
| **Prefer equal counts** per [KAI Alpha](https://github.com/kai-scheduler/KAI-Scheduler/blob/b4078df126895266c2b1dda50fc428fd4d182422/docs/developer/designs/gpu-compute-fractions/README.md#capability-discovery) | The advertised count matches every GPU on the node. | Remove the count and set `ComputeReady=False` (`HeterogeneousGPUs`). Both modes become unavailable. |
| Publish the minimum across all assignable GPUs | Keep both modes eligible. KAI safely reserves up to 12 per GPU without a UUID map. | Only 48 of 56 chunks are schedulable. Equal counts do not imply equal performance. Requires KAI agreement. |

Both options preserve memory readiness. Validate borrowing of any unadvertised capacity before promising it.

### Capability discovery

1. At [MPS exit or restart](../../../fractioning-manager/mpsd/internal/supervisor.go), `mpsd` immediately refuses compute setup and invalidates the previous probe. Each start gets a new generation.
   Check the driver (≥ r620), CUDA driver API (≥ 13.5) and MIG mode (off) through NVML.
   Require `supportSmSharing` and a [validated configuration](#hardware-validation).
   Keep the [r615 memory baseline](../../../pkg/driverinfo/driver.go).
2. Match MPS `device list` entries by physical UUID against local inventory. Require positive `Total Chunks` for every assignable GPU.
   A missing count disables both compute modes. Complete recovery with `fractiond` before accepting compute work.
3. `mpsd` patches an internal Node annotation `gpu-fractioning.nvidia.com/compute-probe` with its Pod UID, generation, outcome, reason and proposed count.
   Give the [operator](../../../operator/internal/controller/gpufractioningconfig_controller.go) [watch access to Nodes](../../../operator/charts/templates/clusterrole.yaml#L68). Watch only metadata for nodes with the driver label.
   Reconcile affected nodes on probe or daemon changes even when memory stays healthy.
4. Require `Ready=True`, current healthy daemon Pods and a matching successful probe.
   On failure set `ComputeReady=False` with a reason and remove the count.
   For changes, withdraw readiness, write the count and recheck the probe. Publish `True` last with a resource-version precondition.
   Drain compute Pods before capacity changes. On unexpected changes, block new allocations pending drain and revalidation.
   Preserve unrelated conditions and remove owned fields on deselection or uninstall.

### Container creation and MPS object ownership

`fractiond` sends typed `Ensure`, `Release` and `Reconcile` requests over a private Unix socket.
`mpsd` serializes MPS changes. It never accepts raw commands.

1. In the Node Resource Interface (NRI) [create callback](../../../fractioning-manager/fractiond/internal/plugin.go#L460), detect new keys before memory defaults, early returns and `failOpen`.
   Require valid memory annotations, a matching policy and a ready local MPS generation, even on direct binds.
   Resolve UUIDs, qualified CDI names or unambiguous indices to distinct assigned devices. Reject missing, wildcard, duplicate or unknown devices.
2. `Ensure` identifies the allocation by Pod UID and container name, plus the device UUID for each SM partition.
   Bind each operation to the runtime container ID and MPS generation. Hash these identities into stable, MPS-safe names.
   Reuse identical verified state. Reject conflicting or overlapping live attempts.
3. Apply and verify the policy on **every** device. Only then return a client pipe for [injection](../../../fractioning-manager/fractiond/internal/injection/injection.go).
   Preserve memory and device injection. Mount the client directory at `/tmp/nvidia-mps` and set `CUDA_MPS_PIPE_DIRECTORY` to that path.
4. Use [`StopContainer`](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go#L120) to trigger cleanup after confirmed exit and client detach. `RemoveContainer` is a fallback.
   If cleanup is pending, reject the replacement within the NRI deadline so kubelet can retry.
   Ignore stale `Release` calls. Clear assignments before deleting the namespace and partitions, or delete the dedicated server.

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

- **Fail closed.** Reject invalid or unenforceable compute requests even with `failOpen=true`. Preserve memory-only error handling.
  Set the setup deadline to the [negotiated NRI timeout](https://github.com/containerd/nri/blob/v0.12.5/pkg/stub/stub.go) minus a measured response margin. Include queueing.
  On expiry cancel setup and return an error. Inspect uncertain outcomes and roll back only this attempt's changes. Retry busy cleanup asynchronously.
- **Recover.** After uncertain creates, NRI `Synchronize` or an MPS restart, compare owned objects with a complete runtime snapshot.
  Include in-flight creates and collect only confirmed orphans. Missing ownership evidence blocks deletion.
  Use the [runtime stop path](../../../fractioning-manager/fractiond/internal/audit/cri_stopper.go) for lost enforcement. Verify routes before restoring readiness.
  Kubelet retries on the bound node. Permanent failures require intervention.

### Security

- Limit the control socket to authenticated daemon peers outside the workload mount. Derive paths from verified MPS identities.
  Replace the [memory-only pipe-root mount](../../../fractioning-manager/fractiond/internal/injection/injection.go#L110) with an isolated default endpoint before enabling mixed use.
  Namespace selection alone cannot prevent bypass.
- KAI admission must protect compute keys and binder assignments against mutation and alternate binding.
  Keep `fractiond` tokenless. Only trusted node agents may manage MPS.
- **Proposed runtime guard, subject to KAI agreement.** On compute Pods, admission adds
  `required-plugins.noderesource.dev/container.worker: '["gpu-fractioning"]'` for the example above.
  Preserve existing requirements, protect the key and prohibit missing-plugin exemptions.
  The [NRI validator](https://github.com/containerd/nri/blob/v0.12.5/plugins/default-validator/default-validator.go#L239) must be enabled in the deployed runtime.
  Plugin presence alone cannot prove enforcement. Test disconnects and timeouts before enabling a runtime.

### Configuration

Upgrade scheduling before admission accepts new keys. Match annotation prefixes and the [registered plugin name](../../../fractioning-manager/fractiond/internal/plugin.go#L36).
On nodes enabling compute, the cluster administrator drains clients with exposed pipe mounts and verifies memory caps after recreation on isolated mounts.
Old nodes lack the condition, so compute Pods wait. Old KAI rejects unknown keys.
Withdraw readiness and drain compute workloads before downgrade or disabling sharing.

### Monitoring

Propose `gpu_fractioning_gpu_compute_allocated_ratio{gpu_uuid,mode}` in [metricsd](../../../fractioning-manager/metricsd/internal/metrics/exporter.go).
For each shared GPU, divide verified requested chunks by physical chunks, or requested points by 100.
With a scheduling minimum of 12, a full reservation on a 16-chunk GPU reads `12/16 = 0.75`.
Count idle owners once, exclude burst, emit zero for known memory-only sharing and drop stale series.
Rebuild the [metrics mapping](../../../fractioning-manager/common/mapping/fsstore/record.go) from runtime and MPS state on resync. Omit unknown values.
Shared MPS lacks per-client utilization. Report readiness reasons and log device, operation and failure on rejected starts.

### Test Plan

- **Shared fixtures.** Test both modes, absent and blank modes, numeric boundaries, admission mutation, key length, device forms and invalid combinations.
- **Operator.** Cover version boundaries, stale probes, mixed or missing counts, disabled features, publication races and cleanup.
- **[Cluster tests](../../../test/e2e).** Verify placement, delayed release, multi-GPU rollback, gauge cleanup, version skew and memory-only behavior. Measure server cost and p99 setup latency against the NRI deadline.
- **[Fake MPS](../../../hack/fake-mps/main.go).** Fail the second GPU, lose a reply, restart a full-GPU container before removal and replay old cleanup. Verify no leaks, double allocation or deletion of a live route.

#### Hardware validation

Datacenter validation is pending. Record GPU model, chunk count, driver build, CUDA, runtime, toolkit and MPS flags for each tested configuration.

| Risk | Required evidence | If it fails |
|---|---|---|
| [MPS documents active-client restrictions](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html). [One RTX 4060 Ti test](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519#discussion_r4982477390) allowed a second partition but failed an unassigned client. | Create and remove a second live partition. Add a memory-only client in both orders, including full reservation. Existing guarantees hold. | Block SM support. If only mixing fails, require KAI separation in both orders. |
| Reclaim fails | Verify all three SM policies. Restart a container while a neighbor borrows its released chunks. In-flight work completes and the replacement regains its reservation without client cooperation. | Block SM support. |
| A client bypasses its partition | Test both selectors with multiple processes and GPUs, conflicting environment values and alternate sockets. Every client stays within its partition policy. | Reject unsafe routing. |
| Weighted turns diverge from KAI's expectations | Verify 1%, 29%, 99%, relative turns at 50/25, idle redistribution and 100 one-point servers. If mixing is allowed, measure 70 points against unweighted clients. Set base policy before creating `shared` and retest default clients. | Agree on supported minima, concurrency and mixing with KAI before advertising. |
| Runtime bypass or memory regression | Verify memory caps on both routes, daemon bootstrap and memory-only availability. Disconnect `fractiond` before and during creation. Restart MPS under load. Verify no unprotected GPU use. | Exclude the configuration. The [audit](../../../fractioning-manager/fractiond/internal/audit/detector.go) acts after launch. |

### Graduation Criteria

Enable Alpha only for configurations passing every applicable test with both modes.
A failing mode keeps the combined condition false until KAI and gpu-fractioning agree on a narrower contract.

## Alternatives

| Choice | Benefit | Cost |
|---|---|---|
| **Prefer one `ComputeReady` condition** | Matches KAI’s filter | A failure in either mode blocks both |
| Separate mode conditions | One mode can ship independently | Requires new KAI capability checks and skew handling |
| **Prefer `mpsd` via a private socket** | One owner serializes changes and observes daemon restarts | Adds local RPC latency, authentication and version compatibility |
| Run the MPS CLI in `fractiond` | Avoids an extra RPC | Adds driver dependencies to a [scratch image](../../../fractioning-manager/fractiond/build/Dockerfile) and splits lifecycle management |

## Appendix

### Questions for KAI Scheduler

1. Can we freeze the Node keys and [mixed-count policy](#nodes-with-different-chunk-counts)? Should explicit SM limits above advertised capacity block placement?
2. Will KAI separate incompatible clients in both arrival orders? Can it accept best-effort time-slicing without a leftover guarantee?
3. Will KAI admission protect the NRI requirement and reject the runtime’s missing-plugin toleration annotation? Which binder formats and runtime versions must we test together?
4. Who handles permanent failures after binding?

### Implementation issues to open

After design review, file and link these work items under #157 before closing #163.

1. Qualify the hardware and runtime. Resolve the KAI questions and publish shared parser fixtures.
2. Implement discovery, readiness transitions and upgrade cleanup.
3. Implement MPS lifecycle, both routing modes and NRI recovery.
4. Add allocation metrics, cluster tests and rollout documentation.
