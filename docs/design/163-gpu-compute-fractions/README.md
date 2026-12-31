<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU compute fractions design

**Design draft** · [#163](https://github.com/kai-scheduler/gpu-fractioning/issues/163) · [KAI #2519](https://github.com/kai-scheduler/KAI-Scheduler/pull/2519) · [MPS integration #201](https://github.com/kai-scheduler/gpu-fractioning/issues/201)

<!-- toc -->
- [Summary](#summary)
- [Motivation](#motivation)
  - [Goals](#goals)
  - [Non-goals](#non-goals)
- [Proposal](#proposal)
- [Design details](#design-details)
  - [Pod API](#pod-api)
  - [Node API](#node-api)
  - [Placement and MPS routing](#placement-and-mps-routing)
  - [Node-local RPC](#node-local-rpc)
  - [Allocation lifecycle](#allocation-lifecycle)
  - [Failure behavior and recovery](#failure-behavior-and-recovery)
  - [Deployment and rollback](#deployment-and-rollback)
  - [Monitoring](#monitoring)
- [Alternatives](#alternatives)
- [Validation and release gates](#validation-and-release-gates)
- [Open integration questions](#open-integration-questions)
<!-- /toc -->

## Summary

Add compute reservations to GPU memory fractions in [KAI NvFractions](https://github.com/kai-scheduler/KAI-Scheduler/blob/098edd1deeef37aebe83f6fbd3629311d88f92cb/docs/developer/designs/gpu-compute-fractions/README.md#gpu-fractioning-contract). KAI decides placement and charges requests. GPU-fractioning enforces each assignment through NVIDIA Multi-Process Service (MPS). **A compute container may start only after every assigned GPU is verified.** The [CUDA attachment gap](#failure-behavior-and-recovery) blocks enablement until verified.

## Motivation

[Current injection](../../../fractioning-manager/fractiond/internal/injection/injection.go#L109-L118) selects an MPS endpoint and preserves memory limits. It cannot reserve streaming multiprocessors (SMs) or give a container its own weighted turn.

### Goals

Preserve memory-only jobs, support either compute mode alongside memory in one container, and report verified allocations per GPU.

### Non-goals

Compute-only requests, live resizing, unequal per-device requests, compute quota or fair share, per-container SM usage, AMD, MIG and DRA compute fractions.

## Proposal

Keep the operator, both DaemonSets and the optional metrics sidecar. No new CRD, scheduler RPC or BindRequest field.

| Owner | Responsibility |
|---|---|
| KAI | Admit compute requests, reserve and release capacity per GPU, assign devices and bind. |
| Operator | Deploy the daemons, admit gpu-fractioning settings, coordinate upgrades and clean up. |
| `fractiond` | Validate runtime input, obtain a verified endpoint through the Node Resource Interface (NRI) callback and report exits. |
| `mpsd` | Publish local capability and own MPS resources, verification and recovery. |
| `metricsd` | Export [allocated compute](#monitoring) separately from utilization. |

## Design details

### Pod API

Use Pod annotations or a Job’s `spec.template.metadata.annotations`. This worker reserves two chunks on each GPU, can borrow two more and never lends its own.

```yaml
metadata:
  annotations:
    nvidia.com/container.worker.gpu-memory.request: "8Gi"
    nvidia.com/container.worker.gpu-memory.limit: "16Gi"
    nvidia.com/container.worker.gpu-compute.mode: "sm-sharing"
    nvidia.com/container.worker.gpu-compute.request: "2"
    nvidia.com/container.worker.gpu-compute.limit: "4"
    gpu-fractioning.nvidia.com/worker.gpu-compute.shareable: "false"
```

**KAI input.** The existing mode determines the units of the new `request` and `limit`. Only an absent mode defaults to `time-slicing`. One fractional container must hold both the compute request and memory fraction. Accept existing memory request or limit and legacy `gpu-fraction` or `gpu-memory`. No whole-GPU companion. Apply the same values on each device selected by `gpu-fraction-num-devices`. Mode alone remains memory-only.

| Mode | Request | Limit | Proposed default `shareable` | MPS settings per device |
|---|---|---|---|---|
| `sm-sharing` | `r` chunks | `r` | `"false"` | `--chunks=r --max-chunks=0` |
| `sm-sharing` | `r` chunks | `l > r` | `"true"` | `--chunks=r --max-chunks=l` |
| `sm-sharing` | `r` chunks | Absent | `"true"` | `--chunks=r --max-chunks=unlimited` |
| `time-slicing` | `0.01`–`0.99` | Forbidden | Forbidden | `"0.29"` → `--timeslice-pct=29` |

Parse chunks as positive decimal `int64` integers using digits only. A limit caps **total** chunks. Parse a time weight as `0.` followed by one or two digits, right-padding to integer points. `0.5` and `0.50` both give 50. Reject zero, overflow, rounding, blank or unsupported modes, limits without requests and limits below requests. Share fixtures with [KAI](https://github.com/kai-scheduler/api/pull/43) and [fractiond](../../../fractioning-manager/fractiond/internal/annotations/annotations.go). Check every generated key against the 63-character name limit. The default request key permits a 33-character container name.

**Proposed lending key.** Use `gpu-fractioning.nvidia.com/<container>.gpu-compute.shareable` because the [merged KAI API](https://github.com/kai-scheduler/KAI-Scheduler/blob/098edd1deeef37aebe83f6fbd3629311d88f92cb/docs/developer/designs/gpu-compute-fractions/README.md#kai--gpu-fractioning-api) reserves `nvidia.com/container.` suffixes. Accept only `"true"` or `"false"` for the SM requester. **GPU-fractioning writes the effective annotation on the Pod** at creation, preserving a user choice or applying the table default. Lending and borrowing are [independent](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#sm-partition-load-balancing). KAI ignores lending.

**Admission.** KAI freezes request and limit but leaves mode mutable. The operator hosts mutating and validating admission webhooks behind a TLS Service. For compute Pods, default missing SM lending and add the required NRI plugin in both modes. Validate final values and protect effective mode, memory, lending and plugin requirements on UPDATE. Reject exemptions, user device assignments and direct `nodeName` placement. Only the configured KAI binder may set `nvidia.com/container.<container>.gpus.devices` and translate legacy memory before binding. Freeze both thereafter. Reject incomplete binder patches and unauthorized binds. Restrict `pods/binding` via RBAC. Match relevant old and new objects, fail closed and preserve memory-only input.

### Node API

KAI reads the built-in Node’s condition statuses. Memory requires `gpu-fractioning.nvidia.com/Ready=True`. Compute also requires `gpu-fractioning.nvidia.com/ComputeReady=True`. Missing, `False` and `Unknown` block compute. **One condition covers both modes.** Memory and compute readiness can coexist. Keep memory available on supported R615+ nodes when only compute checks fail.

```yaml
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

**Capacity.** Confirm this provisional annotation with KAI before rollout. Match every assignable GPU by UUID to MPS `device list`. Publish the minimum positive `Total Chunks` across the node. GPUs with 8 and 9 advertise 8 each. Two 29-chunk L4s advertise 29 each. Different counts alone keep the node eligible. Missing or invalid counts block compute. Never deduct a memory-only pool, subtract requests or count loans. KAI requires a positive count for SM reservations.

**Qualification.** Preserve existing `Ready` checks for the daemon Pods, including the optional sidecar. At startup and on driver, runtime, inventory or MPS changes, verify [cgroup accounting](https://docs.nvidia.com/deploy/mps/620/mpsv3-memory-partitioning.html) for compute. Require CUDA driver API ≥13.5, [Ampere or newer](https://docs.nvidia.com/deploy/mps/620/when-to-use-mps.html), MIG off, `supportSmSharing`, NRI enforcement, the [attachment guarantee](#failure-behavior-and-recovery) and a base time policy qualified for 1% weights. Candidate driver floors are **620.92 on mainline R620** and **630.31 on R630** for isolation, reclaim and multi-GPU startup fixes. Enable only GPU, build, runtime and policy combinations that passed the [release gates](#validation-and-release-gates).

**Provisional reasons.** Use `message` for details. Probe reasons refer to local verification, including the base policy check. No probe annotation or live workload test is required. A confirmed failure takes precedence over missing evidence.

| Status | Reasons |
|---|---|
| True | `ComputeFractionsSupported` |
| False · prerequisites | `GPUDriverVersionUnsupported`, `CUDAVersionUnsupported`, `GPUArchitectureUnsupported`, `MIGEnabled`, `SMSharingDisabled`, `RuntimeUnsupported` |
| False · discovery | `ChunkDiscoveryFailed`, `GPUInventoryMismatch`, `ComputeProbeFailed` |
| False · health | `ComponentNotReady`, `MPSRecovering`, `ReconciliationFailed`, `CapacityChanged` |
| Unknown | `ProbePending`, `ProbeStale`, `ProbeUnavailable` |

**Publication.** Move `Ready` from the [operator](../../../operator/internal/controller/gpufractioningconfig_controller.go#L435) to `mpsd` on NVIDIA nodes configured for compute. The operator authorizes the scheduled `mpsd` Pod via the internal Node annotation `gpu-fractioning.nvidia.com/publisher-pod-uid`. Grant independently of readiness and `fractiond`. `mpsd` waits for authorization before [driver labeling](../../../fractioning-manager/mpsd/cmd/main.go#L55-L61). On sustained health loss, deletion, upgrade or replacement, revoke the UID, mark both conditions `Unknown`, then remove capacity. Retain the driver label. Reauthorize the active Pod after rechecking ownership. Use resource-version preconditions on every update. Revalidate on conflicts. Reject unverified starts locally even when the Node is stale.

`mpsd` clears compute readiness before removing the count. After recovery publish capacity, recheck ownership, health and generation, then publish `ComputeReady=True` last. Drain on capacity changes. Preserve unrelated fields, skip unchanged writes and retry conflicts with jitter.

### Placement and MPS routing

**KAI separates memory-only and compute jobs even with identical modes. Different modes never share a GPU.** Check each device in either arrival order. All routes can coexist on different GPUs of one node. Memory limits apply per cgroup and GPU independently of the route.

| Workload | KAI charge per GPU | Proposed route on a compute node |
|---|---|---|
| Memory only, default or explicit time-slicing | 0 compute | Existing unweighted path, isolated from control endpoints |
| Memory only, explicit SM mode | 0 compute | `shared/default` on an unpartitioned GPU |
| Memory + SM | Sum of requests ≤ published count | Shared SM server, private namespace per container, one partition per GPU |
| Memory + weight | Sum of points ≤ 100 | One dedicated server per container spanning its assigned GPUs |

Preserve [legacy time-slicing](../../../fractioning-manager/mpsd/internal/config.go#L18-L26) without an extra named server. A shared unweighted server runs clients concurrently and would change that behavior. Require an isolated compatible memory endpoint before rollout.

KAI charges memory separately and excludes burst. Releasing resources cannot fund an immediate bind. Validate assignments, separation and sums locally, counting pending and releasing claims until cleanup. When changing GPU use, block starts and resolve in-flight attempts. Wait for prior workloads to exit. Check runtime state and per-GPU processes via NVML, accounting for known MPS servers, plus `client list` across servers. A late first CUDA context or legacy process can escape a client-list-only check. Block reuse on uncertainty.

**SM sharing.** On qualified drivers, unpartitioned clients block the first partition on their own server and GPU. Once partitioned, clients need an assignment. Other partitions can stay busy during creation or deletion. Set `--shareable` and the table limits. Use [`namespace set`](https://docs.nvidia.com/deploy/mps/620/mpsv3-namespaces.html#sm-partition-assignments) per device before attaching clients. Verify `sm-partition list --all` shows `created` and the expected policy. A shareable partition lends only with **zero attached CUDA contexts**. Idle contexts count. Borrowers may use free and loaned chunks until reclaim drains in-flight work when the owner attaches. CUDA Graphs on the target builds use only base chunks.

**Weighted turns.** Set the [daemon-wide base policy](https://docs.nvidia.com/deploy/mps/620/mpsv3-interface.html#weighted-timeslicing) before any servers exist. Restrict each dedicated server with `--allowed-devices`. Verify `server list` shows `ready`, exact UUIDs and weight before connecting. Clients of one server run concurrently. Busy servers take turns, idle servers yield. Weights 25 and 50 give the first approximately 25/75 of turn time. With total points ≤100 the model targets at least the requested fraction under contention. Validate this against KAI’s time-window requirement. Throughput and utilization can vary.

**Server budget.** One daemon permits 127 servers across all GPUs. Deduct all other entries. With one persistent SM server the ceiling is **126** weighted containers, or **125** with two persistent servers. Even with one, 64 and 63 one-point jobs on two GPUs would need 128 servers. Reserve slots atomically across the node, count pending and existing servers once and release only after confirmed failure or deletion. Refuse excess starts. Each server costs memory on every allowed GPU even when idle. All namespaces on one server and GPU share a limit of 60 contexts on Ampere+ or 48 on older devices such as T4. One multi-process job can exhaust a shared server’s contexts.

### Node-local RPC

Today both daemons mount `/run/nvidia-mps` for client routing. Add a separate versioned gRPC service using Protocol Buffers over `/run/gpu-fractioning/ipc/mpsd.sock`. Mount it only in the two daemon containers via a dedicated [parent `hostPath` directory](../../../operator/internal/fractioningmanager/components/fractiond/fractiond.go#L292-L301) with `DirectoryOrCreate` so either can start first. No PVC or service discovery.

- `mpsd` owns the listener under an exclusive node lock. Verify stale ownership before unlinking. On shutdown drain within a deadline, close and unlink the owned socket, then release the lock.
- Keep `fractiond` tokenless and follow its [CRI client pattern](../../../fractioning-manager/fractiond/internal/audit/cri_stopper.go#L105-L150). Reuse the connection, reconnect with backoff outside callbacks and close on exit. A transport loss preserves MPS resources. Authenticate peers, restrict directory permissions and reject raw commands or incompatible versions.

### Allocation lifecycle

An operator-rendered setting enables this protocol in both daemons on compute-managed nodes. It stays enabled during drain and recovery regardless of Node status. Other nodes retain the legacy memory path and `failOpen` policy and reject compute requests.

1. **Prepare.** `mpsd` starts or verifies the shared SM server and the memory-only route. For weighted Pods, watch for a matching `spec.nodeName` and verify UID and GPU UUIDs before starting a server asynchronously. KAI’s device patch precedes binding and can outlive a failed scheduling session.
2. **EnsureAllocation.** In [`CreateContainer`](../../../fractioning-manager/fractiond/internal/plugin.go#L460), `fractiond` validates compute keys before early exits. All fractional starts require local verification. A memory-only request registers an occupancy claim without creating compute resources. Require valid memory, the admitted policy and distinct assigned devices. Resolve UUIDs, qualified CDI names or unambiguous indices. Reject wildcards. Pass Pod and sandbox IDs, container name, runtime ID, GPUs and policy. `mpsd` checks the binding and serializes claims per GPU in stable UUID order.
3. **Launch.** For compute, return only a verified [client directory](https://docs.nvidia.com/deploy/mps/620/mpsv3-namespaces.html#namespace-routing) and generation for the complete GPU set. Mount it at `/tmp/nvidia-mps`, set `CUDA_MPS_PIPE_DIRECTORY` and preserve memory and device injection. Never expose the pipe root or management sockets.
4. **ReleaseAllocation.** NRI `StopContainer` or `RemoveContainer` releases an attempt. Retain verified resources for a restarting container in the same live sandbox. On terminal Pod, sandbox removal or supersession, confirm exit and detachment, clear namespace references and remove private resources. Ignore stale releases and retain shared servers.
5. **Reconcile.** On reconnect, NRI `Synchronize` and periodically, compare assigned Pods, runtime containers, pending claims and MPS inventory. An incomplete snapshot cannot authorize deletion.

| State when NRI arrives | Action |
|---|---|
| Ready | Revalidate assignment, generation, endpoint and settings on every GPU. |
| Preparing | Join the existing operation within the remaining callback budget. |
| Missing | Check binding via a bounded background lookup if the watch is late. Create SM resources on demand or queue weighted startup outside NRI. |
| Prior owner releasing | Return pending until cleanup finishes. Preserve node readiness. |
| Failed or uncertain | Block the attempt. Undo only newly created resources on partial success and quarantine uncertain claims until reconciled. |

**Deadlines.** Set a [short RPC budget](https://grpc.io/docs/guides/deadlines/) below the NRI timeout. On pending, timeout or lost reply fail creation without looping, even with `failOpen=true`. Preparation has its own deadline and continues only while the binding is valid. [Kubelet retries](https://github.com/kubernetes/kubernetes/blob/v1.35.0/pkg/kubelet/pod_workers.go#L1417-L1430) may use a new container ID. A slow attempt alone does not invalidate the node.

**Ownership.** Key allocations by Pod UID and container name, partitions also by GPU UUID. Pin assignment and sandbox when known. Derive stable names. Journal intent on private node storage before acting. Persist resource IDs, runtime attempt and MPS generation before acknowledging. Reconcile uncertain effects before replay. Coalesce watch and RPC work. Reuse only verified matches after confirming the old attempt inactive. Clean up abandoned preparations and missed releases.

### Failure behavior and recovery

**NRI.** Require `required-plugins.noderesource.dev/container.worker: '["gpu-fractioning"]'` for both compute modes. Merge effective existing requirements, reject exemptions and match the [registered name](../../../fractioning-manager/fractiond/internal/plugin.go#L36). The [validator](https://github.com/containerd/nri/blob/v0.12.5/plugins/default-validator/default-validator.go#L239-L291) checks presence. Also require a runtime policy that [fails requests on plugin loss or timeout](https://github.com/containerd/nri/blob/v0.12.5/pkg/adaptation/plugin.go#L964-L983). Verify the exact runtime, NRI policy and annotation propagation with negative tests before enabling compute. On compute-managed nodes enforce plugin presence for memory-only starts too, using node-local runtime policy with a bootstrap exception for system daemons. Reject a runtime that cannot protect both routes.

**Health and revocation.** `fractiond` opens a bidirectional `WatchRevocations` stream and reports NRI registration and synchronization. Registration loss or stream loss beyond a grace period sets both conditions to `False` with `ComponentNotReady`. Block unverified starts immediately. `mpsd` journals affected attempt IDs and generations, blocks those routes and replays revocations until exit is confirmed. `fractiond` verifies identity and [stops survivors through CRI](../../../fractioning-manager/fractiond/internal/audit/cri_stopper.go#L86-L103) outside NRI. Enable the CRI socket for this path. Block affected starts if either daemon is unavailable.

**Attachment gap.** An NRI check precedes CUDA initialization. A missing pipe [can allow execution outside MPS](https://docs.nvidia.com/deploy/mps/620/architecture.html). This also affects retries inside a running process. Stopping clients after failure reduces exposure but cannot prevent a race. **Keep `ComputeReady=False` from the first release** until the driver or runtime enforces MPS attachment on every context creation, even after server loss. A namespace protects connected clients only.

| Failure | Required action |
|---|---|
| One server | Block affected starts, stop affected workloads including retrying clients, confirm exit and remove stale entries. Rebuild only that server and its assignments before restarting clients. Attached clients can fail with CUDA 806. |
| Control daemon | Treat all servers and clients as lost. On R620 stop survivors and wait for old servers to exit. R630+ can kill clients with SIGPIPE (141). Recreate daemon, settings, servers, partitions and namespaces. |
| `mpsd` supervisor alone | Invalidate readiness. Verify ownership and reuse surviving MPS processes through the CLI. Confirm daemon loss before [removing its control socket](../../../fractioning-manager/mpsd/internal/supervisor.go#L158-L205). |

Recheck all affected routes before restoring readiness. KAI does not detect local failures after binding. Grant `mpsd` permission to emit warning Events and log the cause and affected Pod. Kubernetes retries according to workload policy. Persistent failure may need operator intervention.

### Deployment and rollback

- Extend [daemon RBAC](../../../operator/charts/templates/daemon-clusterrole.yaml) for Node reads, metadata and `nodes/status` patches. For local publication, admission must match the projected token’s [Pod UID](https://github.com/kubernetes/kubernetes/blob/v1.28.0/staging/src/k8s.io/apiserver/pkg/authentication/serviceaccount/util.go#L119-L124) to the active publisher and its assigned Node. Allow only condition updates on `nodes/status` and the count and driver label on `nodes`. For legacy nodes allow only the existing local label write. Reject missing identity, cross-node and unrelated changes. Only the operator may change the publisher UID.
- Filter the `mpsd` Pod watch by `spec.nodeName`. RBAC still allows cluster-wide reads. Grant get/list/watch only where that exposure is acceptable. Otherwise keep compute disabled pending a scoped alternative.
- Upgrade scheduler before compute admission. Install gpu-fractioning admission before KAI accepts compute. Recreate pre-existing compute Pods missing required annotations before enabling placement. Match prefixes. Verify TLS, trusted binder identity, runtime safeguards and compatible daemons before publication. Drain before changing endpoints, base policy, capacity or status owner. Preserve the [existing prerequisites](../../../README.md#prerequisites) for memory-only deployments.
- Before disabling or downgrading, stop new compute admission and placement, withdraw compute readiness and capacity, then drain compute Pods. Remove pending compute requests before downgrading KAI. Stop the local writer before returning `Ready` to the operator. Clear owned fields on deselection or uninstall.

### Monitoring

[`metricsd`](../../../fractioning-manager/metricsd/internal/metrics/exporter.go) emits `gpu_fractioning_gpu_compute_allocated_portion` once per shared GPU with `gpu_uuid` and `mode`. Sum verified requests once per GPU, excluding limits and loans. Divide SM chunks by physical chunks or weight points by 100. Reserving eight chunks on each GPU of an 8/9 node gives 1.0 and 0.889. Weights 25 + 50 read 0.75. Emit zero for memory-only sharing. Extend the [mapping](../../../fractioning-manager/common/mapping/fsstore/record.go) with generation and capacity, omit stale observations until resync and preserve per-Pod metrics.

Add [`spec.metricsAgent.metricNames.gpuComputeAllocatedPortion`](../../../api/v1alpha1/gpufractioningconfig_types.go#L161). Set Helm `metricsAgent.metricNames.gpuComputeAllocatedPortion=gpu_compute_allocated_portion` for KAI’s spelling. Pass `--metric-name-gpu-compute-allocated-portion` or `METRIC_NAME_GPU_COMPUTE_ALLOCATED_PORTION` standalone. Blank keeps the default. Reject invalid or duplicate names.

## Alternatives

| Choice | Benefit | Cost |
|---|---|---|
| Local publication with operator fallback (preferred) | Distributes healthy updates at 20,000 nodes | Needs write isolation and stale-writer protection |
| Operator publishes from daemon reports | Centralizes Node permissions | Additional reporting and reconciliation load |
| Prepare weighted servers after binding (preferred) | Overlaps startup with Pod creation | Needs watch permissions and deduplication |
| NRI sandbox hint or on-demand only | Avoids broad Pod watches | Hints can be late or missed. Cold starts incur kubelet backoff |
| Private namespaces (preferred) | Server-side mappings override client selectors | Requires isolated mounts and cleanup |
| `CUDA_MPS_SM_PARTITION` | Avoids namespace setup | Every launcher must preserve its mapping |
| MPS CLI inside `fractiond` | Avoids local RPC | Splits recovery and adds tools to the [plugin image](../../../fractioning-manager/fractiond/build/Dockerfile) |

## Validation and release gates

**Evidence.** On two L4s with 620.70.10, each reported 29 chunks. The default time policy rejected 1–3% and accepted 4%. A 50 ms `long` base accepted 1% but increases potential wait time. Server readiness took 85–246 ms in samples. With GPU 0 partitioned, an unpartitioned GPU 1 client appeared active but failed to complete a CUDA readback in five seconds. With cgroup accounting unavailable, a 1,280 MiB allocation exceeded a 1,024 MiB cap. Namespace caps alone cannot establish per-container enforcement. **No patched build is qualified by these results.**

| Scope | Required evidence before rollout |
|---|---|
| Admission and placement | Shared parser cases, defaulting and overrides, denied updates, legacy memory, version skew and both placement orders. Test admission outage, failed bind, delayed watch and direct binds. |
| [Fake MPS](../../../hack/fake-mps/main.go) | Race the last server slot, callbacks and watch. Fail GPU two, lose replies and replay releases across restarts. Verify no leaks, double charges or premature reuse after delayed attachment, a lost revocation or sandbox restart. Test stale sockets, duplicate supervisors, partial snapshots and GPU switches. |
| Hardware on each supported branch | Repeat the multi-GPU 4 MiB readback in both directions. Test first and later partitions, deletion with references, borrowing, idle contexts, reclaim under load, CUDA Graphs, 1–4% and 99% turns, 25/50 fairness and idle redistribution. Measure memory headroom, context exhaustion and concurrent p99 latency. |
| [Runtime and cluster](../../../test/e2e) | Enforce memory caps across Pods and processes on every route. Exercise [abrupt client termination](https://github.com/kai-scheduler/gpu-fractioning/issues/143), missing plugins, disconnects, timeouts, pipe loss before and after attach, server and daemon crashes, supervisor adoption and abandoned allocations. Reject any silent fallback. |
| Operations | Test Node write isolation, publisher loss, capacity changes, 20,000-node update bursts, rollback, metric overrides, cleanup and resync. Record versions, UUIDs, policies and failure logs. |

## Open integration questions

- **KAI.** How will placement cap weighted containers per node, counting a multi-GPU container once? Agree on a single chunk key with [API #43](https://github.com/kai-scheduler/api/pull/43) and the time window for weighted entitlement.
- **MPS and runtime.** How can we isolate the legacy endpoint and prevent fallback if a server disappears before CUDA attachment? How can one tenant’s contexts be bounded on a shared server?
- **GPU-fractioning.** Set memory headroom, base policy, NRI and recovery deadlines from measurements. Confirm the compatible driver and runtime matrix.

After review, link implementation issues under [#157](https://github.com/kai-scheduler/gpu-fractioning/issues/157) for admission, Node publication, [MPS lifecycle](https://github.com/kai-scheduler/gpu-fractioning/issues/201), metrics and qualification before closing #163.
