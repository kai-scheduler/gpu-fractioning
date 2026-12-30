# GPU Fractioning Operator

A Kubernetes operator that enables **multiple pods to safely share a single GPU with enforced memory boundaries**.

The operator manages the full lifecycle of GPU fractioning on a cluster: it deploys an [NRI](https://github.com/containerd/nri) plugin that injects per-container GPU memory limits at container creation time — before the container process starts — and runs [NVIDIA MPS](https://docs.nvidia.com/deploy/mps/index.html) with GPU memory accounting enabled on every shared GPU.

It is designed to run alongside [KAI Scheduler](https://github.com/kai-scheduler/KAI-Scheduler): KAI Scheduler decides *which* fraction of *which* GPU a workload gets, and gpu-fractioning enforces that memory boundary on the node and exports per-pod metrics for the resulting fractional GPUs.

On **AMD GPUs**, fractiond enforces the same annotations with the Linux dmem cgroup controller instead (`--gpu-vendor=amd`); see [AMD GPUs](#amd-gpus) and the [AMD guide](docs/amd/README.md).

## How It Works

1. A cluster admin installs the operator and a `GpuFractioningConfig` custom resource is created (the Helm chart ships a default one).
2. The **operator** (controller) reconciles the CR and rolls out the node-level components as DaemonSets to the selected GPU nodes.
3. **mpsd** runs an NVIDIA MPS control daemon on each node with per-process GPU memory accounting (`memacct`) enabled, plus a parameterless shared MPS server (`context-share`) that `sm-sharing` containers can opt into (see below) instead of the default per-node MPS socket.
4. **fractiond** registers as an NRI plugin with the container runtime. When a pod carrying GPU-memory annotations is created, fractiond injects `NVIDIA_GPU_MEMORY_REQUEST` / `NVIDIA_GPU_MEMORY_LIMIT` into the container **before it starts**, along with an MPS pipe mount — by default (`time-slicing`) to mpsd's default per-node socket, or, for a container annotated `gpu-compute.mode: sm-sharing`, to mpsd's shared MPS server instead, so its GPU **compute** (not just memory) is shared via MPS with other `sm-sharing` containers.
5. The NVIDIA driver enforces `NVIDIA_GPU_MEMORY_LIMIT` as a hard cap, so a container cannot allocate beyond its share and impact its neighbors on the same GPU. A container that exceeds its limit is terminated (out-of-memory), the same way a container exceeding its Kubernetes memory limit is.
6. **metricsd** (a sidecar alongside fractiond) exports per-pod GPU memory and utilization metrics for the shared GPUs.

On AMD GPU nodes only fractiond runs: in step 4 it has the runtime write the container's `dmem.max` (the limit) for each assigned GPU, and in step 5 the kernel enforces it. There is no MPS and no metricsd there yet. See [AMD GPUs](#amd-gpus).

## Architecture

```
┌───────────────────────────────────────────────────────────┐
│  Controller (Deployment)                                  │
│  Reconciles GpuFractioningConfig CR → manages the DaemonSets  │
└───────────────┬───────────────────────────┬───────────────┘
                │                           │
                ▼                           ▼
┌───────────────────────┐   ┌───────────────────────────────┐
│  mpsd (DaemonSet)     │   │  fractiond (DaemonSet)         │
│  Per-node MPS control │   │  NRI plugin — injects GPU     │
│  daemon; GPU memory   │   │  memory limits into containers│
│  accounting/enforce   │   │  at creation time             │
│                       │   │   └── metricsd (sidecar):     │
│                       │   │       per-pod GPU metrics     │
└───────────────────────┘   └───────────────────────────────┘
```

## Components

| Component | Description |
|-----------|-------------|
| **operator** | Kubernetes controller that reconciles `GpuFractioningConfig` and manages the node-level DaemonSets |
| **mpsd** | Runs and supervises the NVIDIA MPS control daemon on each GPU node |
| **fractiond** | NRI plugin that enforces per-container GPU memory limits at container creation: NVIDIA memory env vars and MPS routing, or AMD dmem cgroup limits (`--gpu-vendor=amd`) |
| **metricsd** | Sidecar that exports per-pod GPU memory/utilization metrics for shared GPUs |

## Prerequisites

- Kubernetes 1.28+
- containerd 2.0+ with **NRI enabled**, or CRI-O with NRI support
- [NVIDIA GPU Operator](https://github.com/NVIDIA/gpu-operator) **v26.7.0 or newer**, which provides the default `nvidia` [RuntimeClass](https://kubernetes.io/docs/concepts/containers/runtime-class/) for daemon GPU/NVML access, running a **container toolkit v1.20.1 or newer** and a **device plugin v0.20.1 or newer** — see below. Running the GPU Operator with its own NRI plugin (`cdi.nriPluginEnabled=true`) removes that RuntimeClass; gpu-fractioning adapts, but the toolkit's namespace allowlist has to be extended by hand — see below
- **NVIDIA driver `r615` or newer (CUDA 13.4)** on the GPU nodes — see below, this is *not* the GPU Operator default
- A scheduler that assigns fractional GPUs — designed to run alongside [KAI Scheduler](https://github.com/kai-scheduler/KAI-Scheduler)

The NVIDIA requirements above do not apply to AMD GPU nodes. There fractiond needs:

- Linux **6.15 or newer** with `CONFIG_CGROUP_DMEM` and the `amdgpu` driver, so each GPU's VRAM is a dmem region (`/sys/fs/cgroup/dmem.capacity`), and cgroup v2 with `dmem` enabled down to the containers
- containerd 2.0+ or CRI-O with **NRI enabled**; runc 1.2.0+ or crun for containers on more than one GPU
- the GPU given to the container by AMD's device plugin or by the scheduler, and the GPUs' PCI addresses in `gpus.devices`
- the host's `/sys/fs/cgroup` mounted read-only into fractiond, for `dmem.capacity`

See the [AMD guide](docs/amd/README.md).

### Selecting the r615 driver

`r615` is a short-lived branch, so GPU Operator v26.7.1 does **not** install it by default. You have to ask for it explicitly when installing the GPU Operator:

```sh
helm install gpu-operator nvidia/gpu-operator \
  --version v26.7.1 \
  --namespace gpu-operator --create-namespace \
  --set driver.version=615.<patch>   # any r615 release
```

The mpsd DaemonSet labels each GPU node with the node-local NVIDIA driver major version at startup (`gpu-fractioning.kai.scheduler/nvidia-driver-version.major`) and the dependency check requires major **>= 615**, so any `r615` release satisfies it.

On a node whose driver is older than r615, mpsd logs that the driver is below the minimum and exits before starting the MPS control daemon, instead of letting a pre-r615 `nvidia-cuda-mps-control` reject the MPS v3 flags. The pod still restarts, so on a mixed cluster the `GpuFractioningConfig` reports `MpsdReady=False` with the `GPUDriverVersionUnsupported` reason for that node until its driver is upgraded or the node is left out of `spec.nodeSelector`.

Driver-version diagnostics intentionally use this gpu-fractioning-owned label rather than the GPU Operator label `nvidia.com/cuda.driver-version.major`. The GPU Operator label can be missing, stale, or unavailable when the NVIDIA driver is installed by another mechanism, such as managed cloud images or custom node images. Reading the actual node-local driver version through NVML keeps the reported reason tied to the driver state that the node daemons run against.

The label is written by mpsd during startup. NVIDIA GPU Operator driver upgrades drain and reschedule the mpsd pod, so the label is refreshed after those supported upgrades. If you change the driver out of band without recreating the pod, delete the mpsd pod on that node so startup reruns and refreshes the label.

Use v26.7.1 rather than v26.7.0: on v26.7.1 the bundled device-plugin and container-toolkit versions are already the ones GPU fractioning needs, and the driver is the only thing you have to override. On v26.7.0 the device-plugin and toolkit had to be overridden as well.

### GPU Operator operand versions

What GPU fractioning depends on is two GPU Operator operands, not the GPU Operator version that bundles them:

| Operand | Minimum | Why |
|---------|---------|-----|
| container toolkit | `v1.20.1` | carries the `apply-cuda-memory-limits` CDI hook that applies the GPU-memory limits fractiond injects |
| device plugin | `v0.20.1` | required for fractional GPU allocation |

Both are independently overridable, so v26.7.0 works as long as they are overridden along with the driver:

```sh
helm install gpu-operator nvidia/gpu-operator \
  --version v26.7.0 \
  --namespace gpu-operator --create-namespace \
  --set driver.version=615.<patch> \
  --set toolkit.version=v1.20.1-ubuntu20.04 \
  --set devicePlugin.version=v0.20.1
```

The operator reads both from the `ClusterPolicy` (`spec.toolkit.version` and `spec.devicePlugin.version`) and reports an operand below its minimum on the `Ready` condition as `GPUOperandVersionUnsupported`, without rolling out the node-level daemons. How an operand is recorded decides what can be checked:

| `spec.<operand>.version` | Effective version | Checked against |
|--------------------------|-------------------|-----------------|
| a version tag (`v1.20.1-ubuntu20.04`) | that tag | the operand minimum, directly |
| unset | the GPU Operator's own build default | the GPU Operator floor, **v26.7.1** |
| an opaque tag such as a digest | that image | nothing — not checked |

An unset operand is not unchecked: leaving it out means the GPU Operator supplies its build's default, so its own version is what determines the operand, and the floor is the first release whose defaults satisfy both. That inference is only valid because nothing pinned the operand — which is exactly why it is *not* applied to one that is pinned. A digest is neither: it names an image the GPU Operator version says nothing about, and an unreadable version is not evidence of an unsupported one, so it does not block.

The same floor applies where there is no `ClusterPolicy` at all and the version comes from the OLM `ClusterServiceVersion` instead — an OpenShift install, typically — for the same reason: no operand versions are readable there, so defaults are all that can be inferred. An install that overrode its operands onto supported versions on top of an older operator is rejected on that path, since the overrides are invisible. Use `skipGpuStackVersionChecks` if that is your situation.

If these checks read your install wrongly, `--set skipGpuStackVersionChecks=true` bypasses all of them. It turns verification off rather than making an unsupported stack work: with the gates off, a GPU stack that cannot enforce GPU memory limits rolls the daemons out anyway, `Ready` goes True, and GPU memory goes unfenced with nothing reported. Confirm the operand versions yourself before setting it:

```sh
kubectl get clusterpolicy -o jsonpath='{.items[0].spec.toolkit.version}{"\n"}{.items[0].spec.devicePlugin.version}{"\n"}'
```

If a GPU node ends up on an older driver, the `GpuFractioningConfig` `Ready` condition reports it (`GPUDriverVersionUnsupported`) and the node-level daemons are not rolled out there.

### Running the GPU Operator with its NRI plugin

Setting `cdi.nriPluginEnabled=true` on the GPU Operator makes it deliver GPUs through its own NRI plugin, and **deletes the `nvidia` RuntimeClass** as part of that switch. Anything that reached the GPU through that RuntimeClass loses access, with no event and no error on the pod. Both the daemons and fractional workloads adapt to this mode; the one thing an administrator has to do by hand is extend the toolkit's namespace allowlist, below.

The daemons adapt automatically. When the operator sees `spec.cdi.nriPluginEnabled: true` on the `ClusterPolicy` it stops setting `runtimeClassName` on the mpsd and fractiond pods — including when `runtimeClassName` is set explicitly, since a deleted RuntimeClass cannot be honoured, which is logged — and instead annotates them to request the GPU Operator's management CDI device:

```
nvidia.cdi.k8s.io/container.<container>: management.nvidia.com/gpu=all
```

It grants every GPU on the node, which is the access these daemons already had: both GPU-touching containers set `NVIDIA_VISIBLE_DEVICES=all`, and the `nvidia` RuntimeClass is what made it effective. The annotation is per container, so only mpsd and the metricsd sidecar receive it — fractiond's own container does not touch the GPU — and no workload is ever given this device.

That device is allowlisted by namespace. The container toolkit permits its own namespace implicitly and nothing else, so a gpu-fractioning installed anywhere other than the GPU Operator's namespace needs an administrator to extend the list:

```sh
kubectl patch clusterpolicies.nvidia.com/cluster-policy --type=json \
  -p='[{"op":"add","path":"/spec/toolkit/env/-","value":{"name":"NRI_MANAGEMENT_CDI_DEVICE_NAMESPACES","value":"gpu-fractioning"}}]'
```

Until that is done the daemon pods start normally and are simply given no GPU — the toolkit omits the device rather than failing container creation. mpsd then fails loudly (`initialize NVML: ERROR_LIBRARY_NOT_FOUND`), but metricsd degrades silently: it logs a warning, serves `/metrics` with every GPU value at zero, and passes its probes, so `fractiond` reports Ready while reporting nothing. The `Ready` condition is the only reliable signal, and reports this as `ManagementCDINamespaceNotAllowed` with the namespace and variable to set.

One false positive is known and accepted: installing gpu-fractioning *into* the GPU Operator's own namespace reports this condition even though the toolkit permits that namespace implicitly. The allowlist is the only thing readable from the (cluster-scoped) `ClusterPolicy`, and a message pointing at a real mechanism is preferable to the silence it replaces.

**Workloads take a different route to the same GPU.** A fractional container deliberately does not request the `nvidia.com/gpu` resource, so the NVIDIA device plugin skips it and its GPU comes from fractiond injecting `NVIDIA_VISIBLE_DEVICES` — which only has an effect because `nvidia-container-runtime` reads it, and that runtime is selected by the `nvidia` RuntimeClass. With the RuntimeClass gone nothing reads it (the CDI spec even sets it to `void`), so fractiond additionally requests the container's assigned GPU as a CDI device:

```
k8s.device-plugin.nvidia.com/gpu=<uuid>
```

That is the kind the device plugin itself publishes, named per GPU UUID, and unlike the management device it is not namespace-gated — a workload namespace must *not* be added to the allowlist above. fractiond keeps injecting `NVIDIA_VISIBLE_DEVICES` as well, so a single build serves both modes. Ordinary pods requesting `nvidia.com/gpu` are unaffected either way.

The scheduler may name the assignment as a CDI device itself — KAI Scheduler does so whenever the NVIDIA device plugin runs in CDI mode — in which case fractiond requests it as it stands rather than qualifying it again.

## Install

The operator and its Helm chart are published as OCI artifacts to GitHub Container Registry.

```sh
helm install gpu-fractioning \
  oci://ghcr.io/kai-scheduler/gpu-fractioning \
  --version <VERSION> \
  --namespace gpu-fractioning --create-namespace
```

The chart installs the CRD, the controller, and a default `GpuFractioningConfig` targeting nodes labelled `nvidia.com/gpu.present=true`. Verify the rollout:

```sh
kubectl -n gpu-fractioning get pods
kubectl get gpufractioningconfig default -o yaml   # check .status.conditions → Ready
```

If the rollout does not become `Ready`, or something fails later, see [Troubleshooting](docs/troubleshooting.md).

Common chart values (see [`operator/charts/values.yaml`](operator/charts/values.yaml) for the full list):

| Value | Default | Purpose |
|-------|---------|---------|
| `runtimeClassName` | `nvidia` | RuntimeClass for daemon pods that need NVIDIA GPU/NVML access; set `""` to use a node default runtime with NVIDIA GPU/NVML access. Ignored where the GPU Operator runs its NRI plugin, which deletes the RuntimeClass — see [above](#running-the-gpu-operator-with-its-nri-plugin) |
| `openshift.enabled` | `auto` | render the OpenShift-specific resources and defaults. `auto` detects the `security.openshift.io/v1` API group; `true` forces them on, which `helm template` and other off-cluster renders need; `false` forces them off. See [OpenShift](#openshift) |
| `openshift.securityContextConstraints.create` | `true` | create the `SecurityContextConstraints` the daemons are admitted under, and the `use` grant for the daemon ServiceAccount. Disable only to supply your own — the daemons are not admissible without one |
| `fractioningAgent.criSocketPath` | `""` | CRI runtime socket fractiond dials to stop containers during retroactive enforcement. Empty resolves to CRI-O's socket on OpenShift and leaves the field to its containerd default elsewhere; set it for any other runtime or a non-standard location |
| `supportSmSharing` | `true` | installation-time toggle for the `sm-sharing` compute mode (mpsd's shared MPS server + fractiond's routing to it); disable it to revert to pre-feature behaviour without a code rollback, and the `gpu-compute.mode: sm-sharing` annotation is rejected like any other invalid value. Applies to containers created afterwards — stop sm-sharing workloads and drain the shared server before disabling |
| `skipGpuStackVersionChecks` | `false` | escape hatch that bypasses the NVIDIA GPU stack version gates (GPU Operator, container toolkit, device plugin) when the operator misreads a supported installation and refuses to roll out. It disables verification only — an unsupported GPU stack then rolls out with `Ready` True and nothing reporting the problem. The NVIDIA driver check is separate and is not bypassed |
| `crdUpgrader.enabled` | `true` | run the `pre-install`/`pre-upgrade` hook Job that applies the `GpuFractioningConfig` CRD, which is how a schema change reaches an existing install — Helm does not update a chart's `crds/` on upgrade. Disable only if you apply the CRD yourself; see [Upgrading](#upgrading) |
| `metricsAgent.enabled` | `true` | run the metricsd metrics sidecar |
| `metrics.enabled` / `metrics.port` | `true` / `8080` | controller metrics endpoint (plain HTTP) |
| `prometheus.enabled` | `false` | install a `ServiceMonitor` + `PodMonitor` (also requires `metrics.enabled` and the Prometheus-Operator CRDs) |
| `daemonTolerations` | `nvidia.com/gpu` `Exists`/`NoSchedule` | tolerations for the fractiond/mpsd **DaemonSets**, which run on tainted GPU nodes. Setting it replaces the default rather than adding to it |
| `nodeSelector` | `{}` | scheduling constraint for the **controller** Deployment |
| `global.fipsMode` | `off` | `on` deploys the FIPS 140-3 image variants (`<version>-fips`); `only` also enforces FIPS at runtime, for assessment rather than production. See [FIPS 140-3](docs/fips/README.md) |

> The GPU **nodeSelector** for the DaemonSets is set on the `GpuFractioningConfig` CR (`spec.nodeSelector`), not the chart-level `nodeSelector`. Likewise `daemonTolerations` is the DaemonSets' tolerations (via `spec.tolerations`), while the chart-level `tolerations` applies to the controller Deployment.

> The chart and the operator deploy the NVIDIA stack. On AMD GPU nodes, run fractiond with `--gpu-vendor=amd` as a DaemonSet of your own for now: see [Running fractiond on AMD GPU nodes](docs/amd/README.md#running-fractiond-on-amd-gpu-nodes).

### OpenShift

The install command is the same. The chart detects OpenShift by the presence of the `security.openshift.io/v1` API group and then:

- creates a `SecurityContextConstraints` and grants `use` of it to the daemon ServiceAccount. fractiond and mpsd run privileged with host PID and host path mounts, which `restricted-v2` forbids — without the grant the DaemonSets are created and no pods ever appear, reported as a `FailedCreate` event on the DaemonSet rather than on the CR. The SCC is narrower than the built-in `privileged`: host network, host ports and host IPC stay off. The controller is unaffected and stays on `restricted-v2`.
- sets `fractioningAgent.criSocketPath` to CRI-O's socket, `/run/crio/crio.sock`, in place of the containerd default.

Detection reads the cluster's API groups, so it needs no flag for a normal `helm install`. It is not available to `helm template`, which populates capabilities from the local Helm binary: rendering OpenShift manifests off-cluster — GitOps, an air-gapped bundle, `helm template | kubectl apply` — needs `--set openshift.enabled=true`.

Confirm the daemons were admitted under the right SCC, which OpenShift records on the pod:

```sh
kubectl -n gpu-fractioning get pod -l app.kubernetes.io/component=fractiond \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.annotations.openshift\.io/scc}{"\n"}{end}'
```

Where the GPU Operator was installed through OLM rather than Helm, its `ClusterPolicy` carries no `app.kubernetes.io/version` label and pins no operand versions. The operator resolves its version from the OLM `ClusterServiceVersion` instead, so an OLM install satisfies the GPU stack version gate without being labelled by hand.

### Upgrading

```sh
helm upgrade gpu-fractioning \
  oci://ghcr.io/kai-scheduler/gpu-fractioning \
  --version <VERSION> \
  --namespace gpu-fractioning
```

The `GpuFractioningConfig` CRD ships in the chart's `crds/` directory, so Helm installs it on a fresh install, skips it if it is already present, and leaves it in place on `helm uninstall` — existing `GpuFractioningConfig` data survives an uninstall, and a reinstall does not fail on the existing CRD.

Releases up to 0.1.8 created the `default` `GpuFractioningConfig` as a `post-install` hook, which Helm neither stamps with its ownership metadata nor records in the release. The first `helm upgrade` from such a release refuses to import it (`exists and cannot be imported into the current release`), and Helm runs that check before any `pre-upgrade` hook, so the chart cannot fix it for you. Do one of these once, for that first upgrade only:

- Helm 3.17 or later: add `--take-ownership` to the `helm upgrade` command.
- Any Helm version: give the CR the ownership metadata by hand before upgrading (replace the release name and namespace with yours):

```sh
kubectl label gpufractioningconfig default app.kubernetes.io/managed-by=Helm --overwrite
kubectl annotate gpufractioningconfig default \
  meta.helm.sh/release-name=gpu-fractioning meta.helm.sh/release-namespace=gpu-fractioning \
  helm.sh/hook- helm.sh/hook-weight- --overwrite
```

Either way the CR keeps its UID and the DaemonSets it owns stay as they are.

`helm uninstall` runs a `pre-delete` hook Job (`config-cleanup`, the operator image's `delete-configs` subcommand) that deletes the `GpuFractioningConfig` objects and waits for the operator to finish its node cleanup, so the node daemons go away with the release. Helm itself deletes custom resources after the operator Deployment, which would leave the CR waiting on a finalizer nobody removes. Set `configCleanup.enabled=false` to skip the Job if you delete the objects yourself first, while the operator is still running. The Job waits `configCleanup.timeout` (3m) for the operator, below Helm's own 5m hook timeout so its error is the one you see; `helm uninstall --no-hooks` skips the Job and leaves the CR stuck on its finalizer, which you can clear by hand with `kubectl patch gpufractioningconfig default --type=merge -p '{"metadata":{"finalizers":null}}'` at the cost of the node cleanup.

Helm never *updates* a chart's `crds/`, though, so the chart runs a `pre-install`/`pre-upgrade` hook Job (`crd-upgrader`) that server-side applies the CRD before the rest of the release. A release that adds a field to `GpuFractioningConfig` therefore reaches an existing install without any manual step, and one that drops a field propagates too — the apply replaces the schema wholesale, so a removed `required` entry or CEL validation rule stops being enforced rather than lingering.

The Job runs the operator image's `apply-crds` subcommand — no extra image to mirror — and waits for the CRD to be Established, which is what guards a first install, where the kind is not yet served. It is deleted once it succeeds; on failure it is left behind for inspection:

```sh
kubectl -n gpu-fractioning logs job/gpu-fractioning-crd-upgrader
```

It needs cluster-scoped RBAC, which the chart creates and deletes alongside it: `create` on `customresourcedefinitions`, plus `get`/`patch`/`update` restricted by `resourceNames` to `gpufractioningconfigs.gpu-fractioning.kai.scheduler`.

Set `crdUpgrader.enabled=false` if you manage CRDs yourself — GitOps, or a cluster where the chart cannot be granted that RBAC. `helm upgrade` then leaves the CRD untouched, so apply it yourself before upgrading:

```sh
helm pull oci://ghcr.io/kai-scheduler/gpu-fractioning --version <VERSION> --untar
kubectl apply --server-side --force-conflicts -f gpu-fractioning/crds/
```

`--force-conflicts` because the CRD on the cluster is owned by Helm's field manager. The apply is a no-op when the schema has not changed.

## Requesting a fractional GPU

A workload opts into GPU fractioning with **per-container** pod annotations that declare its GPU-memory request and limit:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: fractional-gpu
  annotations:
    # nvidia.com/container.<container-name>.gpu-memory.<request|limit>
    nvidia.com/container.trainer.gpu-memory.request: 8Gi
    # limit is optional; omit it and it defaults to the request
    nvidia.com/container.trainer.gpu-memory.limit: 16Gi
spec:
  schedulerName: kai-scheduler
  automountServiceAccountToken: false
  containers:
    - name: trainer
      image: nvcr.io/nvidia/cuda:12.4.1-base-ubuntu22.04
      command: ["sleep", "infinity"]
      resources:
        requests:
          cpu: 500m
          memory: 1Gi
          ephemeral-storage: 1Gi
        limits:
          memory: 2Gi
```

- The container name in the annotation key selects which container the limits apply to; a pod may carry annotations for several containers.
- **Both `request` and `limit` are optional**, but at least one must be present for the container to be treated as a shared-GPU container. If only one is set, the other defaults to it — so a request-only container is capped at its request rather than left unbounded, and a limit-only container gets its request populated for accounting.
- **limit** is the hard memory cap the driver enforces. **request** is the workload's declared share; the GPU fraction used to normalize SM-utilization metrics is derived from the limit, falling back to the request.
- Values are Kubernetes quantities (`8Gi`, `512Mi`, `1G`, …) and must resolve to at least 1 MiB. fractiond normalizes them to the integer MiB values consumed by NVIDIA memory env vars (`1000Mi` -> `1000`, `1000M` -> `954`). A malformed value fails container creation unless fractiond is running fail-open.
- The GPU **device assignment** (`nvidia.com/container.<name>.gpus.devices`) is set by the scheduler (KAI Scheduler); fractiond injects `NVIDIA_VISIBLE_DEVICES` from it, and additionally requests it as a CDI device where the GPU Operator runs its NRI plugin — see [above](#running-the-gpu-operator-with-its-nri-plugin).

### Selecting a compute-sharing mode

GPU **compute** can be shared two ways, selected per-container:

```yaml
annotations:
  # nvidia.com/container.<container-name>.gpu-compute.mode: "time-slicing" | "sm-sharing"
  nvidia.com/container.trainer.gpu-compute.mode: sm-sharing
```

- **`time-slicing`** (the default; same as omitting the annotation) — compute is shared via GPU time-slicing (the driver schedules processes in turns) against mpsd's default per-node MPS server. This is today's behavior.
- **`sm-sharing`** — compute is shared via MPS itself (concurrent SM occupancy): fractiond routes the container to mpsd's shared MPS server instead. `sm-sharing` only makes sense alongside a GPU-memory annotation (above), since it changes how compute is shared, not memory.
- Any other value fails container creation (or falls back to `time-slicing` if fractiond is running fail-open).

### AMD GPUs

fractiond also enforces the same annotations on AMD GPUs, with `--gpu-vendor=amd` (or `GPU_VENDOR=amd`). There is no
driver-side limit for AMD GPUs; instead the Linux **dmem cgroup controller** (Linux 6.15+, `amdgpu`) caps a cgroup's
VRAM, and amdgpu registers each GPU's VRAM as the region `drm/<PCI address>/vram`. For a container with GPU-memory
annotations, fractiond has the runtime write on the container's cgroup:

| Annotation | cgroup file | Effect |
| --- | --- | --- |
| `<prefix><name>.gpu-memory.limit` | `dmem.max` | the kernel refuses allocations past it (`hipErrorOutOfMemory`) |
| `<prefix><name>.gpu-memory.request` | nothing | accounting only, as on NVIDIA GPUs |
| `<prefix><name>.gpus.devices` | which regions | the GPUs' PCI addresses, e.g. `0000:03:00.0`; the limit applies to each |

```yaml
annotations:
  nvidia.com/container.trainer.gpu-memory.request: 8Gi
  nvidia.com/container.trainer.gpu-memory.limit: 16Gi
  nvidia.com/container.trainer.gpus.devices: "0000:03:00.0"
```

- The limit is set through NRI (`linux.resources.unified`): the runtime writes it, and fractiond only reads the
  host's `dmem.capacity` (read-only). The kubelet enables the `dmem` controller down to each container wherever the
  kernel offers it.
- The device list is required: without it, with a value that is not a PCI address, or naming a GPU whose VRAM is not
  a dmem region on the node, fractiond refuses the container with a clear error (or leaves it uncapped if it is
  running fail-open). fractiond is ready only on nodes with at least one GPU VRAM region.
- Only VRAM is capped, not GTT (host memory the GPU maps), and the cap is per card, so Instinct compute partitions
  share one cap.
- The GPU itself reaches the container as before, through AMD's device plugin or the scheduler's device injection.
- AMD GPUs have no MPS: `sm-sharing` is rejected and compute is time-sliced. Retroactive enforcement sets a missing
  `dmem.max` in place on containers created while fractiond was down, instead of stopping them.
- ROCm still reports the whole GPU's memory to the process (`hipMemGetInfo`), so frameworks that size themselves
  from it (vLLM's `--gpu-memory-utilization`, PyTorch's memory fraction) should be told the share.
- The operator does not deploy fractiond on AMD GPU nodes yet, and metricsd has no AMD support yet; requirements, a
  DaemonSet to run, checks and troubleshooting are in the [AMD guide](docs/amd/README.md).

## `GpuFractioningConfig` reference

A single cluster-scoped CR configures the whole stack. Field docs are authoritative in [`api/v1alpha1/gpufractioningconfig_types.go`](api/v1alpha1/gpufractioningconfig_types.go).

| Field | Description |
|-------|-------------|
| `spec.nodeSelector` *(required)* | Which nodes the fractiond/mpsd DaemonSets target. **Immutable** — set once at creation. The operator adds `nvidia.com/gpu.deploy.client=true` to the daemons' own nodeSelector on top of this (see below), so it does not belong here. |
| `spec.tolerations` | Tolerations added to the fractiond/mpsd DaemonSets, for GPU nodes tainted to keep non-GPU work off them. Set from the chart's `daemonTolerations`. Without a toleration for every taint on a targeted node the daemons never schedule there, and the node reports no `gpu-fractioning.nvidia.com/Ready` condition at all. |
| `spec.runtimeClassName` | RuntimeClass for daemon pods that need NVIDIA GPU/NVML access. Defaults to `nvidia`; set `""` to use the node default runtime. |
| `spec.fractioningAgent` | fractiond options (annotation prefix, log level, fail-open, retroactive enforcement). |
| `spec.metricsAgent` | metricsd options (`enabled`, metric-name overrides, extra NVML volumes/mounts). |
| `spec.mpsDaemon` | mpsd supervisor options (e.g. `gracefulStopDelay`) and `resources`, which overrides the mpsd container's requests and limits key by key (defaults: 50m CPU, 64Mi memory and 100Mi ephemeral-storage requested, 1Gi memory limit). The MPS control daemon's memory grows with the number of GPUs on the node; set it from the chart's `mpsd.resources`. |

Status is surfaced as conditions on the CR:
- **`FractiondReady`** / **`MpsdReady`** — per-daemon rollout health (ready vs desired nodes).
- **`Ready`** — aggregate health of the managed daemons. When not ready, it is refined with NVIDIA GPU Operator dependency failures (e.g. the GPU Operator is missing or below the required version) to explain why.
- **`DriverUpgradeInProgress`** — `True` while a targeted GPU node is undergoing an NVIDIA driver upgrade; the daemons are automatically drained from that node (so MPS shuts down cleanly before the driver unloads) and rescheduled when it completes.

### Coordinating with NVIDIA driver upgrades

mpsd holds the NVIDIA kernel module open for as long as it runs, so it has to be off a node before the driver there can be unloaded. Two independent mechanisms take care of that, and both are automatic:

- The daemons carry **`nvidia.com/gpu.deploy.client=true`** in their nodeSelector. This is the GPU Operator's declaration that a node runs third-party GPU *client* pods — daemons that hold GPU device handles through the nvidia runtime rather than by requesting the `nvidia.com/gpu` resource. The GPU Operator moves the label off `true` while it upgrades a node, which drains the daemons, and it waits for them to terminate before unloading the driver. Without the label the daemons are invisible to the upgrade: its pod-deletion step selects only pods that requested `nvidia.com/gpu`, and both that step and the drain fallback ignore DaemonSets outright.
- A required nodeAffinity on **`nvidia.com/gpu-driver-upgrade-state`** keeps the daemons off any node whose label is set to something other than the terminal `upgrade-done`.

The operator adds both to the DaemonSets it builds; there is nothing to configure. Note that the first one makes the label a **scheduling requirement** — on a cluster whose GPU Operator does not set `nvidia.com/gpu.deploy.client` the daemons will not schedule at all. GPU Operator v26.7.0 and newer set it, which every supported version satisfies.

You can see where a node stands with:

```sh
kubectl get nodes -L nvidia.com/gpu.deploy.client,nvidia.com/gpu-driver-upgrade-state
```

Per-node health is also published as a `gpu-fractioning.nvidia.com/Ready` **node condition** (refined with the CUDA driver version when a node is unhealthy).

## Observability

metricsd exports per-pod GPU metrics (Prometheus, plain HTTP). Built-in metric names (labels: `namespace`, `pod`, `pod_uuid`, `gpu_uuid`, `gpu`):

- `gpu_fractioning_gpu_memory_used_bytes`
- `gpu_fractioning_gpu_sm_utilization_percent`
- `gpu_fractioning_gpu_sm_utilization_percent_normalized` — SM utilization divided by the pod's GPU fraction, capped at 100.

The controller also exports operational metrics (`gpu_fractioning_daemon_ready_nodes`, `gpu_fractioning_daemon_desired_nodes`, `gpu_fractioning_nodes_ready`, `gpu_fractioning_nodes_degraded`) plus the standard controller-runtime `controller_runtime_reconcile_*` series.

metricsd reads NVIDIA GPUs through NVML; on AMD GPU nodes there are no per-pod metrics yet, and the container→pod mapping fractiond hands to metricsd carries no GPU identity for AMD containers (it records NVIDIA device minors only). A container's VRAM usage is in `dmem.current` on its cgroup (see the [AMD guide](docs/amd/README.md#checking-a-limit)).

With the Prometheus Operator installed, set `prometheus.enabled=true` to have the chart create a `ServiceMonitor` (controller) and a `PodMonitor` (metricsd, one scrape target per GPU node). Both are gated on `metrics.enabled` as well, so setting `metrics.enabled=false` drops the metricsd `PodMonitor` too, not just the controller `ServiceMonitor`. Both scrape over plain HTTP; restrict access with a NetworkPolicy if needed. Metric names are overridable via `metricsAgent.metricNames` / `spec.metricsAgent.metricNames`.

## Repository structure

```
├── api/               # GpuFractioningConfig CRD types (v1alpha1) — source of truth for the schema
├── operator/          # Controller (reconciler) + Helm chart (operator/charts/)
│   └── charts/crds/   #   the generated CRD: `make manifests` writes it, Helm installs it,
│                      #   the operator image embeds it, envtest loads it
├── fractioning-manager/   # Node-level components
│   ├── mpsd/          #   MPS control daemon supervisor
│   ├── fractiond/      #   NRI plugin (memory-limit injection; internal/amd: AMD dmem limits)
│   ├── metricsd/      #   per-pod GPU metrics sidecar
│   └── common/        #   shared packages
├── pkg/               # Shared libraries
├── docs/              # Topic guides (e.g. FIPS 140-3, AMD GPUs)
├── hack/              # Build and dev scripts
└── test/              # Cross-component / e2e tests
```

## Development

```sh
make build      # build the operator, mpsd, and fractiond binaries
make test       # run unit tests
make validate   # format, vet, lint, license and generated-manifest checks
make manifests  # regenerate the CRD after changing the types in api/
```

metricsd is a separate Go module (cgo/NVML), so it is not covered by the top-level `make build`; build it with `make -C fractioning-manager/metricsd build`. `make test` and `make docker-build` do cover all four components.

### Changing the `GpuFractioningConfig` schema

The Go types in [`api/v1alpha1`](api/v1alpha1) are the source of truth. `make manifests` runs controller-gen over them and writes [`operator/charts/crds/`](operator/charts/crds), which is the CRD's only copy — Helm installs it from there, the operator image embeds it for the `crd-upgrader` hook, and the controller's envtest suite loads it, so the schema under test is the schema that ships. Edit the types, run `make manifests`, and commit the regenerated CRD; `make manifests-check` (a required PR check) fails if the two have drifted.

## Roadmap

Planned work lives in the [issue tracker](https://github.com/kai-scheduler/gpu-fractioning/issues);
[ROADMAP.md](ROADMAP.md) explains where to look and how to propose something.

## Community, discussion and support

- **Questions and discussion** — the `#kai-scheduler` channel on the [CNCF Slack](https://slack.cncf.io).
- **Bugs and feature requests** — [GitHub issues](https://github.com/kai-scheduler/gpu-fractioning/issues). [SUPPORT.md](SUPPORT.md) lists what to include.
- **Security vulnerabilities** — never a public issue; use the private channels in [SECURITY.md](SECURITY.md).
- **Who maintains this** — [MAINTAINERS.md](MAINTAINERS.md), governed as described in [GOVERNANCE.md](GOVERNANCE.md).
- **Using this in production?** Add yourself to [ADOPTERS.md](ADOPTERS.md).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) — every commit
must be signed off under the [Developer Certificate of Origin](CLA.md), and all
participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md),
which adopts the [CNCF Code of Conduct](https://github.com/cncf/foundation/blob/main/code-of-conduct.md).

Security issues go through the private channels in [SECURITY.md](SECURITY.md),
not public issues.

## License

Code is licensed under the Apache License 2.0 — see [LICENSE](LICENSE).
Documentation is licensed under the Creative Commons Attribution 4.0 International
License — see [LICENSE-docs](LICENSE-docs).

Third-party components statically linked into the shipped binaries are listed in
[THIRD-PARTY.txt](THIRD-PARTY.txt), which is also included in every image at
`/THIRD-PARTY.txt`.

---

<div align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cncf/artwork/refs/heads/main/other/cncf/horizontal/color-whitetext/cncf-color-whitetext.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/cncf/artwork/refs/heads/main/other/cncf/horizontal/color/cncf-color.svg">
      <img width="300" alt="Cloud Native Computing Foundation logo" src="https://raw.githubusercontent.com/cncf/artwork/refs/heads/main/other/cncf/horizontal/color-whitetext/cncf-color-whitetext.svg">
    </picture>
    <p>gpu-fractioning is part of <a href="https://github.com/kai-scheduler/KAI-Scheduler">KAI Scheduler</a>, a <a href="https://cncf.io">Cloud Native Computing Foundation</a> sandbox project.</p>
</div>

Copyright Contributors to KAI Scheduler, established as KAI Scheduler a Series of LF Projects, LLC.
For website terms of use, trademark policy and other project policies please see [lfprojects.org/policies](https://lfprojects.org/policies/).
