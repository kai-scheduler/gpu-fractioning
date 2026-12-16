# Troubleshooting

Common install and runtime problems, one per section: the symptom, the cause,
how to check, and the fix. Each entry names its source: a README section, a code
path, or an issue.

The commands assume the chart's defaults from [Install](../README.md#install):
release and namespace `gpu-fractioning`, and the chart's `default`
`GpuFractioningConfig`. The managed DaemonSets are `gpu-fractioning-fractiond`
and `gpu-fractioning-mpsd`, and their pods carry the label
`app.kubernetes.io/component=fractiond` or `=mpsd`.

The commands are taken from the README and the code. They were not run against
a GPU cluster for this page.

- [The node never reports `gpu-fractioning.nvidia.com/Ready`](#the-node-never-reports-gpu-fractioningnvidiacomready)
- [The daemons don't schedule on any node](#the-daemons-dont-schedule-on-any-node)
- [`GpuFractioningConfig` is not `Ready`](#gpufractioningconfig-is-not-ready)
- [`mpsd` crash-loops or refuses to start](#mpsd-crash-loops-or-refuses-to-start)
- [`mpsd` is OOMKilled on a multi-GPU host](#mpsd-is-oomkilled-on-a-multi-gpu-host)
- [A fractional pod fails to start](#a-fractional-pod-fails-to-start)
- [Helm install or upgrade fails with "gpufractioningconfigs … already exists"](#helm-install-or-upgrade-fails-with-gpufractioningconfigs--already-exists)
- [Pod fails with an unresolved CDI device on an OLM-installed GPU Operator](#pod-fails-with-an-unresolved-cdi-device-on-an-olm-installed-gpu-operator)

## The node never reports `gpu-fractioning.nvidia.com/Ready`

**Symptom.** A GPU node has no `gpu-fractioning.nvidia.com/Ready` node
condition at all, and fractional GPU workloads are not placed on it.

**Cause.** The fractiond and mpsd DaemonSets cannot schedule on the node. The
usual reason is a node taint with no matching toleration. The DaemonSets get
their tolerations from `spec.tolerations` on the `GpuFractioningConfig`, which
the chart sets from `daemonTolerations` (default: `nvidia.com/gpu`
`Exists`/`NoSchedule`). Setting `daemonTolerations` replaces the default rather
than adding to it. The chart-level `tolerations` value applies to the controller
Deployment only, not to the DaemonSets ([#134](https://github.com/kai-scheduler/gpu-fractioning/issues/134)).

**Check.**

```sh
kubectl get node <node> -o jsonpath='{.spec.taints}{"\n"}'
kubectl get gpufractioningconfig default -o jsonpath='{.spec.tolerations}{"\n"}'
kubectl -n gpu-fractioning get ds gpu-fractioning-fractiond gpu-fractioning-mpsd
```

Compare the node's taints with the tolerations. If a taint has no matching
toleration, the DaemonSets do not count the node in `DESIRED`.

**Fix.** Add a toleration for every taint on the targeted GPU nodes to
`daemonTolerations`, keeping the default entry if you still need it, and run
`helm upgrade`. Also check that the node matches `spec.nodeSelector`
(default `nvidia.com/gpu.present=true`), and see the next entry for the
`nvidia.com/gpu.deploy.client` label.

**Source.** README, [`GpuFractioningConfig` reference](../README.md#gpufractioningconfig-reference)
(`spec.tolerations`) and the `daemonTolerations` row in [Install](../README.md#install);
`daemonTolerations` in [`operator/charts/values.yaml`](../operator/charts/values.yaml);
[#134](https://github.com/kai-scheduler/gpu-fractioning/issues/134), fixed by [#137](https://github.com/kai-scheduler/gpu-fractioning/pull/137).

## The daemons don't schedule on any node

**Symptom.** The fractiond and mpsd DaemonSets exist but have no pods on any
node. `FractiondReady` and `MpsdReady` report `NoTargetNodes` ("no target nodes
found") because the DaemonSets want zero nodes.

**Cause.** The operator adds `nvidia.com/gpu.deploy.client=true` to the
daemons' nodeSelector, on top of `spec.nodeSelector`. This makes the label a
scheduling requirement. A GPU Operator that does not set
`nvidia.com/gpu.deploy.client` on its nodes leaves the daemons with nowhere to
run. GPU Operator v26.7.0 and newer set it. The daemons also have a required
nodeAffinity that keeps them off any node whose
`nvidia.com/gpu-driver-upgrade-state` label is set to something other than
`upgrade-done`.

**Check.**

```sh
kubectl get nodes -L nvidia.com/gpu.present,nvidia.com/gpu.deploy.client,nvidia.com/gpu-driver-upgrade-state
kubectl get gpufractioningconfig default \
  -o jsonpath='{range .status.conditions[*]}{.type}{"\t"}{.status}{"\t"}{.reason}{"\t"}{.message}{"\n"}{end}'
```

**Fix.** Run a supported GPU Operator (v26.7.1 is the version the README
recommends, see [Prerequisites](../README.md#prerequisites)) so the label is
set on the GPU nodes. There is nothing to configure on the gpu-fractioning
side.
A node that is in the middle of a driver upgrade gets the daemons back on its
own once the upgrade finishes.

**Source.** README, [Coordinating with NVIDIA driver upgrades](../README.md#coordinating-with-nvidia-driver-upgrades);
`GPUDeployClientLabel` and `DriverUpgradeStateLabel` in
[`operator/internal/common/daemonmgr/driverupgrade.go`](../operator/internal/common/daemonmgr/driverupgrade.go);
`NoTargetNodes` in [`operator/internal/common/daemonmgr/status.go`](../operator/internal/common/daemonmgr/status.go).

## `GpuFractioningConfig` is not `Ready`

**Symptom.** `kubectl get gpufractioningconfig default -o yaml` shows the
`Ready` condition as `False` or `Unknown`.

**Cause.** The CR carries four conditions:

| Condition | Meaning |
|-----------|---------|
| `FractiondReady` / `MpsdReady` | Rollout health of one DaemonSet. The message is "N of M pods ready". `RolloutInProgress` means no pod is ready yet, `PartiallyAvailable` means some are. `ReconcileError` means the operator could not reconcile the DaemonSet; the message holds the error. |
| `Ready` | Aggregate of the two daemon conditions. `ComponentNotReady` lists the daemons that are not ready. When the cause is the NVIDIA GPU stack, the operator replaces the reason with one of the GPU Operator reasons below. |
| `DriverUpgradeInProgress` | `True` while a targeted node is going through an NVIDIA driver upgrade. The daemons are drained from that node and come back when the upgrade finishes. It does not affect `Ready`. |

The GPU Operator reasons on `Ready`:

| Reason | What it means |
|--------|---------------|
| `GPUOperatorNotReady` | The operator could not read the GPU Operator's `ClusterPolicy` or `ClusterServiceVersion`, or, while the daemons are not ready, the `ClusterPolicy` reports `Error=True`, a non-ready `Ready` condition, or a `status.state` other than `ready`. The message says which. |
| `GPUOperatorVersionUnsupported` | The GPU Operator version is below v26.7.1 and is the version that matters, because the `ClusterPolicy` leaves an operand unset or there is no `ClusterPolicy`. On an OLM install the version is read from the `ClusterServiceVersion`. A prerelease of the minimum patch, such as v26.7.1-rc.1, is accepted ([#112](https://github.com/kai-scheduler/gpu-fractioning/issues/112), fixed by [#114](https://github.com/kai-scheduler/gpu-fractioning/pull/114)). |
| `GPUOperandVersionUnsupported` | The container toolkit (minimum v1.20.1) or the device plugin (minimum v0.20.1) pinned on the `ClusterPolicy` is below its minimum. The node daemons are not rolled out. |
| `ManagementCDINamespaceNotAllowed` | The GPU Operator runs its NRI plugin (`cdi.nriPluginEnabled=true`) and the gpu-fractioning namespace is not in the toolkit's `NRI_MANAGEMENT_CDI_DEVICE_NAMESPACES`. The daemons get no GPU. |

A missing GPU Operator has no reason of its own. With no `ClusterPolicy` and no
OLM `ClusterServiceVersion` the version check is skipped instead of failing, and
without the GPU Operator the nodes lack `nvidia.com/gpu.deploy.client`, so the
daemons schedule nowhere and report `NoTargetNodes`
(see [the previous entry](#the-daemons-dont-schedule-on-any-node)).

**Check.**

```sh
kubectl get gpufractioningconfig default \
  -o jsonpath='{range .status.conditions[*]}{.type}{"\t"}{.status}{"\t"}{.reason}{"\t"}{.message}{"\n"}{end}'
kubectl get clusterpolicy
kubectl get clusterpolicy -o jsonpath='{.items[0].spec.toolkit.version}{"\n"}{.items[0].spec.devicePlugin.version}{"\n"}'
kubectl -n gpu-fractioning get pods
```

**Fix.** Follow the reason:

- `GPUOperatorVersionUnsupported` or `GPUOperandVersionUnsupported`: install or
  upgrade the GPU Operator and its operands to the minimums in
  [GPU Operator operand versions](../README.md#gpu-operator-operand-versions).
  If the check misreads a supported install, `--set skipGpuStackVersionChecks=true`
  turns it off. That only turns off the check: an unsupported stack then reports
  `Ready` and GPU memory is not fenced, so confirm the operand versions first.
- `ManagementCDINamespaceNotAllowed`: add the namespace to the toolkit's
  allowlist with the `kubectl patch` in
  [Running the GPU Operator with its NRI plugin](../README.md#running-the-gpu-operator-with-its-nri-plugin).
- `GPUOperatorNotReady`: fix the GPU Operator first; its message says what is
  wrong.
- `ComponentNotReady`: look at the pods of the daemon that is not ready. For
  mpsd see the next two entries.

**Source.** README, [`GpuFractioningConfig` reference](../README.md#gpufractioningconfig-reference)
and [GPU Operator operand versions](../README.md#gpu-operator-operand-versions);
[`operator/internal/common/daemonmgr/status.go`](../operator/internal/common/daemonmgr/status.go);
[`operator/internal/controller/dependency_checker.go`](../operator/internal/controller/dependency_checker.go);
[#112](https://github.com/kai-scheduler/gpu-fractioning/issues/112).

## `mpsd` crash-loops or refuses to start

**Symptom.** The mpsd pod on some nodes restarts in a loop, `MpsdReady` is
`False`, and the node's `gpu-fractioning.nvidia.com/Ready` condition is
`False` with the reason `GPUDriverVersionUnsupported`.

**Cause.** The node runs an NVIDIA driver older than r615. mpsd starts the MPS
control daemon with MPS v3 flags (`-p 3`, `-a`), which need r615 or newer.
r615 is not the GPU Operator's default driver, so it has to be selected
explicitly. Since [#183](https://github.com/kai-scheduler/gpu-fractioning/pull/183), mpsd checks the driver first and exits with
"not starting the MPS control daemon on this node" and the message
"NVIDIA driver major version N is below the minimum 615 gpu-fractioning
supports". Older mpsd versions instead start the old `nvidia-cuda-mps-control`,
which prints "Unrecognized option" and its usage text, and retry it ([#182](https://github.com/kai-scheduler/gpu-fractioning/issues/182)).

**Check.**

```sh
kubectl get nodes -L gpu-fractioning.kai.scheduler/nvidia-driver-version.major
kubectl get node <node> -o jsonpath='{.status.conditions[?(@.type=="gpu-fractioning.nvidia.com/Ready")]}{"\n"}'
kubectl -n gpu-fractioning logs <mpsd-pod> --previous
```

mpsd writes the `gpu-fractioning.kai.scheduler/nvidia-driver-version.major`
label at startup, from the driver it sees through NVML. A value below 615 is
the cause.

**Fix.** Install an r615 driver on the node, for example with
`--set driver.version=615.<patch>` on the GPU Operator, as shown in
[Selecting the r615 driver](../README.md#selecting-the-r615-driver). Or leave
the node out of `spec.nodeSelector`. If the driver was changed out of band,
delete the mpsd pod on that node so it relabels the node.

**Source.** README, [Selecting the r615 driver](../README.md#selecting-the-r615-driver);
[`fractioning-manager/mpsd/cmd/main.go`](../fractioning-manager/mpsd/cmd/main.go);
[`pkg/driverinfo/driver.go`](../pkg/driverinfo/driver.go);
`gpuDriverFailureReason` in [`operator/internal/controller/dependency_checker.go`](../operator/internal/controller/dependency_checker.go);
[#182](https://github.com/kai-scheduler/gpu-fractioning/issues/182), fixed by [#183](https://github.com/kai-scheduler/gpu-fractioning/pull/183).

## `mpsd` is OOMKilled on a multi-GPU host

**Symptom.** On hosts with several GPUs, the mpsd pod is OOMKilled shortly
after it starts and ends up in `CrashLoopBackOff`. The node's
`gpu-fractioning.nvidia.com/Ready` condition goes `False`, and fractional pods
are not placed on it.

**Cause.** The MPS control daemon's memory grows with the number of GPUs on the
node. The mpsd memory limit used to be a fixed 256Mi with no way to change it.
Editing the DaemonSet by hand does not help, because the operator reverts it
([#180](https://github.com/kai-scheduler/gpu-fractioning/issues/180)). The default limit is now 1Gi and can be overridden.

**Check.**

```sh
kubectl -n gpu-fractioning get pods -l app.kubernetes.io/component=mpsd \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.nodeName}{"\t"}{.status.containerStatuses[0].lastState.terminated.reason}{"\n"}{end}'
kubectl -n gpu-fractioning get ds gpu-fractioning-mpsd \
  -o jsonpath='{.spec.template.spec.containers[?(@.name=="mpsd")].resources}{"\n"}'
```

`OOMKilled` in the first command's output confirms it.

**Fix.** Raise the limit through the chart's `mpsd.resources`, which sets
`spec.mpsDaemon.resources` on the `GpuFractioningConfig`:

```sh
helm upgrade gpu-fractioning oci://ghcr.io/kai-scheduler/gpu-fractioning \
  --version <VERSION> --namespace gpu-fractioning \
  --reuse-values --set mpsd.resources.limits.memory=2Gi
```

Keys you leave unset keep the operator's defaults: 50m CPU, 64Mi memory and
100Mi ephemeral-storage requested, a 1Gi memory limit, and no CPU limit.

**Source.** README, [`GpuFractioningConfig` reference](../README.md#gpufractioningconfig-reference)
(`spec.mpsDaemon`); `mpsd.resources` in [`operator/charts/values.yaml`](../operator/charts/values.yaml);
[`operator/internal/fractioningmanager/components/mpsd/mpsd.go`](../operator/internal/fractioningmanager/components/mpsd/mpsd.go);
[#180](https://github.com/kai-scheduler/gpu-fractioning/issues/180), fixed by [#181](https://github.com/kai-scheduler/gpu-fractioning/pull/181).

## A fractional pod fails to start

**Symptom.** A pod with GPU-memory annotations never starts, and its events
show container creation failing with an error about one of its annotations.

**Cause.** fractiond refuses to create the container when an annotation value
is invalid:

- a `gpu-memory.request` or `gpu-memory.limit` value
  (`nvidia.com/container.<container>.gpu-memory.<request|limit>`) that is not a
  Kubernetes quantity ("invalid quantity"), or that resolves to less than 1 MiB
  ("minimum is 1 MiB");
- a `gpu-compute.mode` value
  (`nvidia.com/container.<container>.gpu-compute.mode`) other than
  `time-slicing` or `sm-sharing`, including an empty one; or `sm-sharing` when
  the chart was installed with `supportSmSharing=false` ("sm-sharing support is
  disabled").

With `spec.fractioningAgent.failOpen: true` fractiond does not fail the
container: a bad memory value starts it without GPU memory limits, and a bad
compute mode falls back to `time-slicing`. The default is `false`.

**Check.**

```sh
kubectl describe pod <pod>
kubectl get pod <pod> -o jsonpath='{.metadata.annotations}{"\n"}'
kubectl get gpufractioningconfig default -o jsonpath='{.spec.fractioningAgent}{"\n"}'
```

**Fix.** Correct the annotation: a quantity of at least 1 MiB such as `8Gi` or
`512Mi`, and a compute mode of `time-slicing` or `sm-sharing`. The annotations
are normally written by the scheduler, so fix the value where it is set and
recreate the pod. See [Requesting a fractional GPU](../README.md#requesting-a-fractional-gpu).

**Source.** README, [Requesting a fractional GPU](../README.md#requesting-a-fractional-gpu)
and [Selecting a compute-sharing mode](../README.md#selecting-a-compute-sharing-mode);
[`fractioning-manager/fractiond/internal/annotations/annotations.go`](../fractioning-manager/fractiond/internal/annotations/annotations.go);
`failOpen` in [`api/v1alpha1/gpufractioningconfig_types.go`](../api/v1alpha1/gpufractioningconfig_types.go).

## Helm install or upgrade fails with "gpufractioningconfigs … already exists"

**Symptom.** `helm install` into a cluster that had the chart before, or any
`helm upgrade`, fails with:

```
Error: INSTALLATION FAILED: warning: Hook pre-install gpu-fractioning/templates/crd.yaml failed:
customresourcedefinitions.apiextensions.k8s.io "gpufractioningconfigs.gpu-fractioning.kai.scheduler" already exists
```

**Cause.** Older charts shipped the CRD as a `pre-install,pre-upgrade` hook
annotated `helm.sh/resource-policy: keep`. The CRD stayed on the cluster after
`helm uninstall`, and Helm then failed to create the hook resource again
([#135](https://github.com/kai-scheduler/gpu-fractioning/issues/135)). The chart now ships the CRD in its `crds/` directory, which Helm skips
when the CRD already exists, and a `crd-upgrader` hook Job server-side applies
the CRD on install and upgrade. The fix is in v0.1.6 and later ([#136](https://github.com/kai-scheduler/gpu-fractioning/pull/136)).

**Check.**

```sh
helm -n gpu-fractioning list
kubectl get crd gpufractioningconfigs.gpu-fractioning.kai.scheduler
kubectl -n gpu-fractioning logs job/gpu-fractioning-crd-upgrader
```

The last command applies to fixed charts: the Job is left behind when it fails.

**Fix.** Install or upgrade to a chart version that contains [#136](https://github.com/kai-scheduler/gpu-fractioning/pull/136). Don't
delete the CRD to get past the error: deleting it also deletes every
`GpuFractioningConfig` ([#135](https://github.com/kai-scheduler/gpu-fractioning/issues/135)). If you manage CRDs yourself and set
`crdUpgrader.enabled=false`, apply the CRD before each upgrade as described in
[Upgrading](../README.md#upgrading).

**Source.** README, [Upgrading](../README.md#upgrading); [#135](https://github.com/kai-scheduler/gpu-fractioning/issues/135), fixed by [#136](https://github.com/kai-scheduler/gpu-fractioning/pull/136).

## Pod fails with an unresolved CDI device on an OLM-installed GPU Operator

**Symptom.** With the GPU Operator installed through OLM (OpenShift, for
example), fractional GPU pods are scheduled but their containers never start.
The pod events repeat:

```
failed to inject CDI devices: unresolvable CDI devices
management.nvidia.com/gpu=GPU-<uuid>
```

**Status.** See [#211](https://github.com/kai-scheduler/gpu-fractioning/issues/211) for the analysis and the current status. The maintainers
closed it as a KAI Scheduler issue tracked in
[KAI-Scheduler#2641](https://github.com/kai-scheduler/KAI-Scheduler/issues/2641);
the closing comment on [#211](https://github.com/kai-scheduler/gpu-fractioning/issues/211) has the workaround.

**Check.**

```sh
kubectl describe pod <pod>
```

**Source.** [#211](https://github.com/kai-scheduler/gpu-fractioning/issues/211).
