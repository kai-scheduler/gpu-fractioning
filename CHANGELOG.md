# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- `spec.mpsDaemon.resources` on `GpuFractioningConfig`, set from the chart's
  `mpsd.resources`, overrides the mpsd container's requests and limits key by
  key. A request or limit left unset keeps the operator's default, so raising
  only `limits.memory` leaves the scheduling footprint unchanged.
- fractiond enforces GPU memory on AMD GPUs with `--gpu-vendor=amd` (`GPU_VENDOR=amd`, any case). The limit
  annotation becomes a limit of the Linux dmem cgroup controller (Linux 6.15+, `amdgpu`): it is written as
  `dmem.max` for each GPU named by PCI address in `gpus.devices`, on the container's cgroup through NRI. fractiond
  reads the host's `dmem.capacity` (`--dmem-capacity-file`) to be ready only on nodes whose GPU VRAM is a dmem
  region (re-checked every 30 s until it is, so a node whose `amdgpu` binds late becomes ready), and to refuse a container whose GPU has none with a clear error (or start it uncapped with
  `--fail-open`). Retroactive enforcement sets the missing `dmem.max` in place on containers created while
  fractiond was down, best-effort: a container it cannot update keeps running without the cap. `sm-sharing` is rejected for AMD GPUs. The operator does not deploy fractiond on AMD GPU
  nodes yet; [docs/amd](docs/amd/README.md) covers the requirements, a DaemonSet to run, how to check a limit, the
  limits of the cap, and troubleshooting.
- OpenShift is now supported by a plain `helm install`, with no platform flag.
  The chart detects it by the presence of the `security.openshift.io/v1` API
  group, then creates a `SecurityContextConstraints` and grants `use` of it to
  the daemon ServiceAccount, and points `criSocketPath` at CRI-O's socket. The
  SCC is narrower than the built-in `privileged` — host network, host ports and
  host IPC stay off — and only the daemon ServiceAccount is granted it. New
  `openshift.enabled` overrides detection: `auto` (default), `true` for
  off-cluster renders such as `helm template`, `false` to opt out.
- New `fractioningAgent.criSocketPath` value, which resolves to
  `/run/crio/crio.sock` on OpenShift and otherwise leaves the field to its
  containerd default.
- The node daemons now get their GPU where the NVIDIA GPU Operator runs its own
  NRI plugin (`cdi.nriPluginEnabled=true`), which deletes the `nvidia`
  RuntimeClass they depended on and left mpsd crash-looping on
  `initialize NVML: ERROR_LIBRARY_NOT_FOUND` with metricsd silently reporting
  zero for every GPU metric. The operator reads `spec.cdi.nriPluginEnabled` from
  the `ClusterPolicy` and, when set, stops putting `runtimeClassName` on the
  mpsd and fractiond pods — including over an explicit `runtimeClassName`, since
  a deleted RuntimeClass cannot be honoured; the override is logged rather than
  silently dropped — and annotates them
  `nvidia.cdi.k8s.io/container.<container>: management.nvidia.com/gpu=all`
  instead, which is how the toolkit's NRI plugin grants the same GPU access the
  GPU Operator gives its own management containers. The annotation is merged
  into the pod template rather than assigned, so fractiond keeps its
  `prometheus.io/*` scrape configuration. Behaviour is unchanged wherever the
  NRI plugin is off.
- Fractional workloads now get their GPU under the GPU Operator's NRI plugin
  too. A fractional container does not request the `nvidia.com/gpu` resource, so
  the device plugin skips it and its GPU came from fractiond injecting
  `NVIDIA_VISIBLE_DEVICES` — read only by `nvidia-container-runtime`, which the
  deleted `nvidia` RuntimeClass selected. Nothing reads it in this mode (the
  CDI spec overwrites it with `void`), so the container started without a GPU
  and failed at its first CUDA call. fractiond now also requests the assigned
  GPU as the CDI device `k8s.device-plugin.nvidia.com/gpu=<uuid>` — the kind the
  device plugin publishes, named per UUID, and not subject to the namespace
  allowlist that gates the management device, so workload namespaces must *not*
  be added to it. The operator passes `--inject-cdi-device` to fractiond from
  the same `spec.cdi.nriPluginEnabled` reading, always explicitly, so a cluster
  leaving the mode rolls the behaviour back rather than keeping a stale setting.
  `NVIDIA_VISIBLE_DEVICES` is still injected, so one build serves both modes.
- New `Ready` condition reason `ManagementCDINamespaceNotAllowed`, reported when
  the GPU Operator runs its NRI plugin but the container toolkit does not permit
  the gpu-fractioning namespace to request management CDI devices. The toolkit
  allowlists namespaces through `NRI_MANAGEMENT_CDI_DEVICE_NAMESPACES` in the
  `ClusterPolicy` `spec.toolkit.env`, permits its own namespace implicitly, and
  enforces the list by *omitting* the device rather than failing container
  creation — so without this the daemons start, get no GPU, and nothing says so:
  mpsd crash-loops on an NVML error and metricsd passes its probes while every
  GPU metric reads zero. The message names the namespace and the variable to
  set. Known false positive: an installation in the GPU Operator's own namespace
  reports it, because the implicit permission is not derivable from the
  cluster-scoped `ClusterPolicy`; the message still points at a real mechanism,
  which is preferable to the silence it replaces.
- CNCF project-repository requirements, ahead of making the repository public in
  the `kai-scheduler` organization: `GOVERNANCE.md` (this repository's own
  governance — its maintainers, decision making, and how that group changes),
  `MAINTAINERS.md`, `ADOPTERS.md`, `SUPPORT.md`, `ROADMAP.md`, and
  `LICENSE-docs` (CC-BY-4.0) alongside the Apache-2.0 `LICENSE`, per CNCF
  Charter section 11. `CODE_OF_CONDUCT.md` now explicitly adopts the CNCF Code
  of Conduct and names <conduct@cncf.io> as an escalation path, and the README
  references it, carries the CNCF footer and the LF Projects
  copyright/trademark notice, and states the dual code/docs licensing.
- Open-source compliance plumbing ahead of the public release: `CLA.md`
  (Developer Certificate of Origin 1.1), `CODE_OF_CONDUCT.md`, a generated
  `THIRD-PARTY.txt` covering the 92 third-party Go modules linked into the
  shipped binaries (also shipped in every image at `/THIRD-PARTY.txt`), and the
  Apache-2.0 SPDX header on every authored file. `make license-check` and
  `make third-party-check` enforce both in CI.
- metricsd metric names are now configurable via Helm (`metricsAgent.metricNames.{gpuMemoryUsedBytes,gpuSmUtilizationPercent,gpuSmUtilizationPercentNormalized}`), and the per-pod metric labels are `namespace, pod, pod_uuid, gpu_uuid, gpu` (renamed from `pod_uid`/`gpu_index`) to integrate with external metric consumers.
- New `sm-sharing` GPU compute-sharing mode, selected per-container via `nvidia.com/container.<container-name>.gpu-compute.mode: "time-slicing" | "sm-sharing"` (defaults to `time-slicing`, today's unchanged behavior). mpsd runs a second, parameterless MPS server (`context-share` enabled, with the default socket excluded from context sharing so only containers routed to the shared server share a context — time-slicing containers keep the default socket and their memacct-enforced memory limits) alongside the default one; fractiond routes a container annotated `sm-sharing` to that shared server's socket instead, so its GPU compute is shared via MPS (concurrent SM occupancy) rather than time-sliced. Any other annotation value — including a present-but-empty one — fails container creation (or falls back to `time-slicing` under fail-open). The whole feature is gated by a new installation-time Helm value, `supportSmSharing` (defaults to `true`); disabling it reverts to pre-feature behaviour without a code rollback — mpsd reverts to its pre-feature MPS config and daemon invocation (the shared server and its required multiuser mode both go away) and fractiond rejects the `sm-sharing` annotation like any other invalid value. The toggle applies to containers created afterwards and does not migrate running ones, so stop sm-sharing workloads and confirm the shared server has no clients before disabling it.

- New installation-time Helm value `skipGpuStackVersionChecks` (defaults to
  `false`), an escape hatch that bypasses the operator's NVIDIA GPU stack version
  gates, for an installation whose versions the operator reads wrongly — an
  operand pinned by digest, a vendored ClusterPolicy, a requirement that has
  since moved — so the daemons can roll out without a code rollback. It
  disables verification only and does not make an unsupported GPU stack work:
  with the gates off, a stack that cannot enforce GPU memory limits rolls out
  anyway, `Ready` goes True, and GPU memory goes unfenced with nothing reported
  on any condition. ClusterPolicy readiness reporting and the NVIDIA driver
  version check are unaffected.

- FIPS 140-3 support. Every release now publishes a second set of images, tagged
  `<version>-fips`, whose Go binaries link the CMVP-validated Go Cryptographic
  Module (pinned to `v1.0.0`, CMVP Certificate #5247) instead of the standard
  library's own crypto; the release verifies the linked module in every binary
  before the `-fips` tag exists — it builds under `<version>-unverified-fips`,
  checks that, then promotes — so a `-fips` tag cannot ship ordinary crypto and
  the staging tag is all that remains if the check fails. A new chart
  value, `global.fipsMode`, selects between them: `off` (the default, entirely
  unchanged behaviour), `on` (FIPS images — the compliant production setting,
  needing no runtime flag because a module-linked binary already runs in FIPS
  mode and `crypto/tls` already declines non-approved options gracefully), and
  `only`, which additionally sets `GODEBUG=fips140=only,tlsmlkem=0` on the
  operator and on every daemon it builds, making calls into non-approved
  algorithms fail loudly. Per upstream Go, `only` is a best-effort mode for
  testing and assessment that is crash-prone by design and not intended for
  production; `tlsmlkem=0` accompanies it because `crypto/tls` otherwise
  prefers a hybrid key exchange whose implementation calls an unapproved
  primitive, which fails every outbound TLS handshake. The suffix is applied to
  the resolved image tag, so FIPS selection composes with per-image version
  pinning rather than overriding it, and any value other than the three above
  fails the render instead of silently falling back to non-FIPS images. Locally,
  `make docker-build FIPS=1` produces the same variants. See
  [`docs/fips/README.md`](docs/fips/README.md) for scope — this covers the Go
  cryptography in binaries built from this repository, not base-image OS crypto
  or libraries loaded from the host driver stack.
- Releases from this point on also tag the Helm chart without the `v` prefix,
  so semver ranges such as `--version "~0.1.0"` resolve. Earlier releases are
  not backfilled.
- [`docs/troubleshooting.md`](docs/troubleshooting.md) covers common install
  and runtime problems: for each, the symptom, the cause, a `kubectl` check and
  the fix. It is linked from the README's Install section.

### Changed
- The `Ready` condition message on `GpuFractioningConfig` now says how many nodes
  a failing component is down on, e.g. `not ready: MpsdReady (7 of 10 pods ready)`
  instead of `not ready: MpsdReady`, so one bad node is distinguishable from all
  of them. The `Ready` reason is unchanged.
- All four images move to new base images. `operator` and `fractiond` move from
  `nvcr.io/nvidia/distroless/go:v4.1.4` to `scratch`: both are `CGO_ENABLED=0`
  and fully static, so each image is now just the binary, its attribution and a
  CA bundle. `metricsd` (from the same distroless image) and `mpsd` (from the
  Docker Hub `nvidia/cuda:13.3.1-base-ubuntu24.04`) move to
  `nvcr.io/nvidia/cuda:13.3.1-base-ubi9`, whose glibc and OpenSSL are FIPS 140-3
  validated Red Hat modules; both are `CGO_ENABLED=1` and dlopen
  `libnvidia-ml.so`, so neither can be static. No image adds OS packages, mpsd's
  CUDA version is unchanged, and `operator` keeps `USER 1000:1000` — numeric,
  because `scratch` has no `/etc/passwd` for the chart's `runAsNonRoot`. FIPS
  behaviour is unchanged: it comes from `GOFIPS140` linking the validated Go
  Cryptographic Module into each binary, independent of the base image.
- Corrected the documented reason for mpsd using a CUDA base. The Dockerfile
  said the base supplies `nvidia-cuda-mps-control`; no `nvidia/cuda` image ships
  that binary. The NVIDIA container runtime injects it from the host driver
  because the container requests `NVIDIA_DRIVER_CAPABILITIES=compute,utility`.
  mpsd needs the base for glibc and for `/usr/bin/test`, which its readiness and
  liveness probes exec against the MPS control socket.
- All four images now build from an NVIDIA-approved base container. `operator`,
  `fractiond` and `metricsd` move from `gcr.io/distroless/*` to
  `nvcr.io/nvidia/distroless/go:v4.0.8`; `mpsd` stays on the approved public
  `nvidia/cuda` base. No OS packages are added on top of any base. The operator
  container now runs as uid **1000** (the base image's `nvs` user) instead of
  65532, and `fractiond` and `metricsd` set `USER 0:0` explicitly because the
  new base defaults to a non-root user and both need root (the NRI socket and
  NVML respectively).
- The GPU Operator dependency check now gates on the operand versions gpu-fractioning actually depends on — **container toolkit v1.20.1** and **device plugin v0.20.1**, read from the `ClusterPolicy` `spec.toolkit.version` and `spec.devicePlugin.version` — instead of inferring them from the GPU Operator version, which is no longer gated at all where a `ClusterPolicy` exists. v26.7.1 is still the first release whose defaults satisfy both operands, but the operator version was never the real requirement: each operand version is independently overridable, so the old check rejected working clusters (v26.7.0 with the operands overridden, as the README documented) and admitted broken ones (v26.7.1 or newer with the toolkit pinned below its floor, where fractiond injects GPU-memory limits that no CDI hook applies and GPU memory goes unfenced with nothing reported). An operand below its minimum is now reported on the `Ready` condition with the new reason `GPUOperandVersionUnsupported` and the node-level daemons are not rolled out. An operand left unset on the `ClusterPolicy` runs the GPU Operator's own build default, so it is resolved through the GPU Operator floor, which stays at **v26.7.1** — the first release whose defaults satisfy both operands. That inference is valid precisely because nothing pinned the operand, and so is not applied to one that is pinned. An operand pinned to an opaque tag such as a digest is neither: the GPU Operator version says nothing about it and an unreadable version is not evidence of an unsupported one, so it does not block. The same floor covers installs with no `ClusterPolicy` at all, where the version comes from the OLM `ClusterServiceVersion` and no operand versions are readable; an install that overrode its operands on top of an older operator is rejected there, since the overrides are invisible — `skipGpuStackVersionChecks` covers it. Distro-suffixed toolkit tags (`v1.20.1-ubuntu20.04`) compare on their release core, since as semver prereleases they would order *below* the floor they meet.

### Fixed
- fractiond rejects a GPU memory annotation whose byte count does not fit in an
  int64. Such a value used to wrap around: `18446744074783293440` (2^64 bytes
  plus 1 GiB) and `-18446744072635809792` were both accepted as 1024 MiB.
- fractiond no longer qualifies a device assignment the scheduler had already
  qualified. `gpus.devices` is the scheduler's output and KAI Scheduler names
  each GPU as a CDI device — `k8s.device-plugin.nvidia.com/gpu=<uuid>` —
  whenever the NVIDIA device plugin runs in CDI mode. Where the GPU Operator
  also runs its NRI plugin, fractiond prepended the same kind a second time and
  requested `k8s.device-plugin.nvidia.com/gpu=k8s.device-plugin.nvidia.com/gpu=<uuid>`,
  which no runtime can resolve, so every fractional pod stayed in
  `CreateContainerError`. The NRI plugin is a CDI delivery path, so the two
  conditions coincide and this was the default in that mode rather than a rare
  overlap. An assignment that already names a CDI device is now requested as it
  stands, kind included; a bare UUID is qualified as before. Regression in
  v0.1.7.
- mpsd no longer tries to start the MPS control daemon on a node whose NVIDIA
  driver is older than r615. The `-p 3` and `-a` flags it passes belong to the
  MPS v3 interface, and a pre-r615 `nvidia-cuda-mps-control` rejects them with
  its usage text and exit code 0, which the supervisor retried five times as an
  unexpected clean exit before the pod went into `CrashLoopBackOff` with the
  cause buried under the help output. mpsd already reads the driver major via
  NVML before starting MPS; it now checks it against the same minimum the
  operator's dependency check uses and exits with a message naming the driver
  and the minimum. The operator still reports the node as
  `GPUDriverVersionUnsupported`.
- The mpsd container's default memory limit is raised from 256Mi to 1Gi. The
  MPS control daemon's memory is mostly driver host allocations charged to the
  pod's cgroup and grows with the number of GPUs on the node, so on a 4-GPU
  host mpsd was OOM-killed at startup with the processes' own RSS under 70Mi,
  the node's `gpu-fractioning.nvidia.com/Ready` condition went `False` and
  every fractional pod was rejected from it. The limit could not be changed:
  the operator reverts edits to the DaemonSet it manages. Requests are
  unchanged, so the daemons' scheduling footprint is the same.
- The fractiond DaemonSet pods now run as the gpu-fractioning daemon ServiceAccount rather than the namespace's `default`. Neither fractiond nor its metricsd sidecar calls the Kubernetes API, so no ServiceAccount was set and the pods fell back to `default` — reasonable on Kubernetes, where it avoids mounting a credential nothing uses, and fatal on OpenShift, where a privileged pod is admitted against the `SecurityContextConstraints` granted to its ServiceAccount. The pods are privileged with host PID and host path mounts, which no default SCC permits, so the DaemonSet rolled out to zero pods: `get daemonset` showed the desired count with none current, the reason appeared only as a `FailedCreate` event on the DaemonSet, and the `GpuFractioningConfig` reported `FractiondReady=False` with a rollout in progress that would never finish. mpsd was unaffected, having a ServiceAccount already because it patches a node label. The ServiceAccount is now set for identity rather than access, and `automountServiceAccountToken: false` keeps the credential unmounted — SCC admission reads the ServiceAccount name, not its token, so declining the token costs nothing. Granting the SCC to the `default` ServiceAccount would also have worked, and was rejected: it privileges every pod in the namespace that happens to use it.
- A GPU Operator installed through OLM no longer fails the GPU stack version gate for a version it does publish. The gate reads the operator's own version only to resolve an operand the `ClusterPolicy` leaves unset, and it read it only from that resource's `app.kubernetes.io/version` label, falling back to the OLM `ClusterServiceVersion` solely when no `ClusterPolicy` was readable at all. An OLM install satisfies neither branch: it creates a `ClusterPolicy` from the bundle's `alm-examples`, which carries no labels and pins no operand versions, so both operands counted as defaulted, the label resolved to empty, and `GpuFractioningConfig` reported `Ready=False` with `GPUOperatorVersionUnsupported` saying the version was missing — on a current, fully supported operator. A Helm-installed GPU Operator was unaffected, since its chart both labels the `ClusterPolicy` and pins the operands, so the failure appeared only on OpenShift, where OLM is how the GPU Operator normally arrives. The only ways out were labelling another operator's resource by hand or disabling the gate wholesale with `skipGpuStackVersionChecks`, which also stops gating a stack that genuinely cannot fence GPU memory. The `ClusterServiceVersion` is now consulted whenever the `ClusterPolicy` yields no readable version, not only when the `ClusterPolicy` is absent. Precedence is unchanged where a version is readable: a labelled `ClusterPolicy` still wins over a stale CSV left by an earlier OLM revision, pinned operands are still compared directly and never inferred from the operator version, and a genuine CSV below the floor still blocks exactly as before. The message for a version below the floor now also names where that version was read from, as the messages for a missing or unparseable one already did — with two sources now reaching that check, a bare version number left the reader guessing which object to go and look at.
- The GPU Operator version is no longer read from a `ClusterServiceVersion` belonging to another vendor. Where no `ClusterPolicy` is readable the installed version is discovered from OLM, and the CSV was matched on its name prefix alone — which is not unique to NVIDIA, and in particular matches operators that stand in for the GPU Operator in test clusters. On such a cluster the stand-in's own version was read as the GPU Operator's, compared against the `v26.7.1` floor, and reported as `GPUOperatorVersionUnsupported`, leaving `GpuFractioningConfig` not ready over a version that was never the GPU Operator's. The same cluster without OLM was unaffected, since with no CSV to find the version gate is skipped, so the failure appeared only on OpenShift. A CSV that declares a vendor other than NVIDIA in `spec.provider.name` is now passed over as though it were absent, which leaves the version gate skipped rather than failed; the vendor is matched as a case-insensitive substring, since the certified operator publishes `NVIDIA Corporation`. The field is optional, so a CSV that omits it is still gated on the name prefix alone, as before. A genuine GPU Operator CSV below the floor is still reported exactly as before.
- The fractiond and mpsd DaemonSets can now tolerate taints on the GPU nodes they target, through the new `GpuFractioningConfig` field `spec.tolerations` and the Helm value `daemonTolerations` that sets it. Previously the daemons carried no tolerations at all and there was no way to give them any, so on a cluster whose GPU nodes are tainted — the usual arrangement for keeping non-GPU work off them — they simply never scheduled: the nodes reported no `gpu-fractioning.nvidia.com/Ready` condition (`ConditionNotFound`), and KAI-Scheduler rejected every fractional GPU workload from them. The chart-level `tolerations` did not help, as it applies to the controller Deployment rather than the daemons, mirroring `nodeSelector`. `daemonTolerations` defaults to the conventional `nvidia.com/gpu` `Exists`/`NoSchedule` toleration, matching the GPU Operator's own daemons; setting it replaces that default rather than adding to it, so keep the `nvidia.com/gpu` entry unless the nodes genuinely do not carry that taint. Unlike `spec.nodeSelector` the field is mutable — it does not change which nodes the operator considers in scope, only whether the daemons can land on them.
- The fractiond and mpsd pods now carry the NVIDIA GPU Operator's third-party GPU client label, `nvidia.com/gpu.deploy.client: "true"`, in their nodeSelector, so a GPU Operator upgrade evicts them before it unloads the NVIDIA driver. Previously the daemons were invisible to the upgrade: its pod-deletion step selects only pods that requested the `nvidia.com/gpu` resource — which these deliberately do not, taking GPUs through the nvidia runtime instead — and both that step and the drain fallback hardcode `IgnoreAllDaemonSets`. The existing nodeAffinity on `nvidia.com/gpu-driver-upgrade-state` was therefore the only thing that drained them, and it only fires once something sets that label, which a `helm upgrade` of the GPU Operator does not always do (the driver DaemonSet is always `OnDelete`, so an *absent* driver pod is recreated from the new template outside the upgrade state machine). mpsd then kept the kernel module pinned through `nvidia-cuda-mps-control`, the unload failed with `resource temporarily unavailable`, and `nvidia-driver-daemonset` entered CrashLoopBackOff, taking the node's GPUs down until an admin intervened. Unlike the upgrade-state label, the GPU Operator always maintains this one and waits for the labelled pods to terminate before unloading the driver, which also closes the race where mpsd was still inside its graceful MPS shutdown window. The label is added by the operator when it builds the DaemonSets rather than required in `spec.nodeSelector`, which is immutable, so existing `GpuFractioningConfig` resources need no change. The `nvidia.com/gpu-driver-upgrade-state` nodeAffinity is retained as a second, independent drain signal. Requires GPU Operator v26.7.0 or newer, which is already below the minimum supported version.
- fractiond now injects the GPU-memory limits under the names their consumer actually reads: `NVIDIA_GPU_MEMORY_REQUEST` and `NVIDIA_GPU_MEMORY_LIMIT`, singular where they were previously plural. The NVIDIA container toolkit's `apply-cuda-memory-limits` CDI hook looks both up by exact name and returns early when it finds neither, so under the plural spelling an injected limit was never applied and the container's GPU memory went unfenced. The values are unchanged (whole MiB). The retroactive-enforcement audit looks for the new names as well, so it does not mistake a correctly injected container for one that slipped through.
- The mpsd pod now runs with `hostPID: true`, without which MPS memory accounting could not register any client and GPU memory limits went unenforced. The MPS control daemon identifies a client by the PID in its socket's peer credentials, and the kernel only translates that PID for the daemon's own PID namespace or a descendant of it; from inside its own pod namespace mpsd therefore saw every workload container as pid 0, logged `[memacct] failed to register client pid 0`, and attributed memory-accounting events to `target=unknown`. The host PID namespace is an ancestor of every container's, so PIDs and their cgroups now resolve. Workloads require no change.
- fractiond now defaults a missing GPU-memory request or limit from the other (so `request == limit`). A container that annotates only `.request` now also gets `NVIDIA_GPU_MEMORY_LIMIT` injected (enforced at the requested size instead of being unbounded), and a container that annotates only `.limit` gets `NVIDIA_GPU_MEMORY_REQUEST` populated. The retroactive-enforcement audit applies the same defaulting.
- Installing or upgrading the chart against a cluster that already has the `GpuFractioningConfig` CRD no longer fails with `gpufractioningconfigs.gpu-fractioning.kai.scheduler already exists`. The CRD was a `pre-install,pre-upgrade` hook annotated `helm.sh/resource-policy: keep`, and the two annotations were mutually exclusive: `keep` left the CRD behind on `helm uninstall`, while Helm installs hook resources with a plain `Create` that has no already-exists tolerance, and the `before-hook-creation` delete policy that would have cleared the way is explicitly skipped for `CustomResourceDefinition`. Every reinstall failed on it, and so did every `helm upgrade` — the `pre-upgrade` hook could only ever try to re-create the CRD the `pre-install` hook had made. Nothing caught it because CI installs into a fresh cluster each run. The CRD now ships in the chart's `crds/` directory, where Helm skips it if it is already present, keeps it on uninstall (so existing `GpuFractioningConfig` data survives), and creates and waits for it before rendering — which also closes the CRD-establishment race with the post-install `default` `GpuFractioningConfig` hook that the `pre-install` annotation had been added to paper over.
- The `GpuFractioningConfig` CRD is no longer maintained in two places. `operator/config/crd/bases/` held the controller-gen output and was what the controller's envtest suite loaded, while the chart carried a second, hand-written copy that was what actually shipped — the two were never checked against each other. They happened to agree on every field, CEL rule and default, but only because nobody had yet added a field to the Go types without hand-editing the chart: had they, the controller tests would have passed against a schema the API server never saw and the new field would have been pruned on a cluster. `make manifests` now generates straight into `operator/charts/crds/`, envtest loads that same file, and `operator/config/crd/bases/` is gone. The generated schema fully expands `spec.metricsAgent.volumes` and `volumeMounts` from `corev1.Volume`/`VolumeMount`, where the hand-written copy had collapsed them to `x-kubernetes-preserve-unknown-fields`, so those fields are now validated at admission instead of accepted unchecked.
- New `make manifests-check`, run by `make validate` and as a required PR check, fails when regenerating the CRD or the deepcopy code would change anything — that is, when the Go types in `api/` and the generated output have drifted.
- The chart now updates the `GpuFractioningConfig` CRD on `helm upgrade`, via a new `pre-install`/`pre-upgrade` hook Job (`crd-upgrader`) that server-side applies it. Helm installs a chart's `crds/` directory once and never revisits it, so without this a release that changed the CRD schema would appear to upgrade cleanly while the API server silently pruned every new field. The Job runs the operator image's new `apply-crds` subcommand against the CRDs embedded in that image, so no additional image is built, scanned or mirrored, and the FIPS variant follows `global.fipsMode` like every other container. It applies with force-conflicts (the existing CRD is owned by Helm's field manager) and waits for `Established` before the install proceeds. The Job and its RBAC are created and deleted with the hook; the ClusterRole restricts `get`/`patch`/`update` by `resourceNames` to this chart's own CRD. Set the new `crdUpgrader.enabled=false` to opt out where CRDs are managed externally, in which case apply `crds/` with `kubectl` before upgrading — see the Upgrading section of the README.
- The `default` `GpuFractioningConfig` is now an ordinary release resource
  instead of a `post-install`/`post-upgrade` hook. Helm applies its
  `before-hook-creation` delete policy to a hook that declares none, so every
  `helm upgrade`, values-only ones included, deleted the CR and recreated it: the
  operator ran its node cleanup, the DaemonSets the CR owns were garbage
  collected, mpsd stopped the MPS control daemon on every GPU node, and fractiond
  was absent while the CR came back, so containers created in that window got no
  limits. And since hook resources are not part of the release, `helm uninstall`
  left the CR, its finalizer and the privileged DaemonSets behind while removing
  their RBAC. Upgrades now patch the CR in place, and a new `pre-delete` hook Job
  (`config-cleanup`, the operator image's `delete-configs` subcommand, toggled by
  `configCleanup.enabled`) deletes the CR and waits for the operator's cleanup
  before Helm removes the operator, because Helm deletes custom resources last.
  The first upgrade from a release that created the CR as a hook needs
  `helm upgrade --take-ownership` (Helm 3.17 or later) or a one-time
  `kubectl label`/`annotate` of the CR, described in the README's Upgrading
  section; the CR keeps its UID and the DaemonSets it owns are left in place.
