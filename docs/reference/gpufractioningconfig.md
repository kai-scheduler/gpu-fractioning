# GpuFractioningConfig reference

Every `GpuFractioningConfig` field, its default and its Helm value. The CR is
cluster-scoped, must be named `default`, and is created by the chart.

- **Source of truth:** [`api/v1alpha1/gpufractioningconfig_types.go`](../../api/v1alpha1/gpufractioningconfig_types.go)
  and the code under [Where defaults come from](#where-defaults-come-from). If this
  page disagrees, the code wins.
- **Defaults:** most fields have no CRD default; when unset, the daemon's own
  default applies. The table shows the effective value.
- **Immutable:** only `spec.nodeSelector`. Other fields can change on a live
  cluster; the operator rolls the DaemonSets.
- **Helm "—":** no chart value; edit the CR directly.

## `spec`

| Field | Type | Default | Helm value | Effect |
| --- | --- | --- | --- | --- |
| `nodeSelector` | map of string | required; chart sets `nvidia.com/gpu.present: "true"` | — | Nodes for fractiond and mpsd. **Immutable.** The operator adds `nvidia.com/gpu.deploy.client=true` itself. |
| `tolerations` | list of [Toleration](https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/pod-v1/#scheduling) | chart sets `nvidia.com/gpu` `Exists` `NoSchedule` | `daemonTolerations` | Tolerations for fractiond and mpsd. The Helm value replaces the default. |
| `runtimeClassName` | string | `nvidia` | `runtimeClassName` | RuntimeClass for GPU daemon pods; `""` uses the node default. Ignored in GPU Operator NRI mode. |
| `fractioningAgent` | object | [below](#specfractioningagent) | — | fractiond settings. |
| `metricsAgent` | object | [below](#specmetricsagent) | — | metricsd settings. |
| `mpsDaemon` | object | [below](#specmpsdaemon) | — | mpsd settings. |

## `spec.fractioningAgent`

fractiond, the NRI plugin that applies GPU memory limits.

| Field | Type | Default | Helm value | Effect |
| --- | --- | --- | --- | --- |
| `annotationPrefix` | string | `nvidia.com/container.` | — | Prefix of the per-container annotations. Must match the scheduler. |
| `failOpen` | bool | `false` | — | `true` starts a container with a malformed annotation without a GPU memory limit, instead of failing it. |
| `nriSocketPath` | string | `/var/run/nri/nri.sock` | — | Runtime NRI socket. |
| `criSocketPath` | string | `/run/containerd/containerd.sock` | `fractioningAgent.criSocketPath` (OpenShift: `/run/crio/crio.sock`) | CRI socket for retroactive enforcement. A wrong path fails silently. |
| `retroactiveEnforcement` | bool | `true` if `fractioningAgent` is set (even `{}`); off if it's omitted | — | On NRI (re)connect, stop fractional containers started without limits. The chart always sets `fractioningAgent: {}`. |
| `logLevel` | string | `info` | `fractioningAgent.logLevel` | `debug`, `info`, `warn`, `error`. |
| `retryInterval` | duration | `5s` | — | NRI reconnect wait; doubles, capped at 60s. |
| `stableThreshold` | duration | `5m` | — | Uptime that resets the retry budget. |
| `maxRetries` | int | `0` (unlimited) | — | NRI retries before exiting. |
| `readinessPort` | int, 1–65535 | `8093` | — | `/readyz` and probe port. |

## `spec.metricsAgent`

metricsd, the per-pod GPU metrics sidecar.

| Field | Type | Default | Helm value | Effect |
| --- | --- | --- | --- | --- |
| `enabled` | bool | `false` (chart: `true`) | `metricsAgent.enabled` | Adds the sidecar. |
| `logLevel` | string | `info` | `metricsAgent.logLevel` (undeclared in `values.yaml`) | `debug`, `info`, `warn`, `error`. |
| `address` | string | `:2112` | — | Listen address; its port is used for probes and `prometheus.io/port`. Unparseable falls back to 2112. |
| `path` | string | `/metrics` | — | Metrics path. |
| `volumes` | list of [Volume](https://kubernetes.io/docs/reference/kubernetes-api/config-and-storage-resources/volume/) | none | `metricsAgent.volumes` (undeclared) | Extra pod volumes, e.g. an alternative NVML. |
| `volumeMounts` | list of VolumeMount | none | `metricsAgent.volumeMounts` (undeclared) | Extra metricsd mounts; must name a volume from `volumes`. |
| `metricNames.gpuMemoryUsedBytes` | string | `gpu_fractioning_gpu_memory_used_bytes` | `metricsAgent.metricNames.*` | Renames the metric; labels are fixed. |
| `metricNames.gpuSmUtilizationPercent` | string | `gpu_fractioning_gpu_sm_utilization_percent` | `metricsAgent.metricNames.*` | Renames the metric. |
| `metricNames.gpuSmUtilizationPercentNormalized` | string | `gpu_fractioning_gpu_sm_utilization_percent_normalized` | `metricsAgent.metricNames.*` | Renames the metric. |

## `spec.mpsDaemon`

mpsd, which supervises the NVIDIA MPS control daemon.

| Field | Type | Default | Helm value | Effect |
| --- | --- | --- | --- | --- |
| `logLevel` | string | `info` | — | `debug`, `info`, `warn`, `error`. |
| `backoff` | duration | `5s` | — | Restart wait after a crash; doubles, capped at 60s. |
| `maxRetries` | int | `5` | — | Restarts in a row before exiting; `0` is unlimited. |
| `stableThreshold` | duration | `5m` | — | Uptime that resets the restart budget. |
| `gracefulStopDelay` | duration | `60s` | — | Wait for MPS to quit before killing it. Pod grace period is this plus 15s. |
| `resources` | [ResourceRequirements](https://kubernetes.io/docs/reference/kubernetes-api/workload-resources/pod-v1/#resources) | requests 50m CPU, 64Mi memory, 100Mi ephemeral; limit 1Gi memory | `mpsd.resources` | Per-key override; unset keys keep defaults. Raise memory on many-GPU nodes. |

## Where defaults come from

| Component | Source |
| --- | --- |
| CRD (`retroactiveEnforcement`) | [`api/v1alpha1/gpufractioningconfig_types.go`](../../api/v1alpha1/gpufractioningconfig_types.go) |
| Operator | [`operator/internal/common/daemonmgr/`](../../operator/internal/common/daemonmgr), [`operator/internal/fractioningmanager/components/`](../../operator/internal/fractioningmanager/components) |
| fractiond | [`fractioning-manager/fractiond/cmd/flags.go`](../../fractioning-manager/fractiond/cmd/flags.go), [`fractioning-manager/common/configuration/configuration.go`](../../fractioning-manager/common/configuration/configuration.go) |
| metricsd | [`fractioning-manager/metricsd/cmd/flags.go`](../../fractioning-manager/metricsd/cmd/flags.go), [`fractioning-manager/metricsd/internal/metrics/`](../../fractioning-manager/metricsd/internal/metrics) |
| mpsd | [`fractioning-manager/mpsd/cmd/flags.go`](../../fractioning-manager/mpsd/cmd/flags.go), [`fractioning-manager/mpsd/internal/supervisor.go`](../../fractioning-manager/mpsd/internal/supervisor.go) |
| Chart | [`operator/charts/values.yaml`](../../operator/charts/values.yaml), [`operator/charts/templates/default-cr.yaml`](../../operator/charts/templates/default-cr.yaml) |

Status conditions are described in the [README](../../README.md#gpufractioningconfig-reference).
