// Copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"flag"
	"time"

	"github.com/kai-scheduler/gpu-fractioning/fractioning-manager/common/configuration"
	"github.com/kai-scheduler/gpu-fractioning/fractioning-manager/common/mapping/fsstore"
	"github.com/kai-scheduler/gpu-fractioning/fractioning-manager/fractiond/internal"
	"github.com/kai-scheduler/gpu-fractioning/pkg/env"
)

const (
	defaultNRISocketPath = "/var/run/nri/nri.sock"
	defaultCRISocketPath = "/run/containerd/containerd.sock"

	// defaultReadinessPort serves /readyz when --readiness-port is not passed.
	// The operator only passes the flag when spec.readinessPort is set;
	// otherwise its probe targets this same default (see
	// operator/internal/fractioningmanager/components/fractiond), so the two must match.
	defaultReadinessPort = 8093
)

type cliFlags struct {
	// pluginName is the NRI plugin registration name.
	pluginName string
	// pluginIdx is the NRI plugin index; controls hook invocation order.
	pluginIdx string
	// socketPath is the NRI runtime socket path.
	socketPath string
	// annotationPrefix is the annotation prefix for GPU memory config.
	annotationPrefix string
	// mpsPipeDir is the MPS pipe directory path.
	mpsPipeDir string
	// failOpen avoids failing container creation on annotation parse errors: a
	// bad GPU memory annotation starts the container without GPU memory limits,
	// and a bad compute-mode annotation falls back to time-slicing.
	failOpen bool
	// supportSMSharing is the sm-sharing installation-time chicken bit; when
	// false, the gpu-compute.mode: sm-sharing annotation is rejected like any
	// other invalid value.
	supportSMSharing bool
	// injectCDIDevice requests each container's assigned GPU as a CDI device in
	// addition to NVIDIA_VISIBLE_DEVICES. Set by the operator from the GPU
	// Operator's spec.cdi.nriPluginEnabled, where the env var reaches nothing.
	injectCDIDevice bool
	// mapDir is the shared dir for the container->pod mapping handoff.
	mapDir string
	// logPodEvents logs each recorded/removed mapping event.
	logPodEvents bool
	// logLevel is the log level (debug, info, warn, error).
	logLevel string
	// retryInterval is the initial wait between NRI connection retries.
	retryInterval time.Duration
	// stableThreshold is how long a connection must last to be considered stable (resets retry budget).
	stableThreshold time.Duration
	// maxRetries is the max NRI connection retries (0 = unlimited).
	maxRetries int
	// readinessPort is the port for the /readyz readiness endpoint (0 = disabled).
	readinessPort int
	// retroactiveEnforcement stops GPU-fractioning containers missing injection on NRI reconnect.
	retroactiveEnforcement bool
	// criSocket is the CRI runtime socket used to stop containers during enforcement.
	criSocket string
	// stopTimeout is the grace period handed to the runtime per container stop.
	stopTimeout time.Duration
	// gpuVendor selects the memory enforcement: nvidia (env vars, MPS) or amd
	// (dmem cgroup limits; retroactive enforcement re-applies the limits in place).
	// Normalized to lower case.
	gpuVendor string
	// dmemCapacityFile is the host's dmem.capacity, read with --gpu-vendor=amd.
	dmemCapacityFile string
}

func parseFlags() cliFlags {
	var f cliFlags
	flag.StringVar(&f.pluginName, "plugin-name", internal.DefaultPluginName, "NRI plugin registration name")
	flag.StringVar(&f.pluginIdx, "plugin-idx", internal.DefaultPluginIdx, "NRI plugin index; controls hook invocation order")
	flag.StringVar(&f.socketPath, "socket-path", env.String("NRI_SOCKET_PATH", defaultNRISocketPath), "path to the NRI runtime socket")
	flag.StringVar(&f.annotationPrefix, "annotation-prefix", configuration.DefaultAnnotationPrefix, "annotation prefix for GPU memory config")
	flag.StringVar(&f.mpsPipeDir, "pipe-dir", configuration.DefaultMPSPipeDirectory, "MPS pipe directory path")
	flag.BoolVar(&f.failOpen, "fail-open", false, "if true, do not fail container creation on annotation parse errors: a bad GPU memory annotation starts the container without GPU memory limits, and a bad compute-mode annotation falls back to time-slicing")
	flag.BoolVar(&f.supportSMSharing, "support-sm-sharing", env.Bool("SUPPORT_SM_SHARING", true), "if false, the gpu-compute.mode: sm-sharing annotation is rejected like any other invalid value")
	flag.BoolVar(&f.injectCDIDevice, "inject-cdi-device", env.Bool("INJECT_CDI_DEVICE", false), "request each container's assigned GPU as a CDI device as well as NVIDIA_VISIBLE_DEVICES; required where the GPU Operator runs its own NRI plugin, which deletes the nvidia RuntimeClass the env var depends on")
	flag.StringVar(&f.mapDir, "map-dir", env.String("MAP_DIR", fsstore.DefaultMapDir), "shared directory for the container->pod mapping handoff read by the metrics sidecar")
	flag.BoolVar(&f.logPodEvents, "log-pod-events", env.Bool("LOG_POD_EVENTS", false), "log each recorded/removed container->pod mapping event")
	flag.StringVar(&f.logLevel, "log-level", "info", "log level (debug, info, warn, error)")
	flag.DurationVar(&f.retryInterval, "retry-interval", 5*time.Second, "initial wait between NRI connection retries")
	flag.DurationVar(&f.stableThreshold, "stable-threshold", 5*time.Minute, "connection duration considered stable (resets retry budget)")
	flag.IntVar(&f.maxRetries, "max-retries", 0, "max NRI connection retries (0 = unlimited)")
	flag.IntVar(&f.readinessPort, "readiness-port", env.Int("READINESS_PORT", defaultReadinessPort), "port for the /readyz readiness endpoint (0 disables)")
	flag.BoolVar(&f.retroactiveEnforcement, "retroactive-enforcement", env.Bool("RETROACTIVE_ENFORCEMENT", true), "on NRI (re)connect, stop GPU-fractioning containers missing injection so kubelet recreates them correctly; with --gpu-vendor=amd, set the missing dmem.max on them in place instead")
	flag.StringVar(&f.criSocket, "cri-socket", env.String("CRI_SOCKET", defaultCRISocketPath), "CRI runtime socket used to stop containers during retroactive enforcement")
	flag.DurationVar(&f.stopTimeout, "stop-timeout", 30*time.Second, "grace period handed to the runtime for each container stop during enforcement")
	flag.StringVar(&f.gpuVendor, "gpu-vendor", env.String("GPU_VENDOR", internal.VendorNVIDIA), "GPU vendor whose memory limits are enforced: nvidia, or amd (dmem cgroup limits)")
	flag.StringVar(&f.dmemCapacityFile, "dmem-capacity-file", env.String("DMEM_CAPACITY_FILE", internal.DefaultDmemCapacityFile), "with --gpu-vendor=amd: the host's /sys/fs/cgroup/dmem.capacity, mounted into the container, used to check that each GPU's VRAM is a dmem region")
	flag.Parse()
	f.gpuVendor = internal.NormalizeVendor(f.gpuVendor)
	return f
}
