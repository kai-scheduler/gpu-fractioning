// Copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package injection

import (
	"slices"
	"testing"

	"github.com/kai-scheduler/gpu-fractioning/fractioning-manager/fractiond/internal/annotations"
)

// The injected names are a contract with consumers outside this repo — most
// importantly the container toolkit's apply-cuda-memory-limits CDI hook, which
// looks the GPU-memory keys up by exact string and does nothing at all when it
// finds neither. Pinning the literals here is what turns a rename into a failing
// test instead of into limits that quietly stop being enforced.
func TestInjectedEnvNames(t *testing.T) {
	want := map[string]string{
		"EnvGPUMemoryRequest": "NVIDIA_GPU_MEMORY_REQUEST",
		"EnvGPUMemoryLimit":   "NVIDIA_GPU_MEMORY_LIMIT",
		"EnvMPSPipeDirectory": "CUDA_MPS_PIPE_DIRECTORY",
		"EnvVisibleDevices":   "NVIDIA_VISIBLE_DEVICES",
	}
	got := map[string]string{
		"EnvGPUMemoryRequest": EnvGPUMemoryRequest,
		"EnvGPUMemoryLimit":   EnvGPUMemoryLimit,
		"EnvMPSPipeDirectory": EnvMPSPipeDirectory,
		"EnvVisibleDevices":   EnvVisibleDevices,
	}
	for name, wantValue := range want {
		if got[name] != wantValue {
			t.Errorf("%s = %q, want %q", name, got[name], wantValue)
		}
	}

	// AllEnvKeys is what the audit ranges over to decide whether a running
	// container was injected, so a key missing from it is a container the audit
	// cannot see.
	if len(AllEnvKeys) != len(want) {
		t.Errorf("AllEnvKeys has %d entries, want %d: %v", len(AllEnvKeys), len(want), AllEnvKeys)
	}
	for _, key := range AllEnvKeys {
		found := false
		for _, wantValue := range want {
			if key == wantValue {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("AllEnvKeys contains unexpected key %q", key)
		}
	}
}

// gpus.devices is the scheduler's output, and KAI Scheduler spells it two ways:
// bare GPU UUIDs, or CDI device names when the NVIDIA device plugin runs in CDI
// mode. The qualified cases are literals rather than CDIKindDevicePlugin + "="
// because the doubled name they guard against is also built from that constant.
func TestCDIDeviceNames(t *testing.T) {
	tests := []struct {
		name    string
		devices string
		want    []string
	}{
		{
			name:    "a bare UUID is qualified",
			devices: "GPU-abc123",
			want:    []string{"k8s.device-plugin.nvidia.com/gpu=GPU-abc123"},
		},
		{
			name:    "an already qualified name is kept",
			devices: "k8s.device-plugin.nvidia.com/gpu=GPU-abc123",
			want:    []string{"k8s.device-plugin.nvidia.com/gpu=GPU-abc123"},
		},
		{
			// The scheduler owns the identifier, kind included, so a kind
			// fractiond would not have chosen is still passed through.
			name:    "another vendor's kind is kept",
			devices: "nvidia.com/gpu=GPU-abc123",
			want:    []string{"nvidia.com/gpu=GPU-abc123"},
		},
		{
			name:    "each element is qualified on its own",
			devices: "GPU-abc123,k8s.device-plugin.nvidia.com/gpu=GPU-def456",
			want: []string{
				"k8s.device-plugin.nvidia.com/gpu=GPU-abc123",
				"k8s.device-plugin.nvidia.com/gpu=GPU-def456",
			},
		},
		{
			name:    "values naming no device are dropped",
			devices: "all",
			want:    nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := CDIDeviceNames(tt.devices)
			if !slices.Equal(got, tt.want) {
				t.Errorf("CDIDeviceNames(%q) = %v, want %v", tt.devices, got, tt.want)
			}
		})
	}
}

// The want values below are spelled out as literals rather than built from the
// configuration constants: these exact paths are the contract with mpsd (which
// renders the shared server at <pipeDir>/shared/default) and with the container
// image (which reads CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps). Deriving them
// from the same constants the code uses would make the test agree with any
// change to those constants, including a breaking one.
func TestMPSPipeMount(t *testing.T) {
	tests := []struct {
		name            string
		mpsPipeDir      string
		mode            annotations.ComputeMode
		wantSource      string
		wantDestination string
	}{
		{
			name:            "sm-sharing routes to the shared server socket",
			mpsPipeDir:      "/run/nvidia-mps",
			mode:            annotations.ComputeModeSMSharing,
			wantSource:      "/run/nvidia-mps/shared/default",
			wantDestination: "/tmp/nvidia-mps",
		},
		{
			name:            "time-slicing mounts the pipe directory as-is",
			mpsPipeDir:      "/run/nvidia-mps",
			mode:            annotations.ComputeModeTimeSlicing,
			wantSource:      "/run/nvidia-mps",
			wantDestination: "/run/nvidia-mps",
		},
		{
			// The plugin treats a missing compute-mode annotation as
			// time-slicing, but guard the zero value directly: an unset mode
			// must never select the shared socket.
			name:            "empty mode behaves as time-slicing",
			mpsPipeDir:      "/run/nvidia-mps",
			mode:            "",
			wantSource:      "/run/nvidia-mps",
			wantDestination: "/run/nvidia-mps",
		},
		{
			// The pipe directory is CRD-configurable, so only the shared
			// subpath is fixed — the host prefix has to follow the config.
			name:            "sm-sharing honors a non-default pipe directory",
			mpsPipeDir:      "/var/run/mps",
			mode:            annotations.ComputeModeSMSharing,
			wantSource:      "/var/run/mps/shared/default",
			wantDestination: "/tmp/nvidia-mps",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			source, destination := MPSPipeMount(tt.mpsPipeDir, tt.mode)
			if source != tt.wantSource {
				t.Errorf("source = %q, want %q", source, tt.wantSource)
			}
			if destination != tt.wantDestination {
				t.Errorf("destination = %q, want %q", destination, tt.wantDestination)
			}
		})
	}
}
