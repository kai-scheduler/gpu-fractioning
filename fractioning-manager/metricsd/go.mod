module github.com/kai-scheduler/gpu-fractioning/fractioning-manager/metricsd

go 1.26.11

require (
	github.com/NVIDIA/go-nvml v0.13.5-0
	github.com/kai-scheduler/gpu-fractioning v0.0.0
	github.com/kai-scheduler/gpu-fractioning/pkg v0.0.0
	github.com/prometheus/client_golang v1.25.0
	github.com/prometheus/client_model v0.6.3
)

require (
	github.com/beorn7/perks v1.0.1 // indirect
	github.com/cespare/xxhash/v2 v2.3.0 // indirect
	github.com/klauspost/compress v1.20.2 // indirect
	github.com/munnerz/goautoneg v0.0.0-20191010083416-a7dc8b61c822 // indirect
	github.com/pandatix/go-abnf v0.5.5 // indirect
	github.com/prometheus/common v0.74.0 // indirect
	github.com/prometheus/procfs v0.22.0 // indirect
	golang.org/x/sys v0.49.0 // indirect
	google.golang.org/protobuf v1.36.12 // indirect
)

replace github.com/kai-scheduler/gpu-fractioning => ../../

replace github.com/kai-scheduler/gpu-fractioning/pkg => ../../pkg
