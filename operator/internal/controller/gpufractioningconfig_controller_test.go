// Copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"testing"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	gpufractioningv1alpha1 "github.com/kai-scheduler/gpu-fractioning/api/v1alpha1"
	"github.com/kai-scheduler/gpu-fractioning/operator/internal/common/daemonmgr"
	"github.com/kai-scheduler/gpu-fractioning/pkg/driverinfo"
)

func TestPodFailureReason(t *testing.T) {
	tests := []struct {
		name     string
		pod      corev1.Pod
		expected string
	}{
		{
			name: "regular container waiting reason",
			pod: corev1.Pod{Status: corev1.PodStatus{
				ContainerStatuses: []corev1.ContainerStatus{waitingStatus("CrashLoopBackOff")},
			}},
			expected: "CrashLoopBackOff",
		},
		{
			name: "stuck init container takes precedence",
			pod: corev1.Pod{Status: corev1.PodStatus{
				InitContainerStatuses: []corev1.ContainerStatus{waitingStatus("ImagePullBackOff")},
				ContainerStatuses:     []corev1.ContainerStatus{waitingStatus("PodInitializing")},
			}},
			expected: "ImagePullBackOff",
		},
		{
			name: "empty waiting reason falls through to phase",
			pod: corev1.Pod{Status: corev1.PodStatus{
				ContainerStatuses: []corev1.ContainerStatus{waitingStatus("")},
				Phase:             corev1.PodPending,
			}},
			expected: "Pending",
		},
		{
			name:     "failed phase",
			pod:      corev1.Pod{Status: corev1.PodStatus{Phase: corev1.PodFailed}},
			expected: "Failed",
		},
		{
			name:     "running but not ready",
			pod:      corev1.Pod{Status: corev1.PodStatus{Phase: corev1.PodRunning}},
			expected: "NotReady",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := podFailureReason(&tt.pod); got != tt.expected {
				t.Errorf("podFailureReason() = %q, expected %q", got, tt.expected)
			}
		})
	}
}

func waitingStatus(reason string) corev1.ContainerStatus {
	return corev1.ContainerStatus{
		State: corev1.ContainerState{
			Waiting: &corev1.ContainerStateWaiting{Reason: reason},
		},
	}
}

func TestBuildOptionsPropagatesTolerations(t *testing.T) {
	tolerations := []corev1.Toleration{
		{Key: "nvidia.com/gpu", Operator: corev1.TolerationOpExists, Effect: corev1.TaintEffectNoSchedule},
	}
	r := &GpuFractioningConfigReconciler{}

	opts := r.buildOptions(context.Background(), &gpufractioningv1alpha1.GpuFractioningConfig{
		Spec: gpufractioningv1alpha1.GpuFractioningConfigSpec{
			NodeSelector: map[string]string{"nvidia.com/gpu.present": "true"},
			Tolerations:  tolerations,
		},
	}, ClusterPolicy{})

	if len(opts.Tolerations) != 1 || opts.Tolerations[0] != tolerations[0] {
		t.Errorf("Tolerations = %v, want %v", opts.Tolerations, tolerations)
	}
}

func TestGpuOperatorDependencyGVKExists(t *testing.T) {
	mapper := meta.NewDefaultRESTMapper([]schema.GroupVersion{clusterPolicyGVK.GroupVersion()})
	mapper.Add(clusterPolicyGVK, meta.RESTScopeRoot)

	tests := []struct {
		name     string
		gvk      schema.GroupVersionKind
		expected bool
	}{
		{
			name:     "installed API is watchable",
			gvk:      clusterPolicyGVK,
			expected: true,
		},
		{
			name:     "absent optional API is skipped",
			gvk:      clusterServiceVersionGVK,
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := gpuOperatorDependencyGVKExists(mapper, tt.gvk)
			if err != nil {
				t.Fatalf("gpuOperatorDependencyGVKExists returned error: %v", err)
			}
			if got != tt.expected {
				t.Fatalf("gpuOperatorDependencyGVKExists(%s) = %t, expected %t", tt.gvk, got, tt.expected)
			}
		})
	}
}

// The GPU Operator deletes the nvidia RuntimeClass when it runs its NRI plugin,
// so the reconciler resolves which GPU injection mechanism the daemons get. The
// two are mutually exclusive: shipping both, or neither, leaves a daemon pod
// that either cannot be admitted or comes up without a GPU.
func TestBuildOptionsResolvesGpuInjection(t *testing.T) {
	nriEnabled := clusterPolicyWithSpec(map[string]any{"cdi": map[string]any{"nriPluginEnabled": true}})
	nriDisabled := clusterPolicyWithSpec(map[string]any{"cdi": map[string]any{"nriPluginEnabled": false}})

	tests := []struct {
		name                string
		clusterPolicy       ClusterPolicy
		specRuntimeClass    *string
		expectRuntimeClass  *string
		expectManagementCDI string
	}{
		{
			name:               "runtime class mode is unchanged",
			clusterPolicy:      nriDisabled,
			expectRuntimeClass: ptr.To(daemonmgr.DefaultRuntimeClassName),
		},
		{
			name:               "no cluster policy keeps the runtime class",
			expectRuntimeClass: ptr.To(daemonmgr.DefaultRuntimeClassName),
		},
		{
			name:                "nri mode drops the runtime class for a CDI device",
			clusterPolicy:       nriEnabled,
			expectManagementCDI: daemonmgr.ManagementCDIDeviceAll,
		},
		{
			// A RuntimeClass the GPU Operator has deleted cannot be honoured,
			// so NRI wins even when the CR names one explicitly.
			name:                "nri mode overrides an explicit runtimeClassName",
			clusterPolicy:       nriEnabled,
			specRuntimeClass:    ptr.To("custom-nvidia"),
			expectManagementCDI: daemonmgr.ManagementCDIDeviceAll,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &GpuFractioningConfigReconciler{Namespace: "gpu-fractioning"}
			config := &gpufractioningv1alpha1.GpuFractioningConfig{
				Spec: gpufractioningv1alpha1.GpuFractioningConfigSpec{RuntimeClassName: tt.specRuntimeClass},
			}

			opts := r.buildOptions(context.Background(), config, tt.clusterPolicy)

			if tt.expectRuntimeClass == nil {
				if opts.RuntimeClassName != nil {
					t.Fatalf("RuntimeClassName = %q, expected nil", *opts.RuntimeClassName)
				}
			} else if opts.RuntimeClassName == nil || *opts.RuntimeClassName != *tt.expectRuntimeClass {
				t.Fatalf("RuntimeClassName = %v, expected %q", opts.RuntimeClassName, *tt.expectRuntimeClass)
			}
			wantNRI := tt.expectManagementCDI != ""
			if opts.NRIPluginEnabled != wantNRI {
				t.Fatalf("NRIPluginEnabled = %t, expected %t", opts.NRIPluginEnabled, wantNRI)
			}

			// The decision is only worth anything if it survives into the
			// rendered DaemonSets, which is what the daemons actually run with.
			for _, daemon := range buildDaemons(&config.Spec, testMpsdAuditLogTrue, testSupportSMSharingTrue) {
				if daemon.Name() != "mpsd" {
					continue
				}
				tmpl := daemon.BuildDaemonSet(opts).Spec.Template
				gotCDI := tmpl.Annotations["nvidia.cdi.k8s.io/container.mpsd"]
				if gotCDI != tt.expectManagementCDI {
					t.Errorf("rendered mpsd CDI annotation = %q, expected %q", gotCDI, tt.expectManagementCDI)
				}
				if (tmpl.Spec.RuntimeClassName == nil) != (tt.expectRuntimeClass == nil) {
					t.Errorf("rendered mpsd runtimeClassName = %v, expected nil == %t", tmpl.Spec.RuntimeClassName, tt.expectRuntimeClass == nil)
				}
			}
		})
	}
}

// Operand versions at and below their floors, used to drive the GPU Operator
// dependency checker in the specs below.
const (
	supportedToolkitVersion      = "v1.20.1-ubuntu20.04"
	supportedDevicePluginVersion = "v0.20.1"
	oldToolkitVersion            = "v1.20.0-ubuntu20.04"
)

// clusterPolicyWithOperands is the ClusterPolicy a reconciler spec puts in front
// of the API reader. The GPU Operator version label is fixed because nothing
// gates on it once the operand versions are pinned.
func clusterPolicyWithOperands(toolkitVersion, devicePluginVersion string) *unstructured.Unstructured {
	return clusterPolicyOperandObject("v26.7.1", toolkitVersion, devicePluginVersion)
}

// clusterPolicyAPIReader serves the reconcile's single ClusterPolicy read from a
// policy the spec supplies, and delegates every other read to envtest.
//
// The reconciler reads the ClusterPolicy through its APIReader so the DaemonSet
// builders and the dependency checker share one read, and envtest serves no
// nvidia.com CRD — so a spec that needs pinned operand versions has to put them
// here. Supplying them to the checker instead leaves the reconcile reading an
// absent ClusterPolicy, which skips the version gate entirely and passes the
// spec for the wrong reason.
type clusterPolicyAPIReader struct {
	client.Reader
	policy *unstructured.Unstructured
}

func (r clusterPolicyAPIReader) List(ctx context.Context, list client.ObjectList, opts ...client.ListOption) error {
	unstructuredList, ok := list.(*unstructured.UnstructuredList)
	if !ok || unstructuredList.GetKind() != clusterPolicyGVK.Kind+"List" {
		return r.Reader.List(ctx, list, opts...)
	}
	unstructuredList.Items = []unstructured.Unstructured{*r.policy}
	return nil
}

// newGpuOperatorChecker builds a checker whose own reader serves no GPU Operator
// objects. The ClusterPolicy it gates on now arrives from the reconcile instead
// (see clusterPolicyAPIReader); its reader is consulted only for the OpenShift
// ClusterServiceVersion fallback, which these specs do not exercise.
func newGpuOperatorChecker(skipVersionChecks bool) GpuOperatorDependencyChecker {
	return NewGpuOperatorDependencyChecker(fake.NewClientBuilder().
		WithScheme(newDependencyScheme()).
		Build(), skipVersionChecks, testCheckerNamespace)
}

// Fixed args passed to every NewGpuFractioningConfigReconciler call below;
// named here purely so call sites read as words instead of bare "true, true".
const (
	testMpsdAuditLogTrue     = true
	testSupportSMSharingTrue = true
	testFIPSOnlyDisabled     = false

	// testSkipGpuStackVersionChecksDisabled keeps the GPU stack version gates on,
	// which is the default and what every reconciler test below exercises.
	testSkipGpuStackVersionChecksDisabled = false
)

var _ = Describe("GpuFractioningConfig Controller", func() {
	Context("When reconciling a resource", func() {
		const resourceName = "default"

		ctx := context.Background()

		typeNamespacedName := types.NamespacedName{
			Name: resourceName,
		}

		defaultImages := map[string]daemonmgr.ImageSpec{
			"fractiond": {Repository: "example.com/fractiond", Tag: "test"},
			"mpsd":      {Repository: "example.com/mpsd", Tag: "test"},
		}

		BeforeEach(func() {
			By("creating the custom resource for the Kind GpuFractioningConfig")
			resource := &gpufractioningv1alpha1.GpuFractioningConfig{
				ObjectMeta: metav1.ObjectMeta{
					Name: resourceName,
				},
				Spec: gpufractioningv1alpha1.GpuFractioningConfigSpec{
					NodeSelector: map[string]string{"nvidia.com/gpu.present": "true"},
				},
			}
			Expect(k8sClient.Create(ctx, resource)).To(Succeed())
		})

		AfterEach(func() {
			resource := &gpufractioningv1alpha1.GpuFractioningConfig{}
			err := k8sClient.Get(ctx, typeNamespacedName, resource)
			Expect(err).NotTo(HaveOccurred())

			By("Cleanup the specific resource instance GpuFractioningConfig")
			Expect(k8sClient.Delete(ctx, resource)).To(Succeed())

			// Reconciling registers the node-condition cleanup finalizer, so
			// deletion only completes after another reconcile releases it.
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient, k8sClient, k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)
			_, err = controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())

			Eventually(func() bool {
				return apierrors.IsNotFound(k8sClient.Get(ctx, typeNamespacedName, &gpufractioningv1alpha1.GpuFractioningConfig{}))
			}).Should(BeTrue())
		})

		It("should reject changing nodeSelector on a live resource (immutable)", func() {
			resource := &gpufractioningv1alpha1.GpuFractioningConfig{}
			Expect(k8sClient.Get(ctx, typeNamespacedName, resource)).To(Succeed())

			resource.Spec.NodeSelector = map[string]string{"nvidia.com/gpu.present": "false"}
			err := k8sClient.Update(ctx, resource)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("nodeSelector is immutable"))
		})

		It("should successfully reconcile the resource", func() {
			By("Reconciling the created resource")
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient, k8sClient, k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)

			_, err := controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())
		})

		It("should check dependencies and not requeue after a healthy reconcile with a supported GPU Operator", func() {
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient,
				clusterPolicyAPIReader{
					Reader: k8sClient,
					policy: clusterPolicyWithOperands(supportedToolkitVersion, supportedDevicePluginVersion),
				},
				k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)
			controllerReconciler.GpuOperatorChecker = newGpuOperatorChecker(false)

			result, err := controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(reconcile.Result{}))

			var updated gpufractioningv1alpha1.GpuFractioningConfig
			Expect(k8sClient.Get(ctx, typeNamespacedName, &updated)).To(Succeed())
			ready := meta.FindStatusCondition(updated.Status.Conditions, daemonmgr.ConditionReady)
			Expect(ready).NotTo(BeNil())
			Expect(ready.Status).To(Equal(metav1.ConditionTrue))
			Expect(ready.Reason).To(Equal(daemonmgr.ReasonAllComponentsReady))
		})

		It("should mark Ready false when a GPU Operator operand is downgraded while daemons stay healthy", func() {
			// Two reconcilers rather than one with a mutated field: the
			// downgrade is a change to what the API server serves, and the
			// daemons and Ready=True persist in between, which is what makes
			// this a transition and not a cold start.
			newReconciler := func(toolkitVersion string) *GpuFractioningConfigReconciler {
				r := NewGpuFractioningConfigReconciler(
					k8sClient,
					clusterPolicyAPIReader{
						Reader: k8sClient,
						policy: clusterPolicyWithOperands(toolkitVersion, supportedDevicePluginVersion),
					},
					k8sClient.Scheme(), record.NewFakeRecorder(10),
					"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
					testSkipGpuStackVersionChecksDisabled,
				)
				r.GpuOperatorChecker = newGpuOperatorChecker(false)
				return r
			}

			_, err := newReconciler(supportedToolkitVersion).Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())

			result, err := newReconciler(oldToolkitVersion).Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(reconcile.Result{}))

			var updated gpufractioningv1alpha1.GpuFractioningConfig
			Expect(k8sClient.Get(ctx, typeNamespacedName, &updated)).To(Succeed())
			ready := meta.FindStatusCondition(updated.Status.Conditions, daemonmgr.ConditionReady)
			Expect(ready).NotTo(BeNil())
			Expect(ready.Status).To(Equal(metav1.ConditionFalse))
			Expect(ready.Reason).To(Equal(daemonmgr.ReasonGPUOperandVersionUnsupported))
			Expect(ready.Message).To(ContainSubstring(oldToolkitVersion))
		})

		It("should keep Ready true on an unsupported GPU Operator operand version when the version checks are bypassed", func() {
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient,
				clusterPolicyAPIReader{
					Reader: k8sClient,
					policy: clusterPolicyWithOperands(oldToolkitVersion, supportedDevicePluginVersion),
				},
				k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				true,
			)
			// The bypass reaches the checker the reconciler builds for itself,
			// not just the one this test substitutes below.
			Expect(controllerReconciler.GpuOperatorChecker.skipVersionChecks).To(BeTrue())
			controllerReconciler.GpuOperatorChecker = newGpuOperatorChecker(true)

			result, err := controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())
			Expect(result).To(Equal(reconcile.Result{}))

			var updated gpufractioningv1alpha1.GpuFractioningConfig
			Expect(k8sClient.Get(ctx, typeNamespacedName, &updated)).To(Succeed())
			ready := meta.FindStatusCondition(updated.Status.Conditions, daemonmgr.ConditionReady)
			Expect(ready).NotTo(BeNil())
			Expect(ready.Status).To(Equal(metav1.ConditionTrue))
			Expect(ready.Reason).To(Equal(daemonmgr.ReasonAllComponentsReady))
		})

		It("should tolerate missing GPU Operator sources and retry sooner when daemon readiness is false", func() {
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient, k8sClient, k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", nil, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)

			result, err := controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())
			Expect(result.RequeueAfter).To(Equal(requeueInterval))

			var updated gpufractioningv1alpha1.GpuFractioningConfig
			Expect(k8sClient.Get(ctx, typeNamespacedName, &updated)).To(Succeed())
			ready := meta.FindStatusCondition(updated.Status.Conditions, daemonmgr.ConditionReady)
			Expect(ready).NotTo(BeNil())
			Expect(ready.Status).To(Equal(metav1.ConditionFalse))
			Expect(ready.Reason).To(Equal(daemonmgr.ReasonComponentNotReady))
			Expect(ready.Message).To(ContainSubstring("FractiondReady"))
		})

		It("should update observedGeneration on reconcile", func() {
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient, k8sClient, k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)

			_, err := controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: typeNamespacedName,
			})
			Expect(err).NotTo(HaveOccurred())

			var updated gpufractioningv1alpha1.GpuFractioningConfig
			Expect(k8sClient.Get(ctx, typeNamespacedName, &updated)).To(Succeed())
			Expect(updated.Status.ObservedGeneration).To(Equal(updated.Generation))
		})

		It("should handle not-found resources gracefully", func() {
			controllerReconciler := NewGpuFractioningConfigReconciler(
				k8sClient, k8sClient, k8sClient.Scheme(), record.NewFakeRecorder(10),
				"default", defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)

			_, err := controllerReconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: types.NamespacedName{
					Name:      "nonexistent",
					Namespace: "default",
				},
			})
			Expect(err).NotTo(HaveOccurred())
		})
	})

	Context("When deleting a resource", func() {
		// The CRD's CEL rule enforces a singleton CR named "default".
		const (
			resourceName = "default"
			namespace    = "gpu-fractioning-delete-test"
		)

		ctx := context.Background()

		typeNamespacedName := types.NamespacedName{Name: resourceName}
		selectorLabels := map[string]string{"gpu-fractioning-test/target": "true"}

		var (
			reconciler   *GpuFractioningConfigReconciler
			createdNodes []string
		)

		// gpuFractioningConditionOf returns the node's gpu-fractioning.nvidia.com/Ready
		// condition, or nil if the node does not carry it.
		gpuFractioningConditionOf := func(nodeName string) *corev1.NodeCondition {
			node := &corev1.Node{}
			ExpectWithOffset(1, k8sClient.Get(ctx, types.NamespacedName{Name: nodeName}, node)).To(Succeed())
			for i := range node.Status.Conditions {
				if string(node.Status.Conditions[i].Type) == daemonmgr.NodeConditionType {
					return &node.Status.Conditions[i]
				}
			}
			return nil
		}

		createNode := func(name string, labels map[string]string, withCondition bool) {
			nodeLabels := make(map[string]string, len(labels))
			for key, value := range labels {
				nodeLabels[key] = value
			}
			node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, Labels: nodeLabels}}
			ExpectWithOffset(1, k8sClient.Create(ctx, node)).To(Succeed())
			createdNodes = append(createdNodes, name)
			if withCondition {
				node.Status.Conditions = append(node.Status.Conditions,
					corev1.NodeCondition{
						Type:   corev1.NodeConditionType(daemonmgr.NodeConditionType),
						Status: corev1.ConditionTrue,
						Reason: "AllDaemonsReady",
					},
					corev1.NodeCondition{
						Type:   corev1.NodeReady,
						Status: corev1.ConditionTrue,
						Reason: "KubeletReady",
					},
				)
				ExpectWithOffset(1, k8sClient.Status().Update(ctx, node)).To(Succeed())
			}
		}

		createConfig := func(name string, selector map[string]string) {
			resource := &gpufractioningv1alpha1.GpuFractioningConfig{
				ObjectMeta: metav1.ObjectMeta{Name: name},
				Spec:       gpufractioningv1alpha1.GpuFractioningConfigSpec{NodeSelector: selector},
			}
			ExpectWithOffset(1, k8sClient.Create(ctx, resource)).To(Succeed())
		}

		reconcileName := func(name string) error {
			_, err := reconciler.Reconcile(ctx, reconcile.Request{
				NamespacedName: types.NamespacedName{Name: name},
			})
			return err
		}

		// deleteConfigAndFinalize deletes the CR and reconciles once so the
		// finalizer cleanup runs, then waits for the CR to be fully gone.
		deleteConfigAndFinalize := func(name string) {
			key := types.NamespacedName{Name: name}
			resource := &gpufractioningv1alpha1.GpuFractioningConfig{}
			ExpectWithOffset(1, k8sClient.Get(ctx, key, resource)).To(Succeed())
			ExpectWithOffset(1, k8sClient.Delete(ctx, resource)).To(Succeed())
			ExpectWithOffset(1, reconcileName(name)).To(Succeed())
			EventuallyWithOffset(1, func() bool {
				return apierrors.IsNotFound(k8sClient.Get(ctx, key, &gpufractioningv1alpha1.GpuFractioningConfig{}))
			}).Should(BeTrue())
		}

		BeforeEach(func() {
			// Namespaces cannot be deleted in envtest (they hang in
			// Terminating), so create it once and tolerate AlreadyExists.
			ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: namespace}}
			if err := k8sClient.Create(ctx, ns); err != nil {
				Expect(apierrors.IsAlreadyExists(err)).To(BeTrue())
			}

			// Default images are required for the DaemonSets to pass API
			// validation (an empty image is rejected).
			defaultImages := map[string]daemonmgr.ImageSpec{
				"fractiond": {Repository: "example.com/fractiond", Tag: "test"},
				"mpsd":      {Repository: "example.com/mpsd", Tag: "test"},
			}
			reconciler = NewGpuFractioningConfigReconciler(
				k8sClient, k8sClient, k8sClient.Scheme(), record.NewFakeRecorder(20),
				namespace, defaultImages, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)
			createdNodes = nil
		})

		AfterEach(func() {
			var configs gpufractioningv1alpha1.GpuFractioningConfigList
			Expect(k8sClient.List(ctx, &configs)).To(Succeed())
			for i := range configs.Items {
				Expect(client.IgnoreNotFound(k8sClient.Delete(ctx, &configs.Items[i]))).To(Succeed())
				Expect(reconcileName(configs.Items[i].Name)).To(Succeed())
			}
			Eventually(func() int {
				Expect(k8sClient.List(ctx, &configs)).To(Succeed())
				return len(configs.Items)
			}).Should(BeZero())

			for _, name := range createdNodes {
				node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name}}
				Expect(client.IgnoreNotFound(k8sClient.Delete(ctx, node))).To(Succeed())
			}

			// envtest has no garbage collector, so owned DaemonSets must be
			// removed by hand to keep tests independent.
			Expect(k8sClient.DeleteAllOf(ctx, &appsv1.DaemonSet{}, client.InNamespace(namespace))).To(Succeed())
		})

		It("removes node conditions and completes deletion", func() {
			createNode("g4-node-a", map[string]string{
				"gpu-fractioning-test/target":     "true",
				driverinfo.NVIDIADriverMajorLabel: "615",
			}, true)
			createNode("g4-node-b", map[string]string{
				"gpu-fractioning-test/target":     "true",
				driverinfo.NVIDIADriverMajorLabel: "615",
			}, true)
			// Outside the selector: cleanup is selector-scoped, so this node
			// must not be touched even though it carries the condition.
			createNode("g4-node-c", map[string]string{
				"gpu-fractioning-test/other":      "true",
				driverinfo.NVIDIADriverMajorLabel: "615",
			}, true)

			createConfig(resourceName, selectorLabels)
			Expect(reconcileName(resourceName)).To(Succeed())

			By("registering the cleanup finalizer on first reconcile")
			resource := &gpufractioningv1alpha1.GpuFractioningConfig{}
			Expect(k8sClient.Get(ctx, typeNamespacedName, resource)).To(Succeed())
			Expect(resource.Finalizers).To(ContainElement(NodeConditionCleanupFinalizer))

			By("owning the DaemonSets so garbage collection still applies")
			var dsList appsv1.DaemonSetList
			Expect(k8sClient.List(ctx, &dsList, client.InNamespace(namespace))).To(Succeed())
			Expect(dsList.Items).NotTo(BeEmpty())
			for _, ds := range dsList.Items {
				Expect(ds.OwnerReferences).To(HaveLen(1))
				Expect(ds.OwnerReferences[0].UID).To(Equal(resource.UID))
			}

			By("cleaning targeted nodes when the CR is deleted")
			deleteConfigAndFinalize(resourceName)
			Expect(gpuFractioningConditionOf("g4-node-a")).To(BeNil())
			Expect(gpuFractioningConditionOf("g4-node-b")).To(BeNil())
			Expect(gpuFractioningConditionOf("g4-node-c")).NotTo(BeNil())

			By("removing targeted driver labels")
			node := &corev1.Node{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "g4-node-a"}, node)).To(Succeed())
			Expect(node.Labels).NotTo(HaveKey(driverinfo.NVIDIADriverMajorLabel))
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "g4-node-b"}, node)).To(Succeed())
			Expect(node.Labels).NotTo(HaveKey(driverinfo.NVIDIADriverMajorLabel))
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "g4-node-c"}, node)).To(Succeed())
			Expect(node.Labels).To(HaveKeyWithValue(driverinfo.NVIDIADriverMajorLabel, "615"))

			By("preserving unrelated node conditions")
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "g4-node-a"}, node)).To(Succeed())
			Expect(node.Status.Conditions).To(HaveLen(1))
			Expect(node.Status.Conditions[0].Type).To(Equal(corev1.NodeReady))
		})

		It("leaves no stale condition on delete + recreate with a different nodeSelector", func() {
			oldSelector := map[string]string{"gpu-fractioning-test/pool": "a"}
			newSelector := map[string]string{"gpu-fractioning-test/pool": "b"}
			createNode("g9-node-a", oldSelector, true)
			createNode("g9-node-b", newSelector, false)

			createConfig(resourceName, oldSelector)
			Expect(reconcileName(resourceName)).To(Succeed())
			deleteConfigAndFinalize(resourceName)

			// Simulate the garbage collection envtest lacks before recreating.
			Expect(k8sClient.DeleteAllOf(ctx, &appsv1.DaemonSet{}, client.InNamespace(namespace))).To(Succeed())

			createConfig(resourceName, newSelector)
			Expect(reconcileName(resourceName)).To(Succeed())

			Expect(gpuFractioningConditionOf("g9-node-a")).To(BeNil())
			Expect(gpuFractioningConditionOf("g9-node-b")).To(BeNil())
		})

		// healthyReconciler reconciles to Ready=True: the ClusterPolicy and the
		// GPU Operator check report supported operands.
		healthyReconciler := func() *GpuFractioningConfigReconciler {
			r := NewGpuFractioningConfigReconciler(
				k8sClient,
				clusterPolicyAPIReader{
					Reader: k8sClient,
					policy: clusterPolicyWithOperands(supportedToolkitVersion, supportedDevicePluginVersion),
				},
				k8sClient.Scheme(), record.NewFakeRecorder(20),
				namespace, map[string]daemonmgr.ImageSpec{
					"fractiond": {Repository: "example.com/fractiond", Tag: "test"},
					"mpsd":      {Repository: "example.com/mpsd", Tag: "test"},
				}, "gpu-fractioning-daemon", testMpsdAuditLogTrue, testSupportSMSharingTrue, testFIPSOnlyDisabled,
				testSkipGpuStackVersionChecksDisabled,
			)
			r.GpuOperatorChecker = newGpuOperatorChecker(false)
			return r
		}

		// createReadyDaemonPod places a ready managed daemon pod on the node, as
		// the DaemonSet controller would.
		createReadyDaemonPod := func(name, nodeName string) {
			pod := &corev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      name,
					Namespace: namespace,
					Labels:    map[string]string{daemonmgr.LabelManagedBy: daemonmgr.ManagedByValue},
				},
				Spec: corev1.PodSpec{
					NodeName:   nodeName,
					Containers: []corev1.Container{{Name: "daemon", Image: "example.com/fractiond:test"}},
				},
			}
			ExpectWithOffset(1, k8sClient.Create(ctx, pod)).To(Succeed())
			DeferCleanup(func() {
				ExpectWithOffset(1, client.IgnoreNotFound(k8sClient.Delete(ctx, pod, client.GracePeriodSeconds(0)))).To(Succeed())
			})
			pod.Status.Phase = corev1.PodRunning
			pod.Status.Conditions = []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}
			ExpectWithOffset(1, k8sClient.Status().Update(ctx, pod)).To(Succeed())
		}

		// removeGpuFractioningCondition drops the node's condition, as a node
		// object recreated or rewritten outside the operator would.
		removeGpuFractioningCondition := func(nodeName string) {
			node := &corev1.Node{}
			ExpectWithOffset(1, k8sClient.Get(ctx, types.NamespacedName{Name: nodeName}, node)).To(Succeed())
			kept := node.Status.Conditions[:0]
			for _, cond := range node.Status.Conditions {
				if string(cond.Type) != daemonmgr.NodeConditionType {
					kept = append(kept, cond)
				}
			}
			node.Status.Conditions = kept
			ExpectWithOffset(1, k8sClient.Status().Update(ctx, node)).To(Succeed())
		}

		configReady := func() bool {
			var config gpufractioningv1alpha1.GpuFractioningConfig
			ExpectWithOffset(1, k8sClient.Get(ctx, typeNamespacedName, &config)).To(Succeed())
			ready := meta.FindStatusCondition(config.Status.Conditions, daemonmgr.ConditionReady)
			return ready != nil && ready.Status == metav1.ConditionTrue
		}

		It("restores a missing node condition on a steady-state reconcile", func() {
			createNode("repair-node", map[string]string{
				"gpu-fractioning-test/target":     "true",
				driverinfo.NVIDIADriverMajorLabel: "615",
			}, false)
			createReadyDaemonPod("repair-daemon", "repair-node")
			createConfig(resourceName, selectorLabels)

			healthy := healthyReconciler()
			request := reconcile.Request{NamespacedName: typeNamespacedName}
			_, err := healthy.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())
			_, err = healthy.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())
			Expect(configReady()).To(BeTrue())
			Expect(gpuFractioningConditionOf("repair-node")).NotTo(BeNil())

			By("restoring the condition after it goes missing under a Ready config")
			removeGpuFractioningCondition("repair-node")
			_, err = healthy.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())
			restored := gpuFractioningConditionOf("repair-node")
			Expect(restored).NotTo(BeNil())
			Expect(restored.Status).To(Equal(corev1.ConditionTrue))
		})

		It("leaves a node mid driver upgrade without its condition", func() {
			createNode("steady-node", map[string]string{
				"gpu-fractioning-test/target":     "true",
				driverinfo.NVIDIADriverMajorLabel: "615",
			}, false)
			createReadyDaemonPod("steady-daemon", "steady-node")
			// The upgrade has started but its daemons have not drained yet, so a
			// ready daemon pod still runs on the node.
			createNode("upgrading-node", map[string]string{
				"gpu-fractioning-test/target":     "true",
				driverinfo.NVIDIADriverMajorLabel: "615",
				daemonmgr.DriverUpgradeStateLabel: "upgrade-required",
			}, false)
			createReadyDaemonPod("upgrading-daemon", "upgrading-node")
			createConfig(resourceName, selectorLabels)

			healthy := healthyReconciler()
			request := reconcile.Request{NamespacedName: typeNamespacedName}
			for range 2 {
				_, err := healthy.Reconcile(ctx, request)
				Expect(err).NotTo(HaveOccurred())
			}
			Expect(gpuFractioningConditionOf("upgrading-node")).To(BeNil())

			By("not patching it when another targeted node needs repair")
			// A repair patches every node with a managed pod, the upgrading one
			// included, so it waits for the upgrade to end.
			removeGpuFractioningCondition("steady-node")
			_, err := healthy.Reconcile(ctx, request)
			Expect(err).NotTo(HaveOccurred())
			Expect(gpuFractioningConditionOf("upgrading-node")).To(BeNil())
		})

		It("completes deletion when no node carries the condition", func() {
			createNode("idem-node", selectorLabels, false)

			createConfig(resourceName, selectorLabels)
			Expect(reconcileName(resourceName)).To(Succeed())
			deleteConfigAndFinalize(resourceName)

			// A further reconcile after full deletion is a no-op.
			Expect(reconcileName(resourceName)).To(Succeed())
		})
	})
})
