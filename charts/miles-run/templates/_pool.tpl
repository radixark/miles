{{- define "miles-run.colocateRole" -}}
{{- $colocate := .context.Values.run.colocate | default dict -}}
{{- $poolId := .poolId -}}
{{- $isInference := false -}}
{{- range $colocate.inference_pools }}{{- if eq .pool_id $poolId }}{{- $isInference = true }}{{- end }}{{- end }}
{{- if $isInference }}inference{{ else if eq $poolId ($colocate.trainer_pool_id | default "") }}trainer{{ end }}
{{- end }}

{{- define "miles-run.pool" -}}
{{- $context := .context }}
{{- $pool := .pool }}
{{- $role := include "miles-run.colocateRole" (dict "context" $context "poolId" (default $pool.name $pool.poolId)) }}
{{- $gated := eq $role "inference" }}
{{- $name := $pool.objectName }}
{{- $labels := dict "context" $context "component" $pool.name }}
{{- $resources := default dict $pool.resources }}
{{- if $gated }}
{{- $limits := deepCopy ($resources.limits | default dict) }}
{{- $resources = deepCopy $resources }}
{{- $_ := set $limits "nvidia.com/gpu" 0 }}
{{- $ignored := set $resources "limits" $limits }}
{{- with $resources.requests }}
{{- $alsoIgnored := set $resources "requests" (set (deepCopy .) "nvidia.com/gpu" 0) }}
{{- end }}
{{- end }}
{{- $hasGpu := or $gated (gt (int (dig "limits" "nvidia.com/gpu" 0 $resources)) 0) }}
apiVersion: leaderworkerset.x-k8s.io/v1
kind: LeaderWorkerSet
metadata:
  name: {{ $name | quote }}
  namespace: {{ $context.Release.Namespace | quote }}
  labels:
    {{- include "miles-run.labels" $labels | nindent 4 }}
spec:
  replicas: {{ default 1 $pool.replicas }}
  startupPolicy: LeaderCreated
  leaderWorkerTemplate:
    size: {{ default 1 $pool.size }}
    restartPolicy: RecreateGroupOnPodRestart
    workerTemplate:
      metadata:
        labels:
          {{- include "miles-run.labels" $labels | nindent 10 }}
          miles.radixark.io/pool: {{ default $pool.name $pool.poolId | quote }}
        {{- if or $pool.meta $pool.annotations $pool.hostedLayout }}
        annotations:
          {{- with $pool.hostedLayout }}
          miles.radixark.io/hosted-layout: {{ . | quote }}
          {{- end }}
          {{- range $key, $value := $pool.meta }}
          miles.radixark.io/meta-{{ $key }}: {{ $value | quote }}
          {{- end }}
          {{- range $key, $value := $pool.annotations }}
          {{ $key }}: {{ $value | quote }}
          {{- end }}
        {{- end }}
      spec:
        {{- include "miles-run.podDefaultsFor" (dict "context" $context "gated" $gated "cpuOnly" (not $hasGpu)) | nindent 8 }}
        {{- if $role }}
        hostIPC: true
        {{- end }}
        {{- if $gated }}
        schedulingGates:
          - name: "miles.radixark.io/colocate-pairing"
        {{- end }}
        {{- if $hasGpu }}
        {{- with include "miles-common.rdmaResourceClaims" $context }}
        {{- . | nindent 8 }}
        {{- end }}
        {{- end }}
        containers:
          - name: {{ $pool.containerName | default "worker" | quote }}
            {{- /* A pool that hosts engines keeps /dev/shm to its own pod: SGLang takes two engine workers that
                   see one /dev/shm for workers on one node, and then talks to the other over cross-process CUDA
                   memory a second pod cannot open. An infra.devShm that is an emptyDir is already the pod's own. */ -}}
            {{- $shmMount := include "miles-common.shmVolumeMount" $context }}
            {{- $replacesShm := and $pool.hostedLayout (not (hasKey ($context.Values.infra.devShm | default dict) "emptyDir")) }}
            {{- if $pool.hostedLayout }}
            {{- $shmMount = "- name: dev-shm\n  mountPath: \"/dev/shm\"" }}
            {{- end }}
            {{- include "miles-run.containerDefaultsWith" (dict "context" $context "extraMounts" $shmMount "cpuOnly" (not $hasGpu)) | nindent 12 }}
            {{- if $hasGpu }}
            {{- with include "miles-common.gpuSecurityContext" $context }}
            {{- . | nindent 12 }}
            {{- end }}
            {{- end }}
            command:
              {{- range $pool.command }}
              - {{ . | quote }}
              {{- end }}
            {{- $entry := $pool }}
            {{- if $gated }}
            {{- $entry = merge (dict "env" (merge (dict "NVIDIA_VISIBLE_DEVICES" "all") (deepCopy ($pool.env | default dict)))) (deepCopy $pool) }}
            {{- end }}
            env:
              {{- include "miles-run.annotationEnv" (dict "name" "MILES_WORKER_METADATA" "annotation" "miles.radixark.io/worker-metadata") | trim | nindent 14 }}
              {{- include "miles-run.labelEnv" (dict "name" "MILES_CELL_INDEX" "label" "leaderworkerset.sigs.k8s.io/group-index") | trim | nindent 14 }}
              {{- include "miles-run.labelEnv" (dict "name" "MILES_POD_INDEX" "label" "leaderworkerset.sigs.k8s.io/worker-index") | trim | nindent 14 }}
              {{- if $gated }}
              {{- include "miles-run.annotationEnv" (dict "name" "MILES_BASE_GPU_ID" "annotation" "miles.radixark.io/base-gpu-id") | trim | nindent 14 }}
              {{- end }}
              {{- if $pool.hostedLayout }}
              {{- include "miles-run.annotationEnv" (dict "name" "MILES_HOSTED_LAYOUT" "annotation" "miles.radixark.io/hosted-layout") | trim | nindent 14 }}
              {{- end }}
              {{- with include "miles-run.envItems" (dict "context" $context "entry" $entry) | trim }}
              {{- . | nindent 14 }}
              {{- end }}
            {{- with $pool.ports }}
            ports:
              {{- range . }}
              - name: {{ .name | quote }}
                containerPort: {{ .port }}
              {{- end }}
            {{- end }}
            {{- /* A pod that holds GPUs runs a weight-transfer endpoint, and its RDMA transport needs the
                   node's devices; a gated pod holds them too, behind a limit of zero. */ -}}
            {{- if $hasGpu }}
            {{- with $context.Values.infra.rdmaResource }}
            {{- $resources = deepCopy $resources }}
            {{- include "miles-common.addRdmaLimit" (dict "resources" $resources "rdmaResource" .) }}
            {{- end }}
            {{- if $context.Values.infra.rdmaResourceClaimTemplate }}
            {{- $resources = deepCopy $resources }}
            {{- include "miles-common.addRdmaClaim" (dict "resources" $resources) }}
            {{- end }}
            {{- end }}
            {{- /* The API server stores a LeaderWorkerSet's quantities as strings, and a helm upgrade writes
                   back the manifest's form: a number would rewrite an unchanged pool on every upgrade. */ -}}
            {{- range $kind := list "limits" "requests" }}
            {{- with get $resources $kind }}
            {{- $amounts := dict }}
            {{- range $name, $amount := . }}
            {{- $_ := set $amounts $name (toString $amount) }}
            {{- end }}
            {{- $resources = set (deepCopy $resources) $kind $amounts }}
            {{- end }}
            {{- end }}
            resources:
              {{- toYaml $resources | nindent 14 }}
        {{- $shmVolume := include "miles-common.shmVolume" $context | trim }}
        {{- if $replacesShm }}
        {{- $shmVolume = "- name: dev-shm\n  emptyDir:\n    medium: Memory" }}
        {{- end }}
        {{- $volumes := compact (list (include "miles-common.volumesFor" (dict "context" $context "includeGpuOnly" $hasGpu) | trim) $shmVolume) | join "\n" }}
        {{- with $volumes }}
        volumes:
          {{- . | nindent 10 }}
        {{- end }}
{{- end }}
