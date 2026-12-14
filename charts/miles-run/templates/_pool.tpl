{{- define "miles-run.pool" -}}
{{- $context := .context }}
{{- $pool := .pool }}
{{- $name := $pool.objectName }}
{{- $labels := dict "context" $context "component" $pool.name }}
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
        {{- include "miles-run.podDefaults" $context | nindent 8 }}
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
            {{- include "miles-run.containerDefaultsWith" (dict "context" $context "extraMounts" $shmMount) | nindent 12 }}
            command:
              {{- range $pool.command }}
              - {{ . | quote }}
              {{- end }}
            env:
              {{- include "miles-run.annotationEnv" (dict "name" "MILES_WORKER_METADATA" "annotation" "miles.radixark.io/worker-metadata") | trim | nindent 14 }}
              {{- include "miles-run.labelEnv" (dict "name" "MILES_CELL_INDEX" "label" "leaderworkerset.sigs.k8s.io/group-index") | trim | nindent 14 }}
              {{- include "miles-run.labelEnv" (dict "name" "MILES_POD_INDEX" "label" "leaderworkerset.sigs.k8s.io/worker-index") | trim | nindent 14 }}
              {{- if $pool.hostedLayout }}
              {{- include "miles-run.annotationEnv" (dict "name" "MILES_HOSTED_LAYOUT" "annotation" "miles.radixark.io/hosted-layout") | trim | nindent 14 }}
              {{- end }}
              {{- with include "miles-run.envItems" (dict "context" $context "entry" $pool) | trim }}
              {{- . | nindent 14 }}
              {{- end }}
            {{- with $pool.ports }}
            ports:
              {{- range . }}
              - name: {{ .name | quote }}
                containerPort: {{ .port }}
              {{- end }}
            {{- end }}
            {{- $resources := default dict $pool.resources }}
            {{- /* A pod that holds GPUs runs a weight-transfer endpoint, and its RDMA transport needs the
                   node's devices. */ -}}
            {{- with $context.Values.infra.rdmaResource }}
            {{- if hasKey ($resources.limits | default dict) "nvidia.com/gpu" }}
            {{- $resources = deepCopy $resources }}
            {{- include "miles-common.addRdmaLimit" (dict "resources" $resources "rdmaResource" .) }}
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
        {{- $volumes := compact (list (include "miles-common.volumes" $context | trim) $shmVolume) | join "\n" }}
        {{- with $volumes }}
        volumes:
          {{- . | nindent 10 }}
        {{- end }}
{{- end }}
