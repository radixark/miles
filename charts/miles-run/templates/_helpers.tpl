{{- define "miles-run.labels" -}}
{{- include "miles-common.labels" . }}
{{- end }}

{{- define "miles-run.selectorLabels" -}}
{{- include "miles-common.selectorLabels" . }}
{{- end }}

{{- define "miles-run.accountUsedByAWorker" -}}
{{- $name := .name -}}
{{- range $worker := .context.Values.run.staticWorkers -}}
{{- if eq (default "" $worker.serviceAccountName) $name -}}
used
{{- end -}}
{{- end -}}
{{- end }}

{{- define "miles-run.podDefaultsCpu" -}}
{{- include "miles-run.podDefaultsFor" (dict "context" . "gated" false "cpuOnly" true) }}
{{- end }}

{{- define "miles-run.podDefaultsFor" -}}
{{- $context := .context -}}
{{- $scheduling := $context.Values.infra.scheduling | default dict -}}
enableServiceLinks: false
{{- $pullSecrets := "" -}}
{{- if .cpuOnly -}}
{{- $pullSecrets = include "miles-common.cpuImagePullSecrets" $context -}}
{{- else -}}
{{- $pullSecrets = include "miles-common.imagePullSecrets" $context -}}
{{- end -}}
{{- with $pullSecrets }}
{{ . }}
{{- end }}
{{- with $scheduling.nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with $scheduling.tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- if not .gated }}
{{- $affinity := $scheduling.affinity | default dict }}
{{- if .withoutPodAntiAffinity }}
{{- $affinity = omit $affinity "podAntiAffinity" }}
{{- end }}
{{- with $affinity }}
affinity:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end }}
{{- end }}

{{- define "miles-run.podDefaultsWithAntiAffinity" -}}
{{- $context := .context -}}
{{- $scheduling := $context.Values.infra.scheduling | default dict -}}
{{- $affinity := deepCopy ($scheduling.affinity | default dict) -}}
{{- $antiAffinity := $affinity.podAntiAffinity | default dict -}}
{{- $required := concat (.podAntiAffinity.requiredDuringSchedulingIgnoredDuringExecution | default list) ($antiAffinity.requiredDuringSchedulingIgnoredDuringExecution | default list) -}}
{{- $_ := set $affinity "podAntiAffinity" (set $antiAffinity "requiredDuringSchedulingIgnoredDuringExecution" $required) -}}
enableServiceLinks: false
{{- $pullSecrets := "" -}}
{{- if .cpuOnly -}}
{{- $pullSecrets = include "miles-common.cpuImagePullSecrets" $context -}}
{{- else -}}
{{- $pullSecrets = include "miles-common.imagePullSecrets" $context -}}
{{- end -}}
{{- with $pullSecrets }}
{{ . }}
{{- end }}
{{- with $scheduling.nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with $scheduling.tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
affinity:
  {{- toYaml $affinity | nindent 2 }}
{{- end }}

{{- /* Every container of the release: the run's own identity, from which a worker that has to
       reach another worker recomputes its address and builds a backend capability of its own. */ -}}
{{- define "miles-run.releaseEnv" -}}
{{- $identity := dict "MILES_K8S_NAMESPACE" .Release.Namespace "MILES_K8S_RELEASE" .Release.Name -}}
{{- with .Values.run.launchRecord }}{{- $identity = merge (dict "MILES_SCRIPT_ENV_REPORT" .) $identity }}{{- end }}
{{- $base := include "miles-common.envBase" . | fromYaml -}}
{{- with .Values.run.extraPythonPaths }}{{- $_ := set $base "PYTHONPATH" (printf "%s:%s" (join ":" .) $base.PYTHONPATH) }}{{- end }}
{{- $run := deepCopy (.Values.run.env | default dict) -}}
{{- toYaml (merge $identity $base $run) }}
{{- end }}

{{- define "miles-run.env" -}}
{{- $release := include "miles-run.releaseEnv" .context | fromYaml -}}
{{- include "miles-common.envBlock" (merge (deepCopy (.entry.env | default dict)) $release) }}
{{- end }}

{{- define "miles-run.envItems" -}}
{{- $release := include "miles-run.releaseEnv" .context | fromYaml -}}
{{- range $name, $value := (merge (deepCopy (.entry.env | default dict)) $release) }}
- name: {{ $name | quote }}
  value: {{ $value | quote }}
{{- end }}
- name: MILES_POD_UID
  valueFrom:
    fieldRef:
      fieldPath: metadata.uid
{{- /* A command rendered before its pod exists names the address its peers reach it at as $(MILES_POD_IP). */}}
- name: MILES_POD_IP
  valueFrom:
    fieldRef:
      fieldPath: status.podIP
{{- end }}

{{- define "miles-run.labelEnv" -}}
- name: {{ .name }}
  valueFrom:
    fieldRef:
      fieldPath: metadata.labels['{{ .label }}']
{{- end }}

{{- define "miles-run.annotationEnv" -}}
- name: {{ .name }}
  valueFrom:
    fieldRef:
      fieldPath: metadata.annotations['{{ .annotation }}']
{{- end }}

{{- define "miles-run.containerDefaultsCpu" -}}
{{- include "miles-run.containerDefaultsWith" (dict "context" . "extraMounts" "" "cpuOnly" true) }}
{{- end }}

{{- define "miles-run.containerDefaultsWith" -}}
{{- $context := .context -}}
{{- $cpuOnly := default false .cpuOnly -}}
{{- $includeGpuVolumes := not $cpuOnly -}}
image: {{ if $cpuOnly }}{{ include "miles-common.cpuImage" $context }}{{ else }}{{ include "miles-common.image" $context }}{{ end }}
imagePullPolicy: {{ if $cpuOnly }}{{ include "miles-common.cpuImagePullPolicy" $context }}{{ else }}{{ $context.Values.infra.image.pullPolicy | quote }}{{ end }}
workingDir: "/root/miles"
{{- $mounts := compact (list (include "miles-common.volumeMountsFor" (dict "context" $context "includeGpuOnly" $includeGpuVolumes) | trim) (.extraMounts | trim)) | join "\n" }}
{{- with $mounts }}
volumeMounts:
  {{- . | nindent 2 }}
{{- end }}
{{- end }}

{{- define "miles-run.autoUninstallEnabled" -}}
{{- if .Values.run.autoUninstall.enabled -}}
true
{{- end }}
{{- end }}

{{- define "miles-run.uninstallManifestDir" -}}
/etc/miles-uninstall
{{- end }}

{{- define "miles-run.uninstallManifestFileName" -}}
uninstall-job.yaml
{{- end }}

{{- define "miles-run.uninstallManifestVolume" -}}
{{- if include "miles-run.autoUninstallEnabled" . -}}
- name: uninstall-manifest
  configMap:
    name: {{ .Values.run.objectNames.uninstallManifest | quote }}
{{- end }}
{{- end }}

{{- define "miles-run.uninstallManifestVolumeMount" -}}
{{- if include "miles-run.autoUninstallEnabled" . -}}
- name: uninstall-manifest
  mountPath: {{ include "miles-run.uninstallManifestDir" . | quote }}
  readOnly: true
{{- end }}
{{- end }}

