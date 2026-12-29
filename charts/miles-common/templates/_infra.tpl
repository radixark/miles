{{- define "miles-common.image" -}}
{{- $image := .Values.infra.image | default dict -}}
{{- printf "%s:%s" ($image.repository | default "") ($image.tag | default "") | quote }}
{{- end }}

{{- define "miles-common.cpuImage" -}}
{{- $cpu := .Values.infra.cpuImage | default dict -}}
{{- $image := .Values.infra.image | default dict -}}
{{- if $cpu.repository -}}
{{- $image = $cpu -}}
{{- end -}}
{{- printf "%s:%s" ($image.repository | default "") ($image.tag | default "") | quote }}
{{- end }}

{{- define "miles-common.cpuImagePullPolicy" -}}
{{- $cpu := .Values.infra.cpuImage | default dict -}}
{{- $base := .Values.infra.image | default dict -}}
{{- if and $cpu.repository $cpu.pullPolicy -}}
{{- $cpu.pullPolicy | quote }}
{{- else -}}
{{- $base.pullPolicy | quote }}
{{- end -}}
{{- end }}

{{- define "miles-common.imagePullSecrets" -}}
{{- with (.Values.infra.image | default dict).pullSecrets -}}
imagePullSecrets:
{{- range . }}
  - name: {{ . | quote }}
{{- end }}
{{- end }}
{{- end }}

{{- define "miles-common.cpuImagePullSecrets" -}}
{{- $cpu := .Values.infra.cpuImage | default dict -}}
{{- $secrets := list -}}
{{- if $cpu.repository -}}
{{- if hasKey $cpu "pullSecrets" -}}
{{- $secrets = $cpu.pullSecrets | default list -}}
{{- else -}}
{{- $secrets = (.Values.infra.image | default dict).pullSecrets | default list -}}
{{- end -}}
{{- else -}}
{{- $secrets = (.Values.infra.image | default dict).pullSecrets | default list -}}
{{- end -}}
{{- with $secrets -}}
imagePullSecrets:
{{- range . }}
  - name: {{ . | quote }}
{{- end }}
{{- end }}
{{- end }}

{{- define "miles-common.scheduling" -}}
{{- with (.Values.infra.scheduling | default dict).nodeSelector -}}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with (.Values.infra.scheduling | default dict).tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with (.Values.infra.scheduling | default dict).affinity }}
affinity:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end }}

{{- define "miles-common.envBase" -}}
{{- $platform := dict "PYTHONPATH" (include "miles-common.codePythonPath" .) -}}
{{- toYaml (merge (deepCopy (.Values.infra.env | default dict)) $platform) }}
{{- end }}

{{- define "miles-common.codePythonPath" -}}
/root/miles:/root/Megatron-LM:/sgl-workspace/sglang/python
{{- end }}

{{- define "miles-common.env" -}}
{{- include "miles-common.envBlock" (include "miles-common.envBase" . | fromYaml) }}
{{- end }}

{{- define "miles-common.envBlock" -}}
{{- with . -}}
env:
{{- range $name, $value := . }}
  - name: {{ $name | quote }}
    value: {{ $value | quote }}
{{- end }}
{{- end }}
{{- end }}

{{- define "miles-common.interpolatePath" -}}
{{- $value := .value -}}
{{- range $reference := regexFindAll "\\$\\{[^}]*\\}" $value -1 -}}
{{- if ne $reference "${NAMESPACE}" -}}
{{- fail (printf "%s is %s, which names the unknown variable %s: ${NAMESPACE} is the only variable a path may name, and an unknown one left in place would give every namespace the same literal directory instead of one of its own" $.field $value $reference) -}}
{{- end -}}
{{- end -}}
{{- $value | replace "${NAMESPACE}" .root.Release.Namespace -}}
{{- end }}

{{- define "miles-common.assertRdmaConfigValid" -}}
{{- if and .Values.infra.rdmaResource .Values.infra.rdmaResourceClaimTemplate -}}
{{- fail "infra.rdmaResource and infra.rdmaResourceClaimTemplate are mutually exclusive: set one for device-plugin RDMA or DRA RDMA, not both" -}}
{{- end -}}
{{- end }}

{{- define "miles-common.assertInfraPathsResolve" -}}
{{- include "miles-common.assertRdmaConfigValid" . -}}
{{- $_ := include "miles-common.volumesFor" (dict "context" . "includeGpuOnly" true) -}}
{{- $_ = include "miles-common.volumeMountsFor" (dict "context" . "includeGpuOnly" true) -}}
{{- $_ = include "miles-common.runsRoot" . -}}
{{- end }}

{{- define "miles-common.runsRoot" -}}
{{- with (.Values.infra.paths | default dict).runsRoot -}}
{{- include "miles-common.interpolatePath" (dict "root" $ "field" "infra.paths.runsRoot" "value" .) -}}
{{- end -}}
{{- end }}

{{- define "miles-common.volumes" -}}
{{- include "miles-common.volumesFor" (dict "context" . "includeGpuOnly" false) }}
{{- end }}

{{- define "miles-common.volumesFor" -}}
{{- $root := .context -}}
{{- $includeGpuOnly := .includeGpuOnly -}}
{{- range $volume := ($root.Values.infra.volumes | default list) }}
{{- if or $includeGpuOnly (not $volume.gpuOnly) }}
{{- $source := $volume }}
{{- with $volume.hostPath }}
{{- $path := include "miles-common.interpolatePath" (dict "root" $root "field" (printf "infra.volumes[%s].hostPath.path" $volume.name) "value" .path) }}
{{- $source = mustMergeOverwrite (deepCopy $volume) (dict "hostPath" (dict "path" $path)) }}
{{- end }}
- name: {{ $volume.name | quote }}
  {{- include "miles-common.volumeSource" $source | trim | nindent 2 }}
{{- end }}
{{- end }}
{{- end }}

{{- /* The one place a values file's source keys become a kubernetes volume, so that infra.volumes
       and infra.devShm cannot drift into accepting different ones. */ -}}
{{- define "miles-common.volumeSource" -}}
{{- if .hostPath }}
hostPath:
  path: {{ .hostPath.path | quote }}
  type: {{ .hostPath.type | default "Directory" | quote }}
{{- end }}
{{- if .persistentVolumeClaim }}
persistentVolumeClaim:
  {{- toYaml .persistentVolumeClaim | nindent 2 }}
{{- end }}
{{- if hasKey . "emptyDir" }}
emptyDir:
  {{- toYaml (.emptyDir | default dict) | nindent 2 }}
{{- end }}
{{- end }}

{{- define "miles-common.shmVolume" -}}
{{- with .Values.infra.devShm -}}
- name: dev-shm
  {{- include "miles-common.volumeSource" . | trim | nindent 2 }}
{{- end }}
{{- end }}

{{- define "miles-common.shmVolumeMount" -}}
{{- with .Values.infra.devShm -}}
- name: dev-shm
  mountPath: {{ .mountPath | quote }}
{{- end }}
{{- end }}

{{- define "miles-common.volumeMounts" -}}
{{- include "miles-common.volumeMountsFor" (dict "context" . "includeGpuOnly" false) }}
{{- end }}

{{- define "miles-common.volumeMountsFor" -}}
{{- $root := .context -}}
{{- $includeGpuOnly := .includeGpuOnly -}}
{{- range $volume := ($root.Values.infra.volumes | default list) }}
{{- if or $includeGpuOnly (not $volume.gpuOnly) }}
{{- range $index, $mount := ($volume.mounts | default list) }}
- name: {{ $volume.name | quote }}
  mountPath: {{ include "miles-common.mountPath" (dict "root" $root "volume" $volume "index" $index "mount" $mount) | quote }}
  {{- with $mount.subPath }}
  subPath: {{ include "miles-common.interpolatePath" (dict "root" $root "field" (printf "infra.volumes[%s].mounts[%d].subPath" $volume.name $index) "value" .) | quote }}
  {{- end }}
  {{- if $mount.readOnly }}
  readOnly: true
  {{- end }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}

{{- define "miles-common.mountPath" -}}
{{- include "miles-common.interpolatePath" (dict "root" .root "field" (printf "infra.volumes[%s].mounts[%d].mountPath" .volume.name (int .index)) "value" .mount.mountPath) -}}
{{- end }}

{{- define "miles-common.assertRunsRootIsMounted" -}}
{{- $root := . -}}
{{- $runsRoot := include "miles-common.runsRoot" . -}}
{{- if $runsRoot }}
{{- $runsRootPath := clean $runsRoot -}}
{{- $effective := dict -}}
{{- $all := list -}}
{{- range $volume := (.Values.infra.volumes | default list) }}
{{- range $index, $mount := ($volume.mounts | default list) }}
{{- $mountPath := include "miles-common.mountPath" (dict "root" $root "volume" $volume "index" $index "mount" $mount) }}
{{- $all = append $all $mountPath }}
{{- $cleaned := clean $mountPath }}
{{- if or (eq $runsRootPath $cleaned) (hasPrefix (printf "%s/" (trimSuffix "/" $cleaned)) $runsRootPath) }}
{{- if gt (len $cleaned) (len (get $effective "cleaned")) }}
{{- $effective = dict "cleaned" $cleaned "mountPath" $mountPath "volume" $volume "readOnly" $mount.readOnly }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}
{{- if not $effective }}
{{- fail (printf "infra.paths.runsRoot is %s, which falls under none of the infra.volumes mounts (%s), so a run would write its state file into the container's own filesystem where the launcher never sees it" $runsRoot (join ", " $all)) }}
{{- end }}
{{- $effectiveVolume := get $effective "volume" }}
{{- $effectiveMountPath := get $effective "mountPath" }}
{{- if hasKey $effectiveVolume "emptyDir" }}
{{- fail (printf "infra.paths.runsRoot is %s, which the emptyDir volume %s mounted at %s provides: an emptyDir belongs to a single pod, so the launcher, the orchestrator and every worker would each write into a directory of their own and no run would ever report a verdict" $runsRoot $effectiveVolume.name $effectiveMountPath) }}
{{- end }}
{{- if $effectiveVolume.gpuOnly }}
{{- fail (printf "infra.paths.runsRoot is %s, which the gpuOnly volume %s mounted at %s provides: CPU pods such as the orchestrator and workbench do not mount gpuOnly volumes, so runsRoot must live on a shared volume" $runsRoot $effectiveVolume.name $effectiveMountPath) }}
{{- end }}
{{- if get $effective "readOnly" }}
{{- fail (printf "infra.paths.runsRoot is %s, which the read-only mount %s provides: every run writes its state, values and exit file there, and this mount shadows any writable one it nests under" $runsRoot $effectiveMountPath) }}
{{- end }}
{{- end }}
{{- end }}

{{- /* Puts one infra.rdmaResource, the node's RDMA devices, in the limits of .resources, in place. Each
       chart decides which of its pods get it. */ -}}
{{- define "miles-common.addRdmaLimit" -}}
{{- $_ := set .resources "limits" (merge (dict .rdmaResource 1) (deepCopy (.resources.limits | default dict))) }}
{{- end }}

{{- /* Pod-level Kubernetes DRA ResourceClaimTemplate reference for RDMA devices (e.g. GKE DRANET). */ -}}
{{- define "miles-common.rdmaResourceClaims" -}}
{{- with .Values.infra.rdmaResourceClaimTemplate }}
resourceClaims:
  - name: rdma
    resourceClaimTemplateName: {{ . | quote }}
{{- end }}
{{- end }}

{{- /* Attaches the pod-level DRA RDMA claim to .resources.claims, in place. */ -}}
{{- define "miles-common.addRdmaClaim" -}}
{{- $claims := deepCopy (.resources.claims | default list) }}
{{- $_ := set .resources "claims" (append $claims (dict "name" "rdma")) }}
{{- end }}

{{- /* Optional Linux capabilities for GPU containers (e.g. IPC_LOCK for RDMA memory registration). */ -}}
{{- define "miles-common.gpuSecurityContext" -}}
{{- with .Values.infra.gpuCapabilities }}
securityContext:
  capabilities:
    add:
    {{- range . }}
      - {{ . | quote }}
    {{- end }}
{{- end }}
{{- end }}
