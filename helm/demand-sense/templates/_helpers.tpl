{{/*
Chart name, truncated to 63 characters.
*/}}
{{- define "demand-sense.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Fully qualified app name: release-chart, truncated to 63 characters.
If the release name already contains the chart name, avoid duplication.
*/}}
{{- define "demand-sense.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Chart label value: chart name and version.
*/}}
{{- define "demand-sense.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels applied to all resources.
*/}}
{{- define "demand-sense.labels" -}}
helm.sh/chart: {{ include "demand-sense.chart" . }}
{{ include "demand-sense.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels used in matchLabels and service selectors.
*/}}
{{- define "demand-sense.selectorLabels" -}}
app.kubernetes.io/name: {{ include "demand-sense.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
PostgreSQL connection host.
*/}}
{{- define "demand-sense.postgresHost" -}}
{{- printf "%s-postgres" (include "demand-sense.fullname" .) }}
{{- end }}

{{/*
PostgreSQL connection URI for application use.
*/}}
{{- define "demand-sense.databaseUri" -}}
{{- printf "postgresql://%s:$(DATABASE_PASSWORD)@%s:5432/%s" .Values.postgresql.auth.username (include "demand-sense.postgresHost" .) .Values.postgresql.auth.database }}
{{- end }}

{{/*
PostgreSQL connection URI for MLflow backend store.
*/}}
{{- define "demand-sense.mlflowBackendUri" -}}
{{- printf "postgresql://%s:$(DATABASE_PASSWORD)@%s:5432/%s" .Values.postgresql.auth.username (include "demand-sense.postgresHost" .) .Values.postgresql.auth.database }}
{{- end }}

{{/*
MLflow tracking URI (internal service URL).
*/}}
{{- define "demand-sense.mlflowTrackingUri" -}}
{{- printf "http://%s-mlflow:%d" (include "demand-sense.fullname" .) (.Values.mlflow.port | int) }}
{{- end }}
