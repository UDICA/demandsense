/** System-wide health status levels used across drift, model, and health views. */
export type SystemStatus = 'healthy' | 'warning' | 'critical' | 'retraining'

/** A single date's forecast with 90% prediction interval bounds. */
export interface ForecastPoint {
  date: string
  predicted: number
  lower_90: number
  upper_90: number
}

/** Parameters for requesting a single-product forecast. */
export interface PredictRequest {
  product_id: string
  horizon_days: number
}

/** Forecast output returned by the prediction API. */
export interface PredictResponse {
  product_id: string
  model_version: string
  forecasts: ForecastPoint[]
}

/** One observed demand data point submitted via the actuals endpoint. */
export interface ActualsRecord {
  product_id: string
  date: string
  actual_demand: number
}

/** Confirmation after actuals ingestion. */
export interface ActualsResponse {
  ingested: number
  message: string
}

/** Metadata and performance summary for a registered model version. */
export interface ModelInfo {
  model_version: string
  model_type: string
  training_date: string | null
  training_data_range: string | null
  mae: number | null
  mape: number | null
  rmse: number | null
  status: string
}

/** Drift statistics for a single input feature. */
export interface DriftFeatureDetail {
  feature: string
  psi: number | null
  ks_statistic: number | null
  ks_p_value: number | null
  js_divergence: number | null
  status: SystemStatus
}

/** Current drift state across all monitored dimensions. */
export interface DriftStatus {
  overall_status: SystemStatus
  data_drift_status: SystemStatus
  concept_drift_status: SystemStatus
  feature_details: DriftFeatureDetail[]
  last_checked: string | null
  error_mae_current: number | null
  error_mae_baseline: number | null
}

/** Record of a detected drift occurrence. */
export interface DriftEvent {
  id: number
  event_type: string
  severity: string
  details: Record<string, unknown> | null
  detected_at: string
}

/** Aggregated forecast-quality metrics for a given time window. */
export interface MetricsSummary {
  period_start: string | null
  period_end: string | null
  mae: number | null
  mape: number | null
  rmse: number | null
  coverage_90: number | null
  num_predictions: number
  num_actuals: number
}

/** Liveness / readiness probe response. */
export interface HealthResponse {
  status: string
  model_loaded: boolean
  model_version: string | null
  database_connected: boolean
}
