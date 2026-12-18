export interface FilterSpec {
  categorical_filters: Record<string, string[]>;
  numeric_ranges: Record<string, [number, number]>;
}

export interface DatasetMetadata {
  filename: string;
  file_type: string;
  file_size_bytes: number;
  file_size_kb: number;
  rows: number;
  columns: number;
  source_path: string;
  loaded_at: string;
  is_sample_dataset: boolean;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  non_null_count: number;
  null_count: number;
  null_pct: number;
  unique_count: number;
  role: string;
  sample_values: string[];
  issues: string[];
}

export interface DatasetProfile {
  rows: number;
  columns: number;
  duplicate_rows: number;
  duplicate_id_count: number;
  detected_target_col: string | null;
  target_distribution: Record<string, number>;
  identifier_cols: string[];
  sensitive_cols: string[];
  missing_summary: Record<string, number>;
  total_missing_cells: number;
  anomaly_notes: string[];
  column_profiles: ColumnProfile[];
}

export interface DatasetPayload {
  metadata: DatasetMetadata | null;
  raw_profile: DatasetProfile | null;
  active_profile: DatasetProfile;
  is_cleaned: boolean;
  target_col: string;
  columns: string[];
  masked_preview: Record<string, unknown>[];
}

export interface CleaningAction {
  action_id: string;
  column: string;
  category: string;
  issue_summary: string;
  proposed_operation: string;
  affected_rows: number;
  strategy: string;
  available_strategies: string[];
  approved: boolean;
  safe_to_automate: boolean;
}

export interface CleaningReport {
  raw_rows: number;
  raw_cols: number;
  cleaned_rows: number;
  cleaned_cols: number;
  raw_missing_cells: number;
  cleaned_missing_cells: number;
  raw_duplicate_rows: number;
  cleaned_duplicate_rows: number;
  applied_actions: CleaningAction[];
  skipped_actions: CleaningAction[];
  normalization_mappings: { column: string; original: string; normalized: string }[];
  excluded_identifier_cols: string[];
  output_path: string | null;
  canonical_output_path: string | null;
  timestamp: string;
}

export interface CleaningPlanPayload {
  proposed_actions: CleaningAction[];
  strategy_labels: Record<string, string>;
  normalization_preview: { column: string; original: string; normalized: string }[];
  cleaning_report: CleaningReport | null;
  is_cleaned: boolean;
}

export interface KPISummary {
  total_employees: number;
  employees_left: number;
  employees_remaining: number;
  attrition_rate_pct: number;
  baseline_attrition_rate_pct: number;
  delta_vs_baseline_pct: number;
  valid_target_rows: number;
  low_sample_warning: boolean;
}

export interface GroupBreakdownRow {
  [key: string]: string | number | boolean;
  total_employees: number;
  employees_left: number;
  employees_remaining: number;
  attrition_rate_pct: number;
  is_low_sample: boolean;
  suppressed_for_ai: boolean;
}

export interface NumericComparisonRow {
  attrition_group: string;
  count: number;
  mean: number;
  median: number;
  q25: number;
  q75: number;
  min: number;
  max: number;
}

export interface EvidenceItem {
  evidence_id: string;
  category: string;
  metric: string;
  value: string;
  numeric_value: number | null;
  sample_size: number;
  group_label: string;
  low_sample_warning: boolean;
}

export interface EvidenceBundle {
  active_filters: Record<string, string>;
  total_dataset_rows: number;
  filtered_rows: number;
  overall_attrition_rate_pct: number;
  filtered_attrition_rate_pct: number;
  filtered_left_count: number;
  filtered_remaining_count: number;
  low_sample_scope: boolean;
  available_columns: string[];
  missing_columns_in_scope: Record<string, number>;
  evidence_items: EvidenceItem[];
  suppressed_subgroups_count: number;
  dataset_caveats: string[];
  query_language?: "english" | "thanglish" | "tamil";
  insufficient_data_reason?: string | null;
}

export interface CategoricalDriverItem {
  dimension: string;
  highest_group: string;
  highest_rate_pct: number;
  highest_left: number;
  highest_total: number;
  lowest_group: string;
  lowest_rate_pct: number;
  spread_pp: number;
  delta_vs_scope_pp: number;
  is_low_sample: boolean;
}

export interface NumericDriverItem {
  feature: string;
  left_median: number;
  remaining_median: number;
  left_mean: number;
  remaining_mean: number;
  left_n: number;
  remaining_n: number;
  median_diff_pct: number;
}

export interface FactorCardItem {
  factor_name: string;
  focus_label: string;
  kind: "categorical" | "numeric";
  pattern_status: "higher" | "lower" | "insufficient";
  attrition_rate_pct: number | null;
  sample_size: number;
  delta_vs_overall_pp: number | null;
  observation: string;
  simple_explanation: string;
  evidence_text: string;
  difference_text: string;
  important_note: string;
}

export interface TopDriversSummary {
  categorical_drivers: CategoricalDriverItem[];
  numeric_drivers: NumericDriverItem[];
  factor_cards?: FactorCardItem[];
  main_findings_summary?: string;
  has_resignation_reason_col?: boolean;
  resignation_reason_col?: string | null;
  resignation_reason_notice?: string;
  suppressed_subgroups?: number;
}

export interface DashboardPayload {
  is_cleaned: boolean;
  target_col: string;
  active_filters: Record<string, string>;
  filter_options: {
    categorical: Record<string, string[]>;
    numeric: Record<string, { min: number; max: number; is_int: boolean }>;
  };
  kpis: KPISummary;
  breakdowns: Record<string, GroupBreakdownRow[]>;
  numeric_comparisons: Record<string, NumericComparisonRow[]>;
  top_drivers?: TopDriversSummary;
  evidence_bundle: EvidenceBundle;
}

export interface GuardrailCheck {
  rail_name: string;
  stage: "input" | "data" | "output";
  status: "PASS" | "FLAGGED" | "REPAIRED" | "BLOCKED";
  detail: string;
}

export interface StructuredInsight {
  observed_patterns: string[];
  evidence_refs: string[];
  model_predictions: string[];
  policy_citations: string[];
  unverified_assumptions: string[];
  limitations: string[];
  recommendation: string[];
  used_fallback: boolean;
  fallback_reason: string | null;
  guardrail_notes: string[];
  guardrail_checks?: GuardrailCheck[];
  insufficient_data?: boolean;
  response_language?: "english" | "thanglish" | "tamil";
  is_conversational?: boolean;
  conversational_reply?: string | null;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  turn_number: number;
  timestamp: string;
  intent?: string;
  conversation_intent?: string;
  tasks_executed?: string[];
  insight?: StructuredInsight;
  evidence_bundle?: EvidenceBundle | null;
  formatted_response?: string;
  node_trace?: Record<string, unknown>[];
}

export interface AgentResult {
  question: string;
  intent: string;
  conversation_intent?: string;
  insight: StructuredInsight;
  evidence_bundle?: EvidenceBundle | null;
  formatted_response: string;
  thread_id: string;
  turn_number: number;
  tasks_executed: string[];
  node_trace: Record<string, unknown>[];
  messages?: ChatMessage[];
}

export interface AgentHistoryPayload {
  thread_id: string;
  messages: ChatMessage[];
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
  direction: string;
}

export interface MLModelMetrics {
  model_name: string;
  is_baseline?: boolean;
  decision_threshold?: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc?: number;
  train_rows: number;
  test_rows: number;
  positive_rate_test_pct: number;
  confusion_matrix: Record<string, number>;
  top_features: FeatureImportanceItem[];
}

export interface MLTrainingReport {
  target_col: string;
  excluded_cols: string[];
  exclusion_reasons?: Record<string, string>;
  input_features?: string[];
  imbalance_strategy?: string;
  threshold_tuning_note?: string;
  models: MLModelMetrics[];
  segment_risk_summary: {
    segment: string;
    test_n: number;
    actual_rate_pct: number;
    lr_pred_risk_pct: number;
    rf_pred_risk_pct: number;
  }[];
  caveats: string[];
  trained_at: string;
}

export interface PolicyChunk {
  chunk_id: string;
  source_file: string;
  page_number: number;
  score: number;
  excerpt: string;
}

export interface PolicyIndexStatus {
  documents: string[];
  total_chunks: number;
  indexed_at: string | null;
}

export interface HealthPayload {
  status: string;
  app_title: string;
  has_groq_key: boolean;
  groq_model: string;
  dataset_loaded: boolean;
}
