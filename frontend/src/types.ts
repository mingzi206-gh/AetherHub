export interface LocalGpu {
  index: number;
  uuid: string;
  name: string;
  vendor: string;
  total_mib: number;
  free_mib: number | null;
  unified_memory?: boolean;
  unified_total_mib?: number;
}

export interface LocalOllamaModel {
  name: string;
  size_bytes: number;
  size_gib: number | null;
  family: string;
  parameter_size: string;
  quantization: string;
}

export interface LocalRuntimeSettings {
  ollama_url: string;
  llama_url: string;
  llama_server_path: string;
  engine: 'auto' | 'ollama' | 'llama.cpp';
}

export interface LocalSnapshot {
  login: string;
  runtime: string;
  vram_gib: number;
  unified_memory?: boolean;
  system_ram_gib?: number;
  gpus: LocalGpu[];
  ollama: {
    url: string;
    installed: boolean;
    running: boolean;
    models: LocalOllamaModel[];
    loaded: Array<{ name: string; context_length?: number; size_vram?: number }>;
  };
  llama: {
    binary: string;
    url: string;
    running: boolean;
    models: string[];
  };
  settings: LocalRuntimeSettings;
}

export interface ProviderInfo {
  id: string;
  name: string;
  group?: 'local' | 'cloud';
  cost: string;
  url: string;
  vram_gib: number;
  models: string[];
  note: string;
}

export interface EngineSpecInfo {
  id: string;
  name: string;
  description: string;
  modalities: string[];
  formats: string[];
  platforms: string[];
  endpoints: string[];
}

export interface ModelInfo {
  id: string;
  name: string;
  family: string;
  params: number;
  kind: 'language' | 'image';
  engine?: string;
  alias: string;
  contexts: number[];
  default_context: number;
  max_context?: number;
  source: string;
  source_url: string;
  download_gib?: number;
  min_vram_gib: number;
  license?: string;
  status: string;
  custom?: boolean;
  local_file?: boolean;
  vision?: boolean;
  mmproj_filename?: string;
  task?: 'chat' | 'embedding' | 'rerank' | 'asr' | 'tts' | 'image' | 'video';
  quant?: string;
  shard_count?: number;
  hybrid_offload?: boolean;
  uses: string[];
  description: string;
  evidence: string;
  deployment_issue?: string;
}

export interface SshGpu {
  index: number;
  uuid: string;
  name: string;
  total: number;
  free: number;
}

export interface SshMachine {
  id: string;
  alias: string;
  disk_gib: number;
  devices: SshGpu[];
}

export interface WebAppPreset {
  id: string;
  space_id: string;
  title: string;
  provider: string;
  platform: string;
  ui_url: string;
  bridge_base?: string;
  entry_links?: Array<{ label: string; url: string }>;
  min_vram_gib: number;
  description?: string;
}

export interface DeploymentRaceMeta {
  id: string;
  mode: 'race';
  win_on: 'gpu_acquired' | 'service_ready' | string;
  auto_fallback: boolean;
  state: 'racing' | 'won_gpu' | 'won' | 'failed' | 'cancelled' | string;
  winner_index: number | null;
  winner_machine: string | null;
  winner_service: string | null;
  failed_indices?: number[];
  cancelled_by_race?: number[];
  late_rollbacks?: Array<{ index: number; detail: string; ts: number }>;
}

export interface DeploymentRow {
  model?: string;
  title: string;
  machine?: string;
  machine_name: string;
  context?: number | null;
  devices?: string[];
  kind?: 'language' | 'image' | 'webapp';
  space_id?: string;
  state: string;
  message?: string;
  job?: string;
  service?: string;
  race_role?: 'candidate' | 'winner' | 'loser' | 'invalid' | string;
  placement_mode?: 'auto' | 'cohost' | 'swap' | 'strict' | string;
}

export interface DeploymentBatch {
  id: string;
  created: string;
  rows: DeploymentRow[];
  race?: DeploymentRaceMeta;
}

export interface PlacementOccupant {
  id: string;
  title: string;
  model: string;
  context?: number | null;
  kind: string;
  vram_gib: number;
  colab_endpoint?: string;
  colab_account?: string;
}

export interface PlacementAssessment {
  machine: string;
  total_vram_gib: number;
  used_vram_gib: number;
  free_vram_gib: number;
  requested_vram_gib: number;
  safety_headroom_gib: number;
  remaining_after_cohost_gib: number;
  occupants: PlacementOccupant[];
  supports_cohost: boolean;
  can_cohost: boolean;
  can_swap: boolean;
  recommendation: 'fresh' | 'cohost' | 'swap' | 'insufficient_vram' | string;
  reason: string;
}

export interface DeployedService {
  id: string;
  kind: 'language' | 'image' | 'webapp';
  title: string;
  machine: string;
  status: string;
  verified_at?: string;
  ui_url?: string;
  bridge_base?: string;
  health_path?: string;
  space_id?: string;
  entry_links?: Array<{ label: string; url: string }>;
  client_model_id?: string;
  context?: number | null;
  estimated_vram_gib?: number;
  colab_accelerator?: string;
  colab_account?: string;
  colab_endpoint?: string;
}

export interface StageDownload {
  kind: string;
  label: string;
  completed_bytes: number | null;
  total_bytes: number | null;
  bytes_per_second?: number;
  updated_at?: string;
}

export interface JobStage {
  id: string;
  title: string;
  state: string;
  message: string;
  download?: StageDownload;
  result?: Record<string, unknown> | null;
}

export interface JobRecord {
  id: string;
  action: string;
  state: string;
  started_at: string;
  finished_at: string | null;
  resources: string[];
  deployment?: { model: string; platform: string };
  stages: JobStage[];
  logs: string[];
}

export interface ColabAccountStatus {
  id: string;
  label: string;
  login: string;
  running: boolean;
  accelerators: string[];
  balance: number | null;
  hourly: number | null;
  tier?: 'paid' | 'free' | 'unknown';
  plan?: 'pro_plus' | 'pro' | 'paid' | 'free' | 'unknown';
  eligible_gpus?: string[];
  ineligible_gpus?: string[];
  enabled?: boolean;
}

export interface ColabSettings {
  gpu_order: string[];
  keepalive_enabled: boolean;
  idle_release_sec: number;
  min_ccu_floor: number;
  release_on_stop: boolean;
  drive_cache: boolean;
  disabled_accounts?: string[];
}

export interface ColabLeaseItem {
  endpoint: string;
  account: string;
  account_label?: string;
  accelerator?: string;
  label?: string;
  owner_project?: string;
  sliding_idle_remaining_sec?: number | null;
  hard_ttl_remaining_sec?: number | null;
  expires_in_sec?: number | null;
  idle_remaining_sec?: number | null;
  hard_remaining_sec?: number | null;
  remaining_sec?: number | null;
  auto_unassign?: boolean;
}

export interface ColabAccountChurn {
  churn_risk?: 'normal' | 'elevated' | 'cooldown' | string;
  risk?: 'normal' | 'elevated' | 'cooldown' | string;
  cooldown_remaining_sec?: number | null;
  recent_cycles?: number | null;
  cycles_30m?: number | null;
  warning?: string;
}

export interface ColabLeasesSnapshot {
  ok?: boolean;
  leases?: ColabLeaseItem[];
  churn_by_account?: Record<string, ColabAccountChurn>;
}

export interface ColabQueueHistoryItem {
  ts: number;
  attempt: number;
  account?: string;
  accelerator?: string;
  status: string;
  detail: string;
}

export interface ColabQueueAcquiredRuntime {
  mode: 'assigned' | 'warm_reused' | string;
  account: string;
  account_label?: string;
  endpoint: string;
  accelerator: string;
  gpu_name?: string;
  shape?: string;
  vram_gb?: number | null;
  vram_verified?: boolean;
  estimated_ccu_per_hour?: number;
  ccu_balance?: number | null;
  lease?: ColabLeaseItem | null;
}

export interface ColabQueueExternalRuntime {
  account: string;
  account_label?: string;
  endpoint: string;
  accelerator: string;
  estimated_ccu_per_hour?: number;
  ccu_balance?: number | null;
}

export interface ColabQueueOrphanWarning {
  ts: number;
  account: string;
  account_label?: string;
  endpoint: string;
  accelerator: string;
  detail: string;
}

export interface ColabQueueStatus {
  running: boolean;
  state: 'idle' | 'queued' | 'checking' | 'acquired' | 'stopped' | 'timeout' | 'error' | string;
  gpu_order: string[];
  account: string;
  shape: 'HIGH_RAM' | 'STANDARD' | string;
  interval_sec: number;
  max_minutes: number;
  max_duration_minutes?: number;
  allow_paid: boolean;
  prefer_warm: boolean;
  warm_policy?: 'managed_only' | 'adopt_external' | 'disabled' | string;
  auto_unassign?: boolean;
  min_vram_gb?: number;
  sliding_idle_minutes: number;
  hard_ttl_minutes: number;
  attempt: number;
  started_at?: number | null;
  expires_at?: number | null;
  next_attempt_at?: number | null;
  finished_at?: number | null;
  next_attempt_in_sec?: number | null;
  remaining_queue_sec?: number | null;
  min_interval_sec?: number;
  supported_gpus?: string[];
  last_message: string;
  last_error: string;
  acquired_runtime?: ColabQueueAcquiredRuntime | null;
  detected_external_runtimes?: ColabQueueExternalRuntime[];
  orphan_warnings?: ColabQueueOrphanWarning[];
  history: ColabQueueHistoryItem[];
}

export interface ColabRuntimeLiveItem {
  account: string;
  account_label?: string;
  endpoint: string;
  runtime_id?: string;
  accelerator: string;
  estimated_ccu_per_hour?: number;
  ccu_balance?: number | null;
  managed_by_aetherhub?: boolean;
  service_id?: string | null;
  adopted?: boolean;
  lease?: ColabLeaseItem | null;
  burning_warning?: boolean;
}

export interface DesktopShortcutStatus {
  ok?: boolean;
  supported: boolean;
  can_create?: boolean;
  install_mode?: string;
  blocked_reason?: string;
  platform?: string;
  desktop_exists: boolean;
  start_menu_exists: boolean;
  exists: boolean;
  desktop_path?: string;
  start_menu_path?: string;
  created?: string[];
  removed?: string[];
  failed?: Array<{ path: string; error: string }>;
  error?: string;
}

export interface DesktopRuntimeStatus {
  ok?: boolean;
  supported: boolean;
  desktop_mode: 'native' | 'tray_browser' | string;
  active_mode: string;
  tray_suspend_sec: number;
  memory_mb?: {
    python_mb: number | null;
    webview_mb: number;
    total_mb: number | null;
    webview_processes: number;
  };
}

export interface HandoverPolicy {
  alias: string;
  enabled: boolean;
  modality: 'language' | 'visual';
  preempt_lead_sec: number;
  cooldown_sec: number;
  max_drain_sec: number;
  auto_drain_old: boolean;
  degraded_handover: boolean;
  standby_rows: Array<{ machine: string; model: string; context?: number; devices?: string[] }>;
}

export interface RadeonPoolStatus {
  pool_id?: string;
  display_name?: string;
  resource_template?: string;
  gpu_count?: number;
  state?: 'available' | 'tight' | 'full' | 'unknown' | string;
  status?: string;
  phase?: string;
  fit_count?: number | null;
  queue_position?: number | null;
  queue_size?: number | null;
  gpu_allocated?: boolean;
  estimated_wait_minutes?: number | null;
  age_seconds?: number | null;
  stale?: boolean;
}

export interface RadeonQueueEntry {
  key?: string;
  status?: string;
  pool_status?: string;
  pool_status_label?: string;
  queue_position?: number | null;
  queue_size?: number | null;
  elapsed_sec?: number;
  stall_sec?: number;
  eta_sec?: number | null;
  eta_minutes?: number | null;
  minutes_per_slot?: number | null;
  eta_source?: string;
  eta_label?: string;
  message?: string;
}

export interface RadeonScheduleInfo {
  id?: string;
  state: 'scheduled' | 'triggered' | 'ready' | string;
  mode: 'prewarm' | 'deploy' | string;
  model?: string;
  context?: number | null;
  lead_minutes?: number;
  start_at?: number;
  target_ready_at?: number;
  starts_in_sec?: number;
  message?: string;
}

export interface RadeonGuardStatus {
  locked: boolean;
  idle_stop_sec: number;
  idle_sec: number | null;
  idle_remaining_sec: number | null;
  last_activity_at: number | null;
  auto_stopped_at: number | null;
  last_workload_status?: string;
  schedule: RadeonScheduleInfo | null;
}

export interface PlatformStatus {
  login: string;
  runtime: string;
  quota?: { remaining: number; unit: string; hourly?: number } | null;
  quota_state?: string;
  checked_at?: string;
  stale?: boolean;
  source_confirmed?: boolean;
  configured?: boolean;
  accounts?: ColabAccountStatus[];
  eligible_gpus?: string[];
  max_vram_gib?: number;
  pool_status?: RadeonPoolStatus | null;
  auto_launch?: boolean;
  unlimited_credits?: boolean;
  auth_mode?: string;
}

export interface GatewaySettings {
  fallback_enabled: boolean;
  fallback_main: string;
  fallback_fast: string;
  context_guard_mode: 'off' | 'clamp_only' | 'safe';
  compact_tools_on_pressure: boolean;
  loop_guard_enabled: boolean;
  radeon_queue_timeout_sec?: number;
  radeon_idle_stop_sec?: number;
}

export interface UpdateStatus {
  current_version: string;
  latest_version: string;
  update_available: boolean;
  release_url: string;
  releases_page: string;
  install_mode: 'uv_tool' | 'uvx' | 'pip' | 'git_checkout' | 'portable_zip' | string;
  upgrade_command: string;
  can_auto_upgrade: boolean;
  can_one_click_update?: boolean;
  upgrade_note: string;
  source: string;
  checked_at: number;
  disabled: boolean;
  error: string;
}

export interface UpdateApplyResponse {
  ok: boolean;
  status: string;
  current_version?: string;
  target_version?: string;
  install_mode?: string;
  will_restart?: boolean;
  active_work?: string[];
  added_dependencies?: string[];
  release_url?: string;
  message?: string;
  error?: string;
}

export interface AppState {
  app: string;
  brand: string;
  app_version?: string;
  update?: UpdateStatus;
  version: number;
  csrf: string;
  gateway: {
    base_url: string;
    active_count: number;
    healthy_count?: number;
    models: Array<{ id: string; model: string; title: string; machine: string; context?: number | null; healthy?: boolean }>;
    visual_count?: number;
    visual_models?: Array<{ id: string; model: string; title: string; machine: string; kind?: string; healthy?: boolean }>;
    aliases?: Record<string, string>;
    settings?: GatewaySettings;
    metrics?: {
      total_requests: number;
      total_errors: number;
      services: Record<
        string,
        {
          requests: number;
          errors: number;
          last_status: number | null;
          last_ttft_ms: number | null;
          avg_tps: number | null;
          last_used_at: number | null;
          inflight?: number;
        }
      >;
    };
    lifecycle?: {
      policies: Record<string, HandoverPolicy>;
      active_handovers: Record<string, { batch_id?: string; standby_machine?: string; triggered_at?: number; reason?: string }>;
      services: Record<
        string,
        {
          id: string;
          machine: string;
          state: 'healthy' | 'expiring_soon' | 'degraded' | 'draining' | 'unreachable';
          age_sec: number;
          ttl_sec: number | null;
          remaining_sec: number | null;
          inflight: number;
          draining: boolean;
        }
      >;
      events: Array<{ ts: number; alias: string; action: string; detail: string }>;
    };
  };
  local: LocalSnapshot;
  colab_settings?: ColabSettings;
  colab_queue?: ColabQueueStatus;
  radeon_queue?: Record<string, RadeonQueueEntry>;
  radeon_guard?: RadeonGuardStatus;
  hub_tokens?: {
    hf_configured: boolean;
    hf_source: 'saved' | 'env' | 'none';
    hf_preview: string;
    modelscope_configured: boolean;
    modelscope_source: 'saved' | 'env' | 'none';
    modelscope_preview: string;
  };
  runtime_versions?: {
    llama_cpp_tag: string;
    default_llama_cpp_tag: string;
  };
  engines?: EngineSpecInfo[];
  release: {
    machines: SshMachine[];
    batches: DeploymentBatch[];
    services: DeployedService[];
    portable: boolean;
  };
  health: {
    checked_at: number | null;
    checking: boolean;
    paused?: boolean;
    services: Record<
      string,
      {
        ready: boolean;
        label: string;
        url?: string;
        status_code?: number;
        consecutive_failures?: number;
        unreachable?: boolean;
      }
    >;
  };
  jobs: JobRecord[];
  latest_job: { id: string; action: string; state: string; started_at: string } | null;
  catalog: {
    providers: ProviderInfo[];
    models: ModelInfo[];
    webapps?: WebAppPreset[];
  };
  status_probes_paused: boolean;
}

export interface HfInspectShard {
  filename: string;
  bytes: number;
  sha256: string;
}

export interface HfInspectFile {
  filename: string;
  quant: string;
  bytes: number;
  download_gib: number;
  sha256: string;
  params: number;
  min_vram_gib: number;
  compatible_providers: string[];
  shards?: HfInspectShard[];
  shard_count?: number;
  hybrid_providers?: string[];
}

export interface HfCompanionRepo {
  repository: string;
  source_platform: 'huggingface' | 'modelscope';
  url: string;
}

export interface HfLinkedSpace {
  space_id: string;
  official: boolean;
  slug_match: boolean;
  score: number;
  url: string;
}

export interface ModelArchSpec {
  architecture: string;
  block_count?: number | null;
  head_count?: number | null;
  head_count_kv?: number | null;
  head_dim?: number | null;
  expert_count?: number | null;
  expert_used_count?: number | null;
  is_moe: boolean;
  max_context: number;
  kv_gib_per_8k: number;
  exact: boolean;
}

export interface DeployPlanItem {
  machine: string;
  machine_name: string;
  kind: 'local' | 'cloud' | 'ssh';
  vram_gib: number;
  logged_in: boolean;
  running: boolean;
  filename: string;
  quant: string;
  download_gib: number;
  context: number;
  kv_type: string;
  offload_mode: 'full' | 'moe_cpu';
  fit_grade: 'ideal' | 'good' | 'tight' | 'hybrid';
  vram_estimate: {
    weights_gib: number;
    vram_weights_gib: number;
    ram_offload_gib: number;
    kv_gib: number;
    overhead_gib: number;
    total_vram_gib: number;
    kv_type: string;
    exact_kv: boolean;
  };
  reasons: string[];
  summary: string;
  score: number;
}

export interface DeployPlanResponse {
  best: DeployPlanItem | null;
  alternatives: DeployPlanItem[];
  arch: ModelArchSpec;
}

export interface HfInspectResponse {
  kind?: 'model' | 'space' | 'image_model' | 'audio' | 'video_model' | 'safetensors';
  engine?: string;
  quantization?: string;
  format?: string;
  repository: string;
  space_id?: string;
  title?: string;
  sdk?: string;
  hardware?: string;
  pipeline_tag?: string;
  library_name?: string;
  download_gib?: number;
  has_model_index?: boolean;
  linked_spaces?: HfLinkedSpace[];
  recommended_space?: string | null;
  deploy_mode?: 'space' | 'diffusers' | 'comfyui';
  recommended_model?: string;
  preset_id?: string | null;
  recommended_provider?: string;
  min_vram_gib?: number;
  description?: string;
  revision: string;
  family: string;
  task?: 'chat' | 'embedding' | 'rerank' | 'asr' | 'tts' | 'image' | 'video';
  recommended_engine?: {
    engine: string;
    alternatives: string[];
    endpoints: string[];
    modalities: string[];
  };
  license: string;
  metadata_source: string;
  source_platform?: 'huggingface' | 'modelscope';
  resolved_from?: string;
  companion_repos?: HfCompanionRepo[];
  preferred_file?: string | null;
  max_context?: number;
  arch?: ModelArchSpec;
  recommended_mmproj?: { filename: string; bytes: number; sha256: string; download_gib: number };
  aux_files?: {
    mmproj?: Array<{ filename: string; bytes: number; sha256: string; download_gib: number }>;
    mtp?: Array<{ filename: string; bytes: number; sha256: string; download_gib: number }>;
  };
  files: HfInspectFile[];
}

export interface TelemetryGpu {
  index: number;
  uuid?: string;
  name: string;
  vendor: string;
  gpu_util_pct: number | null;
  mem_util_pct?: number | null;
  vram_used_mib: number;
  vram_total_mib: number;
  vram_used_gib: number;
  vram_total_gib: number;
  vram_pct: number | null;
  temp_c: number | null;
  power_w: number | null;
  power_limit_w?: number | null;
  util_samples?: number[];
  gpu_util_avg_pct?: number;
  gpu_util_min_pct?: number;
  gpu_util_max_pct?: number;
}

export interface TelemetryProcess {
  pid: number;
  name: string;
  scope?: 'container' | 'host_kfd' | string;
  vram_mib?: number;
  vram_gib?: number;
  cpu_pct?: number;
  ram_pct?: number;
  ram_mib?: number;
  cmd?: string;
}

export interface TelemetryHistoryPoint {
  ts: number;
  sampled_at: string;
  gpu_util_pct: number | null;
  vram_pct: number | null;
  vram_used_gib: number | null;
  vram_total_gib: number | null;
  cpu_pct: number | null;
  ram_pct: number | null;
  temp_c: number | null;
  power_w: number | null;
}

export interface TelemetrySnapshot {
  ok: boolean;
  target: string;
  label: string;
  status: string;
  message?: string;
  instance_id?: string;
  sampled_at: string;
  ts: number;
  latency_ms: number;
  samples: number;
  cached?: boolean;
  summary: {
    gpu_util_pct: number | null;
    vram_used_gib: number | null;
    vram_total_gib: number | null;
    vram_pct: number | null;
    cpu_pct: number | null;
    ram_pct: number | null;
    ram_used_gib: number | null;
    ram_total_gib: number | null;
    temp_c: number | null;
    power_w: number | null;
    gpu_util_samples?: number[];
  };
  gpus: TelemetryGpu[];
  cpu: {
    percent: number | null;
    cores?: number;
    host_cores?: number;
  };
  memory: {
    used_gib: number | null;
    total_gib: number | null;
    percent: number | null;
    source?: string;
  };
  processes: TelemetryProcess[];
  history: TelemetryHistoryPoint[];
}

export type ViewId = 'services' | 'deploy' | 'chat' | 'compute' | 'models' | 'activity';

declare global {
  interface Window {
    pywebview?: {
      api?: {
        is_desktop: () => Promise<boolean>;
        open_external: (url: string) => Promise<boolean>;
        pick_gguf_file?: (title?: string) => Promise<string | null>;
        quit_app: () => Promise<boolean>;
      };
    };
  }
}
