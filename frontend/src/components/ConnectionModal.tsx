import { useEffect, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { ArrowDown01Icon, ArrowRight01Icon, Cancel01Icon, Clock01Icon, Copy01Icon, Loading03Icon, RefreshIcon, SecurityCheckIcon, Tick02Icon, ViewIcon, ViewOffIcon, Wrench01Icon } from '@hugeicons/core-free-icons';
import type { AppState, DeployedService, GatewaySettings } from '../types';
import { apiRequest, copyToClipboard, formatDurationRemaining } from '../lib/api';
import { useI18n } from '../lib/i18n';

interface ConnectionModalProps {
  open: boolean;
  mode: 'gateway' | 'service';
  serviceId?: string;
  title?: string;
  state?: AppState | null;
  onRefreshState?: () => Promise<void>;
  onClose: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

type CodeTab = 'client' | 'claude' | 'codex' | 'agent' | 'mcp' | 'python' | 'curl' | 'images';

interface ToolProbeResult {
  ok: boolean;
  supported: boolean;
  model?: string;
  latency_ms?: number;
  tool_name?: string;
  detail: string;
}

const DEFAULT_GW_SETTINGS: GatewaySettings = {
  fallback_enabled: false,
  fallback_main: '',
  fallback_fast: '',
  context_guard_mode: 'safe',
  compact_tools_on_pressure: true,
  loop_guard_enabled: true,
};

interface CredData {
  base_url: string;
  model?: string;
  api_key: string;
  gateway_key?: string;
  models?: Array<{ id: string; model: string; title: string }>;
  visual_models?: Array<{ id: string; model: string; title: string; kind?: string }>;
  aliases?: Record<string, string>;
  settings?: GatewaySettings;
}

export function ConnectionModal({
  open,
  mode,
  serviceId,
  title,
  state,
  onRefreshState,
  onClose,
  onNotify,
}: ConnectionModalProps) {
  const { tx } = useI18n();
  const [data, setData] = useState<CredData | null>(null);
  const [loading, setLoading] = useState(false);
  const [tab, setTab] = useState<'fields' | 'code'>('fields');
  const [codeTab, setCodeTab] = useState<CodeTab>('client');
  const [claudeShell, setClaudeShell] = useState<'ps' | 'bash'>('ps');
  const [useMasterKey, setUseMasterKey] = useState(mode === 'gateway');
  const [showKey, setShowKey] = useState(false);
  const [copiedField, setCopiedField] = useState('');
  const [aliasName, setAliasName] = useState('');
  const [aliasTarget, setAliasTarget] = useState('');
  const [aliasBusy, setAliasBusy] = useState(false);
  const [handoverBusy, setHandoverBusy] = useState('');
  const [aliasesOpen, setAliasesOpen] = useState(false);
  const [agentSettingsOpen, setAgentSettingsOpen] = useState(false);
  const [gwSettings, setGwSettings] = useState<GatewaySettings>(DEFAULT_GW_SETTINGS);
  const [savingSettings, setSavingSettings] = useState(false);
  const [testingTools, setTestingTools] = useState(false);
  const [toolProbe, setToolProbe] = useState<ToolProbeResult | null>(null);

  const load = async () => {
    setLoading(true);
    try {
      if (mode === 'gateway') {
        const res = await apiRequest<CredData>('/api/gateway/key', { method: 'POST', body: {} });
        setData(res);
        setUseMasterKey(true);
        if (res.settings) {
          setGwSettings({ ...DEFAULT_GW_SETTINGS, ...res.settings });
        } else if (state?.gateway?.settings) {
          setGwSettings({ ...DEFAULT_GW_SETTINGS, ...state.gateway.settings });
        }
      } else if (serviceId) {
        const res = await apiRequest<CredData>('/api/services/connection', {
          method: 'POST',
          body: { id: serviceId },
        });
        setData(res);
        setUseMasterKey(Boolean(res.gateway_key));
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to load connection details', '读取连接信息失败'), 'error');
      onClose();
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) {
      setShowKey(false);
      setTab('fields');
      setAliasesOpen(false);
      setAgentSettingsOpen(false);
      setToolProbe(null);
      void load();
    } else {
      setData(null);
    }
  }, [open, mode, serviceId]);

  if (!open) return null;

  const allModels = [...(data?.models || []), ...(data?.visual_models || [])];
  const activeKey = useMasterKey ? (data?.gateway_key || data?.api_key || '') : (data?.api_key || '');
  const activeModel = data?.model || allModels[0]?.model || '<model-id>';
  const activeVisualModel = data?.visual_models?.[0]?.model || data?.model || 'radeon-ideogram46';
  const baseUrl = data?.base_url || '';

  const copy = async (label: string, val: string) => {
    if (await copyToClipboard(val)) {
      setCopiedField(label);
      setTimeout(() => setCopiedField(''), 1500);
    }
  };

  const rotateMaster = async () => {
    if (
      !window.confirm(
        tx(
          'Rotate the unified gateway master key? External clients (Cursor, Claude Code, Cherry Studio, etc.) will need the new key.',
          '确认重置统一网关主密钥吗？重置后 Cherry Studio、Cursor、Claude Code 等外部客户端需同步更新密钥。',
        ),
      )
    ) {
      return;
    }
    try {
      const res = await apiRequest<CredData>('/api/gateway/rotate', { method: 'POST', body: {} });
      setData(res);
      onNotify(tx('Gateway master key rotated', '已轮换统一网关密钥'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Key rotation failed', '轮换失败'), 'error');
    }
  };

  const saveAlias = async () => {
    const cleanAlias = aliasName.trim();
    const cleanTarget = (aliasTarget || allModels[0]?.model || '').trim();
    if (!cleanAlias || !cleanTarget) return;
    setAliasBusy(true);
    try {
      const res = await apiRequest<{ aliases: Record<string, string> }>('/api/gateway/aliases', {
        method: 'POST',
        body: { alias: cleanAlias, target: cleanTarget },
      });
      setData((prev) => (prev ? { ...prev, aliases: res.aliases } : prev));
      setAliasName('');
      await onRefreshState?.();
      onNotify(tx(`Bound alias ${cleanAlias} → ${cleanTarget}`, `已绑定别名 ${cleanAlias} → ${cleanTarget}`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to bind alias', '绑定别名失败'), 'error');
    } finally {
      setAliasBusy(false);
    }
  };

  const removeAlias = async (alias: string) => {
    setAliasBusy(true);
    try {
      const res = await apiRequest<{ aliases: Record<string, string> }>(
        `/api/gateway/aliases/${encodeURIComponent(alias)}`,
        { method: 'DELETE' },
      );
      setData((prev) => (prev ? { ...prev, aliases: res.aliases } : prev));
      await onRefreshState?.();
      onNotify(tx(`Removed alias ${alias}`, `已移除别名 ${alias}`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to remove alias', '移除别名失败'), 'error');
    } finally {
      setAliasBusy(false);
    }
  };

  const readyServices = (state?.release?.services || []).filter((s) => s.status === 'ready');
  const lifecycle = state?.gateway?.lifecycle;

  const resolveAliasServices = (targetCsv: string): DeployedService[] => {
    const targets = String(targetCsv || '')
      .split(',')
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
    return readyServices.filter((svc) => {
      const mid = (svc.client_model_id || svc.id).toLowerCase();
      return targets.some((t) => t === mid || t === svc.id.toLowerCase() || (mid.startsWith(t + '-') && t.length >= 4));
    });
  };

  const toggleHandover = async (alias: string, targetCsv: string) => {
    setHandoverBusy(alias);
    try {
      const existing = lifecycle?.policies?.[alias];
      if (existing) {
        await apiRequest('/api/gateway/handover', {
          method: 'POST',
          body: { ...existing, alias, enabled: !existing.enabled },
        });
        await onRefreshState?.();
        onNotify(
          existing.enabled
            ? tx(`Paused warm standby for "${alias}"`, `已暂停「${alias}」热备接力`)
            : tx(`Enabled warm standby for "${alias}"`, `已开启「${alias}」热备接力`),
        );
        return;
      }
      const matched = resolveAliasServices(targetCsv);
      const batches = state?.release?.batches || [];
      const standbyRows: Array<{ machine: string; model: string; context?: number; devices?: string[] }> = [];
      for (const svc of matched) {
        for (const b of batches) {
          const row = (b.rows || []).find((r) => r.service === svc.id && r.model && r.machine);
          if (row && row.model && row.machine) {
            const exists = standbyRows.some((x) => x.machine === row.machine && x.model === row.model);
            if (!exists) {
              standbyRows.push({
                machine: row.machine,
                model: row.model,
                ...(row.context ? { context: row.context } : {}),
                ...(row.devices?.length ? { devices: row.devices } : {}),
              });
            }
            break;
          }
        }
      }
      if (!standbyRows.length) {
        onNotify(
          tx(
            'No auto-rebuildable deployed model is bound to this alias yet. Deploy and bind a service first.',
            '该别名暂无可自动重建的已部署模型，请先部署并绑定服务后再开启热备接力',
          ),
          'error',
        );
        return;
      }
      await apiRequest('/api/gateway/handover', {
        method: 'POST',
        body: {
          alias,
          enabled: true,
          standby_rows: standbyRows,
        },
      });
      await onRefreshState?.();
      onNotify(tx(`Auto handover enabled for "${alias}"`, `已为「${alias}」开启到期自动热备接力`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to configure handover', '热备接力设置失败'), 'error');
    } finally {
      setHandoverBusy('');
    }
  };

  const saveGatewaySettings = async (patch: Partial<GatewaySettings>, toastMsg?: string) => {
    setSavingSettings(true);
    try {
      const res = await apiRequest<{ settings: GatewaySettings }>('/api/gateway/settings', {
        method: 'POST',
        body: patch,
      });
      if (res?.settings) {
        setGwSettings({ ...DEFAULT_GW_SETTINGS, ...res.settings });
      }
      await onRefreshState?.();
      if (toastMsg) onNotify(toastMsg);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to save gateway settings', '保存网关保护设置失败'), 'error');
    } finally {
      setSavingSettings(false);
    }
  };

  const runToolProbe = async () => {
    if (testingTools) return;
    setTestingTools(true);
    setToolProbe(null);
    try {
      const res = await apiRequest<ToolProbeResult>('/api/services/test-tools', {
        method: 'POST',
        body: mode === 'service' && serviceId ? { service_id: serviceId } : {},
      });
      setToolProbe(res);
    } catch (err) {
      setToolProbe({
        ok: false,
        supported: false,
        detail: err instanceof Error ? err.message : tx('Probe failed', '自检失败'),
      });
    } finally {
      setTestingTools(false);
    }
  };

  const anthropicBase = baseUrl.replace(/\/v1\/?$/, '');
  const fastModelHint = gwSettings.fallback_fast || activeModel;
  const anthropicPsSnippet = tx(
    `# Windows PowerShell · Claude Code direct (/v1/messages & count_tokens)
$env:ANTHROPIC_BASE_URL="${anthropicBase}"
$env:ANTHROPIC_AUTH_TOKEN="${activeKey}"
$env:ANTHROPIC_MODEL="${activeModel}"
$env:ANTHROPIC_SMALL_FAST_MODEL="${fastModelHint}"
claude`,
    `# Windows PowerShell · Claude Code 直连（支持 /v1/messages 与 count_tokens）
$env:ANTHROPIC_BASE_URL="${anthropicBase}"
$env:ANTHROPIC_AUTH_TOKEN="${activeKey}"
$env:ANTHROPIC_MODEL="${activeModel}"
$env:ANTHROPIC_SMALL_FAST_MODEL="${fastModelHint}"
claude`,
  );
  const anthropicSnippet = `# Bash / macOS / Linux · Claude Code / Anthropic SDK
export ANTHROPIC_BASE_URL="${anthropicBase}"
export ANTHROPIC_AUTH_TOKEN="${activeKey}"
export ANTHROPIC_MODEL="${activeModel}"
export ANTHROPIC_SMALL_FAST_MODEL="${fastModelHint}"
claude`;

  const codexSnippet = tx(
    `# ~/.codex/config.toml · Codex CLI direct (/v1/responses)
model_provider = "aetherhub"
model = "${activeModel}"

[model_providers.aetherhub]
name = "AetherHub"
base_url = "${baseUrl}"
env_key = "AETHERHUB_API_KEY"
wire_api = "responses"

# Export the key before running:
# PowerShell: $env:AETHERHUB_API_KEY="${activeKey}"; codex
# Bash:       export AETHERHUB_API_KEY="${activeKey}" && codex`,
    `# ~/.codex/config.toml · Codex CLI 直连 AetherHub (/v1/responses)
model_provider = "aetherhub"
model = "${activeModel}"

[model_providers.aetherhub]
name = "AetherHub"
base_url = "${baseUrl}"
env_key = "AETHERHUB_API_KEY"
wire_api = "responses"

# 运行前在终端设置密钥：
# PowerShell: $env:AETHERHUB_API_KEY="${activeKey}"; codex
# Bash:       export AETHERHUB_API_KEY="${activeKey}" && codex`,
  );

  const agentQuickGuide = tx(
    `# OpenClaw / Cline / Roo Code / OpenCode / Aider
• Provider / API Type: OpenAI Compatible (or Anthropic Compatible)
• Base URL: ${baseUrl} (Anthropic: ${anthropicBase})
• API Key: ${activeKey}
• Model ID: ${activeModel}

# Aider one-liner:
aider --openai-api-base ${baseUrl} --openai-api-key ${activeKey} --model openai/${activeModel}`,
    `# OpenClaw / Cline / Roo Code / OpenCode / Aider 通用配置
• Provider / API Type：OpenAI Compatible（或 Anthropic Compatible）
• Base URL：${baseUrl}（Anthropic 协议填 ${anthropicBase}）
• API Key：${activeKey}
• Model ID：${activeModel}

# Aider 一行启动示例：
aider --openai-api-base ${baseUrl} --openai-api-key ${activeKey} --model openai/${activeModel}`,
  );

  const mcpSnippet = tx(
    `# 1) Claude Code one-line local stdio MCP (blocks paid GPUs by default):
claude mcp add aetherhub -- aetherhub-mcp --url "${anthropicBase}"

# 2) Cursor / Codex / Meta Muse / Antigravity mcpServers config:
{
  "mcpServers": {
    "aetherhub": {
      "command": "aetherhub-mcp",
      "args": ["--url", "${anthropicBase}"]
    }
  }
}`,
    `# 1) Claude Code 一行注册本地算力调度 MCP（仅本机 stdio，默认拦截付费卡）：
claude mcp add aetherhub -- aetherhub-mcp --url "${anthropicBase}"

# 2) Cursor / Codex / Meta Muse / Antigravity 通用 mcpServers 配置：
{
  "mcpServers": {
    "aetherhub": {
      "command": "aetherhub-mcp",
      "args": ["--url", "${anthropicBase}"]
    }
  }
}`,
  );

  const clientQuickGuide = tx(
    `Cherry Studio / Cursor / Claude Code / Open WebUI:
• API Type: OpenAI Compatible
• Base URL: ${baseUrl}
• API Key: ${activeKey}
• Model ID: ${activeModel}`,
    `Cherry Studio / Cursor / Claude Code / Open WebUI：
• 接口类型：OpenAI Compatible
• API 地址（Base URL）：${baseUrl}
• API 密钥：${activeKey}
• 模型 ID：${activeModel}`,
  );

  const curlSnippet = `curl ${baseUrl}/chat/completions \\
  -H "Authorization: Bearer ${activeKey}" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${activeModel}",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'`;

  const pythonSnippet = `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="${activeKey}",
)
resp = client.chat.completions.create(
    model="${activeModel}",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)`;

  const imageSnippet = `# Text-to-Image / Image Edit (Ideogram 4.6 & ComfyUI)
img = client.images.generate(
    model="${activeVisualModel}",
    prompt="Minimalist isometric AI server rack, clean studio lighting",
    size="1024x1024",
    response_format="b64_json",
)
print(len(img.data[0].b64_json), img.data[0].revised_prompt)`;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]" onClick={onClose}>
      <div
        className="flex max-h-[86vh] w-full max-w-[630px] flex-col overflow-hidden rounded-2xl border border-line bg-surface"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex shrink-0 items-center justify-between border-b border-line px-6 py-4">
          <div>
            <p className="text-[14px] font-medium  text-ink-3">
              OpenAI / Anthropic Unified Gateway
            </p>
            <h2 className="mt-0.5 text-[15px] font-semibold text-ink">
              {mode === 'gateway' ? tx('AetherHub Unified Gateway', 'AetherHub 统一网关') : title || tx('Model Connection', '模型连接信息')}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-ink-3 hover:bg-surface-3 hover:text-ink"
          >
            <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
          {loading || !data ? (
            <div className="py-8 text-center text-[14px] text-ink-3">{tx('Loading credentials…', '正在读取密钥…')}</div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="inline-flex rounded-lg bg-surface-3 p-0.5">
                  <button
                    type="button"
                    onClick={() => setTab('fields')}
                    className={`rounded-lg px-3 py-1 text-[14px] font-medium transition ${
                      tab === 'fields' ? 'bg-surface text-ink shadow-none' : 'text-ink-3'
                    }`}
                  >
                    {tx('Client Setup', '客户端配置')}
                  </button>
                  <button
                    type="button"
                    onClick={() => setTab('code')}
                    className={`rounded-lg px-3 py-1 text-[14px] font-medium transition ${
                      tab === 'code' ? 'bg-surface text-ink shadow-none' : 'text-ink-3'
                    }`}
                  >
                    {tx('Code Snippets', '代码调用')}
                  </button>
                </div>

                {mode === 'service' && data.gateway_key && (
                  <div className="inline-flex rounded-lg border border-line p-0.5 text-[14px]">
                    <button
                      type="button"
                      onClick={() => setUseMasterKey(false)}
                      className={`rounded-lg px-2.5 py-1 transition ${
                        !useMasterKey ? 'solid' : 'text-ink-3'
                      }`}
                    >
                      {tx('Model Key', '单模型密钥')}
                    </button>
                    <button
                      type="button"
                      onClick={() => setUseMasterKey(true)}
                      className={`rounded-lg px-2.5 py-1 transition ${
                        useMasterKey ? 'solid' : 'text-ink-3'
                      }`}
                    >
                      {tx('Gateway Master Key', '统一网关密钥')}
                    </button>
                  </div>
                )}
              </div>

              {tab === 'fields' ? (
                <div className="space-y-3">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2 px-1">
                      <span className="caption">'Base URL'</span>
                      <div className="flex items-center gap-2.5">
                        <button
                          type="button"
                          onClick={() => copy('url', baseUrl)}
                          className="inline-flex items-center gap-1 text-[14px] font-medium text-ink-3 hover:text-ink"
                        >
                          {copiedField === 'url' ? <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" /> : <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />}
                          {copiedField === 'url' ? tx('Copied', '已复制') : tx('Copy', '复制')}
                        </button>
                      </div>
                    </div>
                    <div className="field-block">
                      <code className="block break-all font-mono text-[14px] text-ink-3">baseUrl</code>
                    </div>
                  </div>

                  {mode === 'service' && data.model && (
                    <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2 px-1">
                      <span className="caption">'Model ID'</span>
                      <div className="flex items-center gap-2.5">
                        <button
                          type="button"
                          onClick={() => copy('model', data.model!)}
                          className="inline-flex items-center gap-1 text-[14px] font-medium text-ink-3 hover:text-ink"
                        >
                          {copiedField === 'model' ? <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" /> : <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />}
                          {copiedField === 'model' ? tx('Copied', '已复制') : tx('Copy', '复制')}
                        </button>
                      </div>
                    </div>
                    <div className="field-block">
                      <code className="block break-all font-mono text-[14px] text-ink-3">data.model!</code>
                    </div>
                  </div>
                  )}

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2 px-1">
                      <span className="caption">{useMasterKey
                          ? tx('API Key (Unified Gateway · accesses all deployed models)', 'API Key（统一网关 · 可调全部已部署模型）')
                          : tx('API Key (Scoped to this model only)', 'API Key（仅限当前模型）')}</span>
                      <div className="flex items-center gap-2.5">
                        <button
                          type="button"
                          onClick={() => setShowKey((v) => !v)}
                          className="text-ink-3 hover:text-ink"
                          title={showKey ? tx('Hide', '隐藏') : tx('Show', '显示')}
                        >
                          {showKey ? <HugeiconsIcon icon={ViewOffIcon} className="h-3.5 w-3.5" /> : <HugeiconsIcon icon={ViewIcon} className="h-3.5 w-3.5" />}
                        </button>
                        <button
                          type="button"
                          onClick={() => copy('key', showKey ? activeKey : `${activeKey.slice(0, 9)}${'•'.repeat(24)}`)}
                          className="inline-flex items-center gap-1 text-[14px] font-medium text-ink-3 hover:text-ink"
                        >
                          {copiedField === 'key' ? <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" /> : <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />}
                          {copiedField === 'key' ? tx('Copied', '已复制') : tx('Copy', '复制')}
                        </button>
                      </div>
                    </div>
                    <div className="field-block">
                      <code className="block break-all font-mono text-[14px] text-ink-3">showKey ? activeKey : `${activeKey.slice(0, 9)}${'•'.repeat(24)}`</code>
                    </div>
                  </div>

                  {mode === 'service' && (
                    <div className="field-block flex flex-wrap items-center justify-between gap-2 text-[14px]">
                      <span className="text-ink-2">{tx('Verify Agent Tool Calling compatibility', '验证该模型是否支持 Agent 工具调用')}</span>
                      <button
                        type="button"
                        disabled={testingTools}
                        onClick={() => void runToolProbe()}
                        className="btn btn-outline disabled:opacity-45"
                      >
                        {testingTools ? <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" /> : <HugeiconsIcon icon={Wrench01Icon} className="h-3 w-3" />}
                        {testingTools ? tx('Testing…', '测试中…') : tx('Test Tool Calling', '测试 Tool Calling')}
                      </button>
                      {toolProbe && (
                        <div
                          className={`mt-1 w-full rounded-lg px-2.5 py-1.5 text-[14px] ${
                            toolProbe.supported
                              ? 'bg-ok-soft text-ok'
                              : 'bg-warn-soft text-warn'
                          }`}
                        >
                          {toolProbe.supported ? '✓ ' : '⚠ '}
                          {toolProbe.detail}
                          {toolProbe.latency_ms ? ` (${toolProbe.latency_ms}ms)` : ''}
                        </div>
                      )}
                    </div>
                  )}

                  {mode === 'gateway' && (
                    <div className="space-y-3 pt-1">
                      <div className="flex items-center justify-between text-[14px] text-ink-3">
                        <span>{tx('Compatible with OpenAI (/v1/chat & /v1/responses) and Anthropic (/v1/messages)', '兼容 OpenAI (/v1/chat & /v1/responses) 与 Anthropic (/v1/messages)')}</span>
                        <button
                          type="button"
                          onClick={rotateMaster}
                          className="inline-flex items-center gap-1 rounded-lg px-2 py-1 font-medium text-ink-2 hover:bg-surface-3"
                        >
                          <HugeiconsIcon icon={RefreshIcon} className="h-3 w-3" />
                          {tx('Rotate Key', '重置密钥')}
                        </button>
                      </div>

                      {(() => {
                        const aliasEntries = Object.entries(data.aliases || {});
                        const showAliasBody = aliasesOpen || aliasEntries.length > 0;
                        return (
                          <div className="rounded-xl border border-line bg-surface-2 p-3">
                            <button
                              type="button"
                              onClick={() => setAliasesOpen((v) => !v)}
                              className="flex w-full items-center justify-between gap-2 text-left"
                            >
                              <span className="inline-flex items-center gap-1.5 text-[14px] font-medium text-ink-2">
                                {showAliasBody ? (
                                  <HugeiconsIcon icon={ArrowDown01Icon} className="h-3.5 w-3.5 text-ink-4" />
                                ) : (
                                  <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5 text-ink-4" />
                                )}
                                {tx('Smart Routing Aliases & Warm Handover', '智能路由别名与热备接力')}
                                {aliasEntries.length > 0 ? (
                                  <span className="rounded-full bg-surface px-1.5 py-0.2 font-mono text-[14px] text-ink-2 ring-1 ring-line">
                                    {aliasEntries.length}
                                  </span>
                                ) : (
                                  <span className="font-normal text-ink-4">{tx('(optional)', '（可选）')}</span>
                                )}
                              </span>
                              {!showAliasBody && (
                                <span className="text-[14px] text-ink-4">{tx('Multi-node failover', '多节点自动回退')}</span>
                              )}
                            </button>
                            {showAliasBody && (
                              <>
                                <div className="mt-2.5 flex items-center gap-1.5">
                                  <input
                                    type="text"
                                    value={aliasName}
                                    onChange={(e) => setAliasName(e.target.value)}
                                    placeholder={tx('e.g. llm-main / img-studio', '如 llm-main / img-studio')}
                                    className="w-36 rounded-lg border border-line-2 bg-surface px-2.5 py-1 text-[14px] text-ink outline-none focus:border-ink"
                                  />
                                  <input
                                    type="text"
                                    list="ah-alias-targets"
                                    value={aliasTarget}
                                    onChange={(e) => setAliasTarget(e.target.value)}
                                    placeholder={allModels[0]?.model || tx('Model IDs (comma-separated)', '模型 ID（多个用逗号分隔）')}
                                    className="min-w-0 flex-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1 text-[14px] text-ink outline-none focus:border-ink"
                                  />
                                  <datalist id="ah-alias-targets">
                                    {allModels.map((m) => (
                                      <option key={m.id} value={m.model}>
                                        {m.title}
                                      </option>
                                    ))}
                                  </datalist>
                                  <button
                                    type="button"
                                    disabled={aliasBusy || !aliasName.trim() || !(aliasTarget.trim() || allModels.length)}
                                    onClick={() => void saveAlias()}
                                    className="rounded-lg solid px-2.5 py-1 text-[14px] font-medium hover:solid disabled:opacity-40"
                                  >
                                    {tx('Bind', '绑定')}
                                  </button>
                                </div>
                                {aliasEntries.length > 0 && (
                                  <div className="mt-2.5 space-y-1.5">
                                    {aliasEntries.map(([k, v]) => {
                              const matched = resolveAliasServices(v);
                              const policy = lifecycle?.policies?.[k];
                              const activeHo = lifecycle?.active_handovers?.[k];
                              let healthyNum = 0;
                              let warnNum = 0;
                              let minRemaining: number | null = null;
                              for (const svc of matched) {
                                const h = state?.health?.services?.[svc.id];
                                const lc = lifecycle?.services?.[svc.id];
                                const isReady = h ? h.ready : true;
                                if (typeof lc?.remaining_sec === 'number') {
                                  minRemaining =
                                    minRemaining === null ? lc.remaining_sec : Math.min(minRemaining, lc.remaining_sec);
                                }
                                if (lc?.draining || lc?.state === 'expiring_soon' || lc?.state === 'degraded') {
                                  warnNum += 1;
                                } else if (isReady) {
                                  healthyNum += 1;
                                }
                              }
                              const tone = activeHo || warnNum > 0
                                ? 'amber'
                                : healthyNum > 0
                                  ? 'emerald'
                                  : 'rose';
                              const countdown = formatDurationRemaining(minRemaining);
                              const chipClass =
                                tone === 'emerald'
                                  ? 'border-ok-line bg-ok-soft/70 text-ok hover:border-ok'
                                  : tone === 'amber'
                                    ? 'border-warn-line bg-warn-soft/70 text-warn hover:border-warn'
                                    : 'border-err-line bg-err-soft/60 text-err hover:border-err-line';
                              const dotClass =
                                tone === 'emerald'
                                  ? 'bg-ok'
                                  : tone === 'amber'
                                    ? 'bg-warn'
                                    : 'bg-err';

                              return (
                                <div
                                  key={k}
                                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-surface px-2.5 py-1.5"
                                >
                                  <button
                                    type="button"
                                    onClick={() => void copy(`alias-${k}`, k)}
                                    className={`inline-flex min-w-0 items-center gap-1.5 rounded-lg border px-2 py-0.5 font-mono text-[14px] transition-colors ${chipClass}`}
                                    title={tx(`Click to copy alias ${k} (target: ${v})`, `点击复制别名 ${k}（目标：${v}）`)}
                                  >
                                    <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotClass}`} />
                                    <span className="font-semibold">{k}</span>
                                    <span className="max-w-[170px] truncate opacity-75">→ {v}</span>
                                    {copiedField === `alias-${k}` && <HugeiconsIcon icon={Tick02Icon} className="h-3 w-3 shrink-0" />}
                                  </button>

                                  <div className="flex shrink-0 items-center gap-1.5">
                                    {countdown && (
                                      <span className="inline-flex items-center gap-0.5 font-mono text-[14px] text-ink-3 tabular-nums">
                                        <HugeiconsIcon icon={Clock01Icon} className="h-3 w-3" />
                                        {countdown}
                                      </span>
                                    )}
                                    <button
                                      type="button"
                                      disabled={handoverBusy === k}
                                      onClick={() => void toggleHandover(k, v)}
                                      className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 text-[14px] font-medium transition-colors disabled:opacity-40 ${
                                        activeHo
                                          ? 'border-warn-line bg-warn-soft text-warn'
                                          : policy?.enabled
                                            ? 'border-ok-line bg-ok-soft text-ok hover:bg-ok-soft'
                                            : 'border-line bg-surface-2 text-ink-2 hover:border-ink hover:text-ink'
                                      }`}
                                      title={tx('Spin up a warm standby and seamlessly switch before cloud expiry or degradation', '临近云端租期或节点降级时自动拉起备用节点并平滑切换')}
                                    >
                                      <HugeiconsIcon icon={SecurityCheckIcon} className="h-3 w-3" />
                                      {activeHo ? tx('Switching', '接力中') : policy?.enabled ? tx('Standby On', '热备开') : tx('Standby', '热备接力')}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={aliasBusy}
                                      onClick={() => void removeAlias(k)}
                                      className="rounded p-0.5 text-ink-4 hover:bg-err-soft hover:text-err"
                                      title={tx('Delete alias', '删除别名')}
                                    >
                                      <HugeiconsIcon icon={Cancel01Icon} className="h-3 w-3" />
                                    </button>
                                  </div>
                                </div>
                              );
                                    })}
                                  </div>
                                )}
                              </>
                            )}
                          </div>
                        );
                      })()}

                      {/* Collapsible Agent Compatibility & Context-Overflow Defense */}
                      <div className="rounded-xl border border-line bg-surface-2 p-3">
                        <button
                          type="button"
                          onClick={() => setAgentSettingsOpen((v) => !v)}
                          className="flex w-full items-center justify-between gap-2 text-left"
                        >
                          <span className="inline-flex items-center gap-1.5 text-[14px] font-medium text-ink-2">
                            {agentSettingsOpen ? (
                              <HugeiconsIcon icon={ArrowDown01Icon} className="h-3.5 w-3.5 text-ink-4" />
                            ) : (
                              <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5 text-ink-4" />
                            )}
                            {tx('Agent Compatibility & Context-Overflow Guard', 'Agent 兼容与防爆上下文')}
                          </span>
                          <span className="inline-flex items-center gap-1.5 text-[14px] text-ink-3">
                            {gwSettings.fallback_enabled && (
                              <span className="rounded bg-ok-soft px-1.5 py-0.2 font-medium text-ok">
                                {tx('Fallback On', '兜底开')}
                              </span>
                            )}
                            <span className="rounded bg-surface px-1.5 py-0.2 text-ink-2 ring-1 ring-line">
                              {gwSettings.context_guard_mode === 'safe'
                                ? tx('Guard On', '防爆开')
                                : gwSettings.context_guard_mode === 'clamp_only'
                                  ? tx('Clamp Only', '仅限流')
                                  : tx('Off', '已关闭')}
                            </span>
                          </span>
                        </button>

                        {agentSettingsOpen && (
                          <div className="mt-3 space-y-3 border-t border-line pt-3 text-[14px]">
                            <div className="flex items-start justify-between gap-3">
                              <div>
                                <div className="font-medium text-ink">{tx('Unknown Model Fallback', '未知模型自动兜底')}</div>
                                <div className="mt-0.5 text-[14px] text-ink-3">
                                  {tx('Intercepts Claude Code haiku/sonnet or default Codex model names to prevent 404s', '拦截 Claude Code 后台 haiku/sonnet 或 Codex 默认模型名，避免 404')}
                                </div>
                              </div>
                              <button
                                type="button"
                                disabled={savingSettings}
                                onClick={() =>
                                  void saveGatewaySettings(
                                    { fallback_enabled: !gwSettings.fallback_enabled },
                                    !gwSettings.fallback_enabled
                                      ? tx('Enabled unknown model fallback', '已开启未知模型自动兜底')
                                      : tx('Disabled unknown model fallback', '已关闭未知模型自动兜底'),
                                  )
                                }
                                className={`shrink-0 rounded-lg border px-2.5 py-1 text-[14px] font-medium transition ${
                                  gwSettings.fallback_enabled
                                    ? 'border-ink solid'
                                    : 'border-line-2 bg-surface text-ink-2 hover:border-ink'
                                }`}
                              >
                                {gwSettings.fallback_enabled ? tx('Enabled', '已开启') : tx('Off', '未开启')}
                              </button>
                            </div>

                            {gwSettings.fallback_enabled && (
                              <div className="grid grid-cols-2 gap-2">
                                <label className="space-y-1">
                                  <span className="text-[14px] text-ink-3">{tx('Primary Fallback Model / Alias (optional)', '主力默认模型/别名（可选）')}</span>
                                  <input
                                    type="text"
                                    list="ah-alias-targets"
                                    value={gwSettings.fallback_main}
                                    onChange={(e) => setGwSettings((s) => ({ ...s, fallback_main: e.target.value }))}
                                    onBlur={() => void saveGatewaySettings({ fallback_main: gwSettings.fallback_main })}
                                    placeholder={tx('Auto-pick live model if blank', '留空自动选在线模型')}
                                    className="w-full rounded-lg border border-line-2 bg-surface px-2 py-1 text-[14px] text-ink outline-none focus:border-ink"
                                  />
                                </label>
                                <label className="space-y-1">
                                  <span className="text-[14px] text-ink-3">{tx('Fast Model (matches haiku/mini)', '轻量快模型（匹配 haiku/mini）')}</span>
                                  <input
                                    type="text"
                                    list="ah-alias-targets"
                                    value={gwSettings.fallback_fast}
                                    onChange={(e) => setGwSettings((s) => ({ ...s, fallback_fast: e.target.value }))}
                                    onBlur={() => void saveGatewaySettings({ fallback_fast: gwSettings.fallback_fast })}
                                    placeholder={tx('Reuse primary model if blank', '留空复用主力模型')}
                                    className="w-full rounded-lg border border-line-2 bg-surface px-2 py-1 text-[14px] text-ink outline-none focus:border-ink"
                                  />
                                </label>
                              </div>
                            )}

                            <div className="space-y-1.5">
                              <div className="flex items-center justify-between gap-2">
                                <span className="font-medium text-ink">{tx('Context-Overflow Guard', '上下文防爆保护')}</span>
                                <div className="inline-flex rounded-lg border border-line bg-surface p-0.5 text-[14px]">
                                  {(
                                    [
                                      ['safe', tx('Standard', '标准防爆')],
                                      ['clamp_only', tx('Clamp Only', '仅钳位')],
                                      ['off', tx('Off', '关闭')],
                                    ] as Array<[GatewaySettings['context_guard_mode'], string]>
                                  ).map(([modeKey, label]) => (
                                    <button
                                      key={modeKey}
                                      type="button"
                                      disabled={savingSettings}
                                      onClick={() =>
                                        void saveGatewaySettings(
                                          { context_guard_mode: modeKey },
                                          tx(`Context guard set to "${label}"`, `上下文防爆已切换为「${label}」`),
                                        )
                                      }
                                      className={`rounded-lg px-2 py-0.5 font-medium transition ${
                                        gwSettings.context_guard_mode === modeKey
                                          ? 'solid'
                                          : 'text-ink-3 hover:text-ink'
                                      }`}
                                    >
                                      {label}
                                    </button>
                                  ))}
                                </div>
                              </div>
                              <p className="text-[14px] leading-relaxed text-ink-3">
                                {tx(
                                  'Clamps excessive max_tokens and batch-prunes old reasoning & large tool outputs past 85% context (preserving active tool pairs and KV cache).',
                                  '自动钳位过高 max_tokens；超 85% 窗口时批量清理旧思考与历史大工具输出（成对保工具链、保 KV 缓存）。',
                                )}
                              </p>
                            </div>

                            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[14px]">
                              <div className="flex flex-wrap items-center gap-3 text-ink-2">
                                <label className="inline-flex cursor-pointer items-center gap-1.5">
                                  <input
                                    type="checkbox"
                                    checked={gwSettings.loop_guard_enabled}
                                    disabled={savingSettings}
                                    onChange={(e) =>
                                      void saveGatewaySettings({ loop_guard_enabled: e.target.checked })
                                    }
                                    className="rounded border-line-2 accent-ink"
                                  />
                                  {tx('Repetition Loop Breaker', '复读死循环熔断')}
                                </label>
                                <label className="inline-flex cursor-pointer items-center gap-1.5">
                                  <input
                                    type="checkbox"
                                    checked={gwSettings.compact_tools_on_pressure}
                                    disabled={savingSettings}
                                    onChange={(e) =>
                                      void saveGatewaySettings({ compact_tools_on_pressure: e.target.checked })
                                    }
                                    className="rounded border-line-2 accent-ink"
                                  />
                                  {tx('Compact Tool Schemas Under Pressure', '超压精简工具描述')}
                                </label>
                              </div>

                              {(data.models?.length || 0) > 0 && (
                                <button
                                  type="button"
                                  disabled={testingTools}
                                  onClick={() => void runToolProbe()}
                                  className="btn btn-outline disabled:opacity-45"
                                >
                                  {testingTools ? (
                                    <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" />
                                  ) : (
                                    <HugeiconsIcon icon={Wrench01Icon} className="h-3 w-3" />
                                  )}
                                  {testingTools ? tx('Testing…', '自检中…') : tx('Test Tool Calling', '测试 Tool Calling')}
                                </button>
                              )}
                            </div>

                            {toolProbe && (
                              <div
                                className={`rounded-lg px-2.5 py-1.5 text-[14px] ${
                                  toolProbe.supported
                                    ? 'bg-ok-soft text-ok'
                                    : 'bg-warn-soft text-warn'
                                }`}
                              >
                                {toolProbe.supported ? '✓ ' : '⚠ '}
                                {toolProbe.model ? `[${toolProbe.model}] ` : ''}
                                {toolProbe.detail}
                                {toolProbe.latency_ms ? ` (${toolProbe.latency_ms}ms)` : ''}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                (() => {
                  const codeSpec: Record<CodeTab, { label: string; title: string; snippet: string }> = {
                    client: {
                      label: tx('Clients', '客户端'),
                      title: tx('Cherry Studio / Cursor / Open WebUI Quick Setup', 'Cherry Studio / Cursor / Open WebUI 一键配置'),
                      snippet: clientQuickGuide,
                    },
                    claude: {
                      label: 'Claude Code',
                      title:
                        claudeShell === 'ps'
                          ? 'Claude Code · Windows PowerShell (/v1/messages)'
                          : 'Claude Code / Anthropic SDK · Bash (/v1/messages)',
                      snippet: claudeShell === 'ps' ? anthropicPsSnippet : anthropicSnippet,
                    },
                    codex: {
                      label: 'Codex CLI',
                      title: tx('OpenAI Codex CLI · /v1/responses Direct Config', 'OpenAI Codex CLI · /v1/responses 直连配置'),
                      snippet: codexSnippet,
                    },
                    agent: {
                      label: 'OpenClaw',
                      title: tx('OpenClaw / Cline / Roo Code / Aider Setup', 'OpenClaw / Cline / Roo Code / Aider 接入指南'),
                      snippet: agentQuickGuide,
                    },
                    mcp: {
                      label: 'MCP',
                      title: tx('Local Stdio MCP · Agent Compute Orchestration (Zero Secret Echo)', '本地 stdio MCP · 让 Agent 按需启停算力（零密钥回显）'),
                      snippet: mcpSnippet,
                    },
                    python: {
                      label: 'Python',
                      title: 'Python · OpenAI SDK',
                      snippet: pythonSnippet,
                    },
                    curl: {
                      label: 'cURL',
                      title: 'cURL · /v1/chat/completions',
                      snippet: curlSnippet,
                    },
                    images: {
                      label: 'Images',
                      title: 'OpenAI Images API · /v1/images/generations',
                      snippet: imageSnippet,
                    },
                  };
                  const active = codeSpec[codeTab];
                  return (
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-center gap-1 rounded-lg border border-line bg-surface-2 p-1">
                        {(['client', 'claude', 'codex', 'agent', 'mcp', 'python', 'curl', 'images'] as CodeTab[]).map((k) => (
                          <button
                            key={k}
                            type="button"
                            onClick={() => setCodeTab(k)}
                            className={`rounded-lg px-2 py-1 text-[14px] font-medium transition-colors ${
                              codeTab === k
                                ? 'solid'
                                : 'text-ink-3 hover:text-ink'
                            }`}
                          >
                            {codeSpec[k].label}
                          </button>
                        ))}
                      </div>

                      <div className="overflow-hidden rounded-xl border border-line bg-surface-2">
                        <div className="flex items-center justify-between gap-2 border-b border-line bg-surface px-3 py-2 text-[14px]">
                          <span className="truncate font-medium text-ink-2">{active.title}</span>
                          <div className="flex shrink-0 items-center gap-2">
                            {codeTab === 'claude' && (
                              <div className="inline-flex rounded-lg border border-line bg-surface-2 p-0.5 text-[14px]">
                                <button
                                  type="button"
                                  onClick={() => setClaudeShell('ps')}
                                  className={`rounded px-1.5 py-0.5 font-medium ${
                                    claudeShell === 'ps' ? 'solid' : 'text-ink-3'
                                  }`}
                                >
                                  PowerShell
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setClaudeShell('bash')}
                                  className={`rounded px-1.5 py-0.5 font-medium ${
                                    claudeShell === 'bash' ? 'solid' : 'text-ink-3'
                                  }`}
                                >
                                  Bash
                                </button>
                              </div>
                            )}
                            <button
                              type="button"
                              onClick={() => copy(`code-${codeTab}-${claudeShell}`, active.snippet)}
                              className="inline-flex items-center gap-1 font-medium text-ink hover:opacity-70"
                            >
                              {copiedField === `code-${codeTab}-${claudeShell}` ? (
                                <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" />
                              ) : (
                                <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />
                              )}
                              {copiedField === `code-${codeTab}-${claudeShell}` ? tx('Copied', '已复制') : tx('Copy', '复制')}
                            </button>
                          </div>
                        </div>
                        <pre className="overflow-x-auto p-3.5 font-mono text-[14px] leading-relaxed text-ink">
                          {active.snippet}
                        </pre>
                      </div>
                    </div>
                  );
                })()
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
