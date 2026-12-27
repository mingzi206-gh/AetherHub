// Brand marks bundled under src/assets/logos, drawn as single-color masks so each mark takes
// its brand colour from --logo-<slug> (see index.css) and follows the theme.
// Order matters: the first rule that matches wins, so specific brands precede generic ones.

// Vite hashes these into /assets/ at build time, so the app server's existing /assets mount
// serves them without a second static route.
const LOGO_URLS = import.meta.glob('../assets/logos/*.svg', {
  eager: true,
  query: '?url&no-inline',
  import: 'default',
}) as Record<string, string>;

const logoUrlBySlug = new Map(
  Object.entries(LOGO_URLS).map(([path, url]) => [path.replace(/^.*\/([^/]+)\.svg$/, '$1'), url]),
);

/** Bundled URL for a resolved mark, or null when the slug has no bundled file. */
export function brandLogoUrl(slug: string): string | null {
  return logoUrlBySlug.get(slug) ?? null;
}

// Model vendors: whose weights these are, never the hardware they happen to run on.
const VENDOR_RULES: Array<[RegExp, string]> = [
  [/deepseek/i, 'deepseek'],
  [/kimi|moonshot/i, 'moonshotai'],
  [/\bglm|chatglm|zhipu|z\.?ai\b/i, 'zdotai'],
  [/\bqwen|\bqwq\b|qwen-image|\bwan\d?\b/i, 'qwen'],
  // \b keeps the Llama mark off "ollama", which is a runner, not a Meta model.
  [/\bllama\b|meta-/i, 'meta'],
  [/mistral|mixtral|magistral|devstral|codestral|voxtral/i, 'mistralai'],
  [/gemma|paligemma|medgemma|\bgemini\b/i, 'google'],
  [/deepmind|\bimagen\b|\bveo\b/i, 'deepmind'],
  [/\bern[ei]e|baidu/i, 'baidu'],
  [/hunyuan|doubao|seed-oss|bytedance|tencent/i, 'bytedance'],
  [/minimax|abab/i, 'minimax'],
  [/sonar|perplexity/i, 'perplexity'],
  [/nemotron|nvidia/i, 'nvidia'],
  [/claude|anthropic/i, 'anthropic'],
  [/elevenlabs|eleven-/i, 'elevenlabs'],
  [/\bflux\b|black-?forest/i, 'flux'],
  [/tongyi|alibaba/i, 'alibabacloud'],
  // Runner and hub marks, so a card that only names its tooling still reads as a brand.
  [/\bollama\b/i, 'ollama'],
  [/huggingface|hf\.co|hf:/i, 'huggingface'],
];

// Compute providers: the machine a node brings. Radeon and Apple silicon only live here,
// because "AMD" in a model name means the card it was tested on, not the model's maker.
const PROVIDER_RULES: Array<[RegExp, string]> = [
  [/modelscope|魔搭/i, 'modelscope'],
  [/kaggle/i, 'kaggle'],
  [/colab/i, 'googlecolab'],
  [/radeon|\bamd\b/i, 'amd'],
  [/apple|metal|macos|unified/i, 'apple'],
];

const firstMatch = (rules: Array<[RegExp, string]>, text: Array<string | undefined | null>) => {
  const haystack = text.filter(Boolean).join(' · ');
  for (const [pattern, slug] of rules) {
    if (pattern.test(haystack)) return slug;
  }
  return null;
};

/** Vendor mark for these strings, or null when no mark applies. */
export function resolveBrandLogo(...text: Array<string | undefined | null>): string | null {
  return firstMatch(VENDOR_RULES, text);
}

/** Compute-provider mark for these strings, falling back to the vendor marks. */
export function resolveProviderLogo(...text: Array<string | undefined | null>): string | null {
  return firstMatch(PROVIDER_RULES, text) ?? firstMatch(VENDOR_RULES, text);
}
