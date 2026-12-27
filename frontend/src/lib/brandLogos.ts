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

const svgMaskUri = (svg: string) => `data:image/svg+xml,${encodeURIComponent(svg)}`;

// Square-proportioned mask overrides for cloud brands whose vendored SVG is a wide horizontal
// wordmark (which shrinks to hairline height inside an 18–24px icon box).
const COMPACT_ICON_MASK_URLS: Record<string, string> = {
  // AMD official square corner-arrow emblem (1:1 aspect ratio)
  amd: svgMaskUri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000" d="M2 2h20v20l-5.5-5.5v-9h-9L2 2zM7.5 8.6L2 14.1V22h7.9l5.5-5.5H7.5V8.6z"/></svg>',
  ),
  // Kaggle official "k" monogram extracted from kaggle.svg and centered in a 1:1 viewBox
  kaggle: svgMaskUri(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2.09 6.83 8 8"><path fill="#000" d="M.1025 7.3475c-.0681 0-.1022.0341-.1022.102v6.752c0 .0681.034.1022.1022.1022h.7049c.068 0 .1022-.034.1022-.1023v-1.481l.4187-.3985 1.5016 1.91c.041.0477.0884.0716.143.0716h.9091c.0476 0 .0748-.0135.0817-.0407.0135-.041.0066-.075-.0206-.1023l-1.9816-2.4618 1.9002-1.8384c.0204-.0205.0237-.051.01-.092-.0137-.0339-.0408-.051-.0816-.051h-.9398c-.0477 0-.0953.024-.143.0716L.9096 11.607V7.4496c0-.0679-.0342-.102-.1022-.102z"/></svg>',
  ),
};

/** Bundled URL for a resolved mark, or null when the slug has no bundled file. */
export function brandLogoUrl(slug: string): string | null {
  return COMPACT_ICON_MASK_URLS[slug] ?? logoUrlBySlug.get(slug) ?? null;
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
  [/doubao|seed-oss|bytedance/i, 'bytedance'],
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
