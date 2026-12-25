import { useState, type ReactNode } from 'react';
import { Brain, Check, ChevronDown, ChevronRight, Copy } from 'lucide-react';
import { copyToClipboard, openExternalUrl } from '../lib/api';
import { useI18n } from '../lib/i18n';

interface MarkdownContentProps {
  content: string;
  reasoning?: string;
  streaming?: boolean;
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const { tx } = useI18n();
  const [copied, setCopied] = useState(false);
  const handleCopy = async () => {
    if (await copyToClipboard(code)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    }
  };
  return (
    <div className="my-2.5 overflow-hidden rounded-xl border border-[#27272A] bg-[#16171A] text-[#E4E4E7]">
      <div className="flex items-center justify-between border-b border-white/10 bg-[#1E2025] px-3 py-1.5 text-[11px] text-[#A1A1AA]">
        <span className="font-mono uppercase tracking-wide">{lang || 'code'}</span>
        <button
          type="button"
          onClick={() => void handleCopy()}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[#D4D4D8] transition hover:bg-white/10 hover:text-white"
        >
          {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
          {copied ? tx('Copied', '已复制') : tx('Copy', '复制')}
        </button>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-[12px] leading-relaxed">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function renderInline(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  // Matches `code`, **bold**, ~~strike~~, *italic*, or [label](https://...)
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|~~[^~\n]+~~|\*[^*\n]+\*|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let key = 0;
  while ((match = pattern.exec(text)) !== null) {
    if (match[0].length === 0) break;
    if (match.index > last) {
      nodes.push(text.slice(last, match.index));
    }
    const token = match[0];
    if (token.startsWith('`')) {
      nodes.push(
        <code
          key={key++}
          className="rounded bg-[#F1F2F5] px-1.5 py-0.5 font-mono text-[12px] text-[#111113]"
        >
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith('**')) {
      nodes.push(
        <strong key={key++} className="font-semibold text-[#111113]">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith('~~')) {
      nodes.push(
        <del key={key++} className="text-[#8A8F98]">
          {token.slice(2, -2)}
        </del>,
      );
    } else if (token.startsWith('*')) {
      nodes.push(
        <em key={key++} className="italic">
          {token.slice(1, -1)}
        </em>,
      );
    } else if (token.startsWith('[')) {
      const m = token.match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/);
      if (m) {
        nodes.push(
          <a
            key={key++}
            href={m[2]}
            target="_blank"
            rel="noreferrer"
            onClick={(e) => {
              e.preventDefault();
              openExternalUrl(m[2]);
            }}
            className="text-blue-600 underline decoration-blue-300 underline-offset-2 hover:text-blue-800"
          >
            {m[1]}
          </a>,
        );
      } else {
        nodes.push(token);
      }
    }
    last = match.index + token.length;
  }
  if (last < text.length) {
    nodes.push(text.slice(last));
  }
  return nodes;
}

function renderProseBlock(block: string, baseKey: string): ReactNode[] {
  const lines = block.split('\n');
  const out: ReactNode[] = [];
  let i = 0;
  let guard = 0;
  const maxSteps = lines.length + 4;

  while (i < lines.length && guard++ < maxSteps) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) {
      out.push(<hr key={`${baseKey}-hr-${i}`} className="my-3 border-[#EAECEF]" />);
      i++;
      continue;
    }

    // Headings (supports partial streaming tokens like "## " without stalling)
    const heading = line.match(/^\s*(#{1,6})(?:\s+(.*)|\s*)$/);
    if (heading && (heading[2] !== undefined || line.trim().length <= 6)) {
      const level = heading[1].length;
      const text = (heading[2] || '').trim();
      const cls =
        level === 1
          ? 'mt-3 mb-1.5 text-[16px] font-semibold text-[#111113]'
          : level === 2
            ? 'mt-3 mb-1.5 text-[14.5px] font-semibold text-[#111113]'
            : 'mt-2.5 mb-1 text-[13.5px] font-semibold text-[#111113]';
      if (text) {
        out.push(
          <div key={`${baseKey}-h-${i}`} className={cls}>
            {renderInline(text)}
          </div>,
        );
      }
      i++;
      continue;
    }

    // Markdown table
    if (
      line.includes('|') &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const parseCells = (row: string) =>
        row
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((c) => c.trim());
      const header = parseCells(line);
      const bodyRows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        bodyRows.push(parseCells(lines[i]));
        i++;
      }
      out.push(
        <div key={`${baseKey}-tbl-${i}`} className="my-2.5 overflow-x-auto rounded-lg border border-[#E6E8EC]">
          <table className="w-full border-collapse text-left text-[12.5px]">
            <thead className="bg-[#F7F8FA] text-[#3F434D]">
              <tr>
                {header.map((cell, ci) => (
                  <th key={ci} className="border-b border-[#E6E8EC] px-3 py-1.5 font-semibold">
                    {renderInline(cell)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0F1F4]">
              {bodyRows.map((row, ri) => (
                <tr key={ri}>
                  {row.map((cell, ci) => (
                    <td key={ci} className="px-3 py-1.5 text-[#111113]">
                      {renderInline(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      out.push(
        <blockquote
          key={`${baseKey}-q-${i}`}
          className="my-2 border-l-2 border-[#D0D5DD] bg-[#FAFAFA] py-1 pl-3 pr-2 text-[12.5px] text-[#4A4E5A]"
        >
          {quoteLines.map((ql, qi) => (
            <p key={qi} className={qi > 0 ? 'mt-1' : ''}>
              {renderInline(ql)}
            </p>
          ))}
        </blockquote>,
      );
      continue;
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, ''));
        i++;
      }
      out.push(
        <ul key={`${baseKey}-ul-${i}`} className="my-1.5 list-disc space-y-1 pl-5">
          {items.map((it, idx) => (
            <li key={idx}>{renderInline(it)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i++;
      }
      out.push(
        <ol key={`${baseKey}-ol-${i}`} className="my-1.5 list-decimal space-y-1 pl-5">
          {items.map((it, idx) => (
            <li key={idx}>{renderInline(it)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph (collect consecutive plain lines; ALWAYS advance i by >= 1 to prevent infinite loops on partial streaming tokens)
    const para: string[] = [];
    const start = i;
    while (
      i < lines.length &&
      lines[i].trim() &&
      (i === start || !/^\s*(?:#{1,6}(?:\s+|$)|[-*•]\s+|\d+\.\s+|>\s?|---|\*\*\*|___)/.test(lines[i]))
    ) {
      para.push(lines[i]);
      i++;
    }
    if (i === start) {
      para.push(lines[i]);
      i++;
    }
    out.push(
      <p key={`${baseKey}-p-${start}`} className="my-1.5 leading-relaxed">
        {para.map((pl, pi) => (
          <span key={pi}>
            {pi > 0 && <br />}
            {renderInline(pl)}
          </span>
        ))}
      </p>,
    );
  }

  return out;
}

function splitInlineThink(rawContent: string, externalReasoning?: string): { reasoning: string; body: string } {
  let reasoning = (externalReasoning || '').trim();
  let body = rawContent;
  const closedMatch = body.match(/^<think>([\s\S]*?)<\/think>\s*/i);
  if (closedMatch) {
    reasoning = [reasoning, closedMatch[1].trim()].filter(Boolean).join('\n\n');
    body = body.slice(closedMatch[0].length);
  } else if (/^<think>/i.test(body)) {
    const openThink = body.replace(/^<think>/i, '').trim();
    reasoning = [reasoning, openThink].filter(Boolean).join('\n\n');
    body = '';
  }
  return { reasoning, body };
}

export function MarkdownContent({ content, reasoning, streaming }: MarkdownContentProps) {
  const { tx } = useI18n();
  const { reasoning: thought, body } = splitInlineThink(content, reasoning);
  const [thinkOpen, setThinkOpen] = useState(false);

  // Split body by fenced code blocks ```lang ... ```
  const segments: Array<{ type: 'text' | 'code'; lang?: string; value: string }> = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)(?:```|$)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = fenceRe.exec(body)) !== null) {
    if (m[0].length === 0) break;
    if (m.index > last) {
      segments.push({ type: 'text', value: body.slice(last, m.index) });
    }
    segments.push({ type: 'code', lang: m[1] || '', value: m[2].replace(/\n$/, '') });
    last = m.index + m[0].length;
  }
  if (last < body.length) {
    segments.push({ type: 'text', value: body.slice(last) });
  }

  const isThinkingNow = Boolean(streaming && thought && !body);

  return (
    <div className="min-w-0 text-[13.5px] leading-relaxed text-[#111113] [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
      {thought && (
        <div className="mb-2.5 overflow-hidden rounded-xl border border-[#E6E8EC] bg-[#F8F9FB]">
          <button
            type="button"
            onClick={() => setThinkOpen((v) => !v)}
            className="flex w-full items-center justify-between px-3 py-1.5 text-left text-[11.5px] font-medium text-[#555966] transition hover:bg-black/[0.02]"
          >
            <span className="inline-flex items-center gap-1.5">
              <Brain className={`h-3.5 w-3.5 ${isThinkingNow ? 'animate-pulse text-amber-500' : 'text-[#646873]'}`} />
              {isThinkingNow ? tx('Thinking…', '正在深度思考…') : tx('Thought Process', '已深度思考')}
              <span className="font-mono text-[10.5px] text-[#8A8F98]">
                ({tx(`${thought.length} chars`, `${thought.length} 字`)})
              </span>
            </span>
            {thinkOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>
          {(thinkOpen || isThinkingNow) && (
            <div className="max-h-60 overflow-y-auto border-t border-[#ECEEF2] px-3 py-2 whitespace-pre-wrap font-mono text-[11.5px] leading-relaxed text-[#555966]">
              {thought}
            </div>
          )}
        </div>
      )}

      {segments.length === 0 && !thought ? (
        <span className="inline-block animate-pulse text-[#8A8F98]">…</span>
      ) : (
        segments.map((seg, idx) =>
          seg.type === 'code' ? (
            <CodeBlock key={`cb-${idx}`} lang={seg.lang || ''} code={seg.value} />
          ) : (
            <div key={`tx-${idx}`}>{renderProseBlock(seg.value, `s${idx}`)}</div>
          ),
        )
      )}
    </div>
  );
}
