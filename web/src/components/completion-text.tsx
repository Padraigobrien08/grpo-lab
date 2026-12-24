import "katex/dist/katex.min.css";

import { MathBlock } from "@/components/math-block";
import { renderTex, splitMath } from "@/lib/math";
import { cn } from "@/lib/utils";

/**
 * A model's answer exactly as written, with its math rendered. Put it in a `whitespace-pre-wrap`
 * box. `mark` highlights one passage: it must appear in the text and not cut a formula in half.
 */
export function CompletionText({
  text,
  mark,
  markClass,
}: {
  text: string;
  mark?: string;
  markClass?: string;
}) {
  const at = mark ? text.indexOf(mark) : -1;
  const parts =
    mark && at >= 0
      ? [
          { text: text.slice(0, at), marked: false },
          { text: mark, marked: true },
          { text: text.slice(at + mark.length), marked: false },
        ]
      : [{ text, marked: false }];
  const segments = parts.flatMap((p) => splitMath(p.text).map((s) => ({ ...s, marked: p.marked })));

  return segments.map((seg, i, all) => {
    const marked = seg.marked && cn("rounded-sm px-1", markClass);
    if (seg.kind === "text") {
      // display math is a block already: drop the newline either side of it
      const isBlock = (s: (typeof all)[number] | undefined) => s?.kind === "math" && s.display;
      let t = seg.text;
      if (isBlock(all[i - 1])) t = t.replace(/^[ \t]*\n/, "");
      if (isBlock(all[i + 1])) t = t.replace(/\n[ \t]*$/, "");
      return seg.marked ? (
        <mark key={i} className={cn("box-decoration-clone text-inherit", marked)}>
          {t}
        </mark>
      ) : (
        <span key={i}>{t}</span>
      );
    }
    const html = renderTex(seg.tex, seg.display);
    const answer = seg.tex.includes("\\boxed");
    if (html === null) {
      return (
        <code key={i} className={cn("font-mono text-xs", marked)}>
          {seg.source}
        </code>
      );
    }
    const className = cn(
      "whitespace-normal",
      seg.display && "my-1 overflow-x-auto",
      answer && "rounded bg-answer px-1",
      answer && seg.display && "w-fit max-w-full",
      marked,
    );
    if (seg.display) return <MathBlock key={i} html={html} className={className} />;
    return (
      <span
        key={i}
        className={className}
        // KaTeX escapes the TeX it renders, and trust is off (see lib/math.ts)
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  });
}
