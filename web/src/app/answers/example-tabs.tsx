"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import type { ReactNode } from "react";

/**
 * Shows one example at a time, chosen by ?example=<test index>. The panels arrive already rendered
 * from the server page, so neither the answers nor KaTeX end up in the browser bundle.
 */
export function ExampleTabs({
  examples,
}: {
  examples: { id: string; label: string; panel: ReactNode }[];
}) {
  const requested = useSearchParams().get("example");
  const router = useRouter();
  const pathname = usePathname();
  const current = examples.find((e) => e.id === requested) ?? examples[0];

  return (
    <>
      <fieldset className="mt-6 font-sans text-sm">
        <legend className="sr-only">Example</legend>
        <div className="flex flex-wrap gap-2">
          {examples.map((e) => (
            <label
              key={e.id}
              className="flex min-h-10 cursor-pointer items-center rounded-md border border-(--rule) px-3 font-medium hover:border-(--ink) has-checked:border-(--ink) has-checked:bg-(--ink) has-checked:text-(--paper) has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-(--accent)"
            >
              <input
                type="radio"
                name="example"
                value={e.id}
                checked={e === current}
                onChange={() => router.replace(`${pathname}?example=${e.id}`, { scroll: false })}
                className="sr-only"
              />
              {e.label}
            </label>
          ))}
        </div>
      </fieldset>
      {current.panel}
    </>
  );
}
