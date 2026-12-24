"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { REPO_URL, SITE_NAME } from "@/lib/site";

const PAGES = [
  { href: "/problems", label: "Problems" },
  { href: "/answers", label: "Answers" },
  { href: "/how-it-learns", label: "How it learns" },
  { href: "/runs", label: "Runs", children: ["/run", "/rollouts"] },
  { href: "/compare", label: "Compare" },
  { href: "/journal", label: "Journal" },
];

export function SiteHeader() {
  const path = usePathname();
  return (
    <header className="border-b">
      <div className="mx-auto flex min-h-12 w-full flex-wrap max-w-6xl 2xl:max-w-[88rem] items-center gap-x-4 gap-y-1 px-4 py-2 whitespace-nowrap sm:gap-x-6">
        <Link href="/" className="font-semibold tracking-tight">
          {SITE_NAME}
        </Link>
        <nav
          aria-label="Main"
          className="flex flex-wrap gap-x-3 gap-y-1 text-sm text-muted-foreground sm:gap-x-4"
        >
          {PAGES.map(({ href, label, children }) => (
            <Link
              key={href}
              href={href}
              // "page" is this exact page; "true" marks the section a run or its rollouts sit in.
              aria-current={path === href ? "page" : children?.includes(path) ? "true" : undefined}
              className="py-0.5 hover:text-foreground aria-[current]:text-foreground aria-[current]:underline aria-[current]:underline-offset-4"
            >
              {label}
            </Link>
          ))}
        </nav>
        <a
          href={REPO_URL}
          // Below sm the nav needs the room; the front page links to GitHub anyway.
          className="ml-auto hidden text-sm text-muted-foreground hover:text-foreground sm:inline"
        >
          GitHub
        </a>
      </div>
    </header>
  );
}
