import Link from "next/link";

export function SiteHeader() {
  return (
    <header className="border-b">
      <div className="mx-auto flex min-h-12 w-full flex-wrap max-w-6xl 2xl:max-w-[88rem] items-center gap-x-4 gap-y-1 px-4 py-2 whitespace-nowrap sm:gap-x-6">
        <Link href="/" className="font-semibold tracking-tight">
          grpo-lab
        </Link>
        <nav className="flex flex-wrap gap-x-3 gap-y-1 text-sm text-muted-foreground sm:gap-x-4">
          <Link href="/problems" className="hover:text-foreground">
            Problems
          </Link>
          <Link href="/answers" className="hover:text-foreground">
            Answers
          </Link>
          <Link href="/how-it-learns" className="hover:text-foreground">
            How it learns
          </Link>
          <Link href="/runs" className="hover:text-foreground">
            Runs
          </Link>
          <Link href="/compare" className="hover:text-foreground">
            Compare
          </Link>
          <Link href="/journal" className="hover:text-foreground">
            What we did
          </Link>
        </nav>
        <a
          href="https://github.com/Padraigobrien08/grpo-lab"
          // Below sm the nav needs the room; every journal entry links to GitHub anyway.
          className="ml-auto hidden text-sm text-muted-foreground hover:text-foreground sm:inline"
        >
          GitHub
        </a>
      </div>
    </header>
  );
}
