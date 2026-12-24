import type { Metadata } from "next";
import { Suspense } from "react";

import { RunSkeleton } from "@/components/states";

import { RunDetailView } from "./run-detail";

export const metadata: Metadata = {
  title: "Run details",
  description: "One training run: its config, metric curves and logged samples.",
};

// The run id is a query param (/run?id=...), not a dynamic segment, so this one static page
// serves every run: from the live API in development and from the snapshot when deployed.
export default function RunPage() {
  return (
    <main className="mx-auto flex w-full max-w-6xl 2xl:max-w-[88rem] flex-1 flex-col gap-6 px-4 py-8">
      <Suspense fallback={<RunSkeleton />}>
        <RunDetailView />
      </Suspense>
    </main>
  );
}
