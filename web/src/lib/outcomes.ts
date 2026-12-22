/** How a problem moved between the base model and a trained run, and the grid that shows it. */

export type Outcome = "kept" | "fixed" | "broke" | "wrong";

/** In display order. Colours are the .home variables in globals.css. */
export const OUTCOMES: { key: Outcome; label: string; fill: string; ink: string }[] = [
  { key: "kept", label: "right both times", fill: "var(--kept)", ink: "var(--ink)" },
  { key: "fixed", label: "fixed", fill: "var(--accent)", ink: "var(--accent)" },
  { key: "broke", label: "broken", fill: "var(--broke)", ink: "var(--broke-ink)" },
  { key: "wrong", label: "still wrong", fill: "var(--wrong)", ink: "var(--ink)" },
];

export function outcome(base: boolean, trained: boolean): Outcome {
  if (base) return trained ? "kept" : "broke";
  return trained ? "fixed" : "wrong";
}

export const GRID_COLS = 44; // 44 x 30 holds 1,319 with one cell spare; suits half the page width

/** Grid positions fill column by column, in cells of 10 x 10 SVG units. */
export const cellAt = (pos: number, rows: number) => ({
  x: Math.floor(pos / rows) * 10,
  y: (pos % rows) * 10,
});

/** One path for many cells, so the grid is a handful of elements rather than 1,319. */
export function cellPath(positions: number[], rows: number): string {
  return positions
    .map((pos) => {
      const { x, y } = cellAt(pos, rows);
      return `M${x + 1} ${y + 1}h8v8h-8z`;
    })
    .join("");
}
