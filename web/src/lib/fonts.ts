import { Source_Serif_4 } from "next/font/google";

/** The editorial serif, for the front page and the journal. Pages opt in with `serif.variable`. */
export const serif = Source_Serif_4({
  subsets: ["latin"],
  variable: "--font-serif",
  display: "swap",
});
