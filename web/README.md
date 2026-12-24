# Site

The results pages and run views, as a static Next.js site. How the data gets here, how to run it and
how to deploy it: [docs/dashboard.md](../docs/dashboard.md).

```bash
uv run export-static   # from the repo root: snapshot runs/ into web/public/data
cd web && pnpm dev     # http://localhost:3000
pnpm lint && pnpm build
```
