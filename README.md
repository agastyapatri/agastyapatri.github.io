agastyapatri.github.io redirects to agastyapatri.com, a personal site and blog built with [Hugo](https://gohugo.io) and a small custom theme. 



## Building

Needs Node 22 (`.nvmrc`) and Hugo extended.

- `npm ci` once, then `npm run dev` for a local server (pass Hugo flags after `--`, e.g. `npm run dev -- -D` for drafts).
- `npm run build` for a production build into `public/`. Cloudflare Pages uses this as its build command.

Fenced ```` ```tikz ```` blocks in posts are rendered to SVG by `scripts/tikz.mjs` (node-tikzjax) before Hugo runs, stored in the generated
`data/tikz.json`, and inlined by `layouts/_markup/render-codeblock-tikz.html`, which documents the block's options.
