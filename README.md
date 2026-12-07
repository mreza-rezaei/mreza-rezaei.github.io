# Personal homepage

A static site for GitHub Pages: plain HTML, CSS, and JS, with no build step. It has light and dark mode, publication filters, and a phone layout.

```
index.html                 all page content (bio, news, publications, experience, ...)
assets/css/style.css       styles and theme colours (edit the variables at the top)
assets/js/main.js          dark mode, filters, mobile menu
assets/img/profile.webp    profile photo (replace with a headshot if you like)
assets/img/pubs/*.webp     publication thumbnails (about 720px wide works well)
.nojekyll                  tells GitHub Pages to serve files as-is
```

## Preview locally

Open `index.html` in a browser, or run:

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

## Publish on GitHub Pages

The site address comes from the repository name:

| Repository name | Site address |
|---|---|
| `MrRezaeiUofT.github.io` | https://mrrezaeiuoft.github.io |
| any other name, e.g. `homepage` | https://mrrezaeiuoft.github.io/homepage |

```bash
git init && git add . && git commit -m "Initial homepage"
gh repo create MrRezaeiUofT.github.io --public --source=. --push
gh api -X POST repos/MrRezaeiUofT/MrRezaeiUofT.github.io/pages -f "source[branch]=main" -f "source[path]=/"
```

(Or turn it on in the browser: repository **Settings → Pages → Deploy from a branch → `main` / root**.) The site goes live a minute or two later.

## Common edits

- **Add a paper:** copy an `<article class="pub">` block in `index.html`. Set `data-tags` to any of `agentic`, `posttrain`, `foundation`, which controls the filter buttons. Badge classes are `badge` (conference), `badge journal`, `badge review`, and `badge preprint`.
- **Add news:** add a `<tr>` at the top of the News table.
- **Add LinkedIn or X:** uncomment the example link in the `.socials` block.
- **Change the accent colour:** edit `--accent` in `assets/css/style.css` (light and dark).
