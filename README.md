# chrishoangle.github.io

Personal site of Christopher Le. Built with [Astro](https://astro.build) and Tailwind CSS, deployed to GitHub Pages by GitHub Actions on every push to `main`.

## Run it locally

```bash
npm install
npm run dev        # http://localhost:4321
```

## Where things live

| What | File |
| --- | --- |
| Homepage | `src/pages/index.astro` |
| Case studies (one Markdown file each) | `src/content/projects/*.md` |
| Jobs, education, skills | `src/data/experience.ts` |
| Name, links, headshot | `src/data/site.ts` |
| Life page: UCLA communities | `src/data/community.ts` |
| Life page: travel globe places | `src/data/travel.ts` |
| Life page: music | `src/data/music.ts` |
| Resume PDF | `public/Christopher_Le_Resume.pdf` |
| Colors and fonts | `src/styles/global.css` |

To add a project, copy any file in `src/content/projects/`, change the frontmatter, and set `featured: true` to show it on the homepage.
