import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const projects = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/projects' }),
  schema: z.object({
    title: z.string(),
    subtitle: z.string(),
    order: z.number(),
    featured: z.boolean().default(false),
    context: z.string(),
    status: z.string(),
    dates: z.string(),
    summary: z.string(),
    stack: z.array(z.string()),
    metrics: z.array(z.object({ value: z.string(), label: z.string() })).default([]),
    repo: z.string().optional(),
    site: z.string().optional(),
    note: z.string().optional(),
  }),
});

export const collections = { projects };
