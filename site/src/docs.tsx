import { dataResource, readData } from "@bgub/fig";
import { on } from "@bgub/fig-dom";
import { Link, useRouter } from "@bgub/fig-tanstack-router";
import styles from "./docs.css?url";
import pages from "./generated/pages.json";
import { pageMeta } from "./meta";

type Page = (typeof pages)[number];

const GROUPS = [...new Set(pages.map((page) => page.group))];

export const findPage = (slug: string) => pages.find((page) => page.slug === slug);

export const article = dataResource<[string], string>({
  key: (file) => ["docs", file],
  load: async (file) => (await import(`./generated/docs/${file}.json`)).default,
});

export function docsHead(page: Page) {
  return {
    meta: pageMeta(page.path, `${page.title} · Pokka docs`, page.summary),
    links: [
      { rel: "stylesheet", href: styles, precedence: "page" },
      { rel: "alternate", type: "text/markdown", href: page.path + ".md" },
    ],
  };
}

function PageLink({ page }: { page: Page }) {
  return page.slug ? (
    <Link to="/docs/$slug" params={{ slug: page.slug }}>
      {page.nav}
    </Link>
  ) : (
    <Link to="/docs" activeOptions={{ exact: true }}>
      {page.nav}
    </Link>
  );
}

function PageList() {
  return (
    <nav class="docs-nav" aria-label="Documentation">
      {GROUPS.map((group) => (
        <section key={group}>
          <h2>{group}</h2>
          {pages
            .filter((page) => page.group === group)
            .map((page) => (
              <PageLink key={page.file} page={page} />
            ))}
        </section>
      ))}
    </nav>
  );
}

let audio: HTMLAudioElement | undefined;

function stop() {
  audio?.pause();
  audio = undefined;
  document.querySelector("[data-play][aria-pressed=true]")?.setAttribute("aria-pressed", "false");
}

function play(button: HTMLElement) {
  const wasPlaying = button.getAttribute("aria-pressed") === "true";
  stop();
  if (wasPlaying) return;
  const clip = new Audio(button.dataset.play);
  audio = clip;
  button.setAttribute("aria-pressed", "true");
  const done = () => {
    if (audio === clip) stop();
  };
  clip.addEventListener("ended", done);
  clip.play().catch(done);
}

async function copy(button: HTMLElement) {
  const code = button.closest(".code")?.querySelector("code");
  if (!code) return;
  try {
    await navigator.clipboard.writeText(code.textContent ?? "");
    button.textContent = "Copied";
  } catch {
    getSelection()?.selectAllChildren(code);
    button.textContent = "Selected";
  }
  setTimeout(() => (button.textContent = "Copy"), 1600);
}

// Stable, so Fig only runs it when the article mounts and unmounts.
function stopOnLeave(_el: HTMLElement, signal: AbortSignal): undefined {
  signal.addEventListener("abort", stop);
}

export function DocsPage({ page }: { page: Page }) {
  const html = readData(article, page.file);
  const router = useRouter();
  const index = pages.indexOf(page);
  const previous = pages[index - 1];
  const next = pages[index + 1];
  const headings = page.headings.filter((heading) => heading.level === 2);

  function onClick(event: MouseEvent) {
    if (!(event.target instanceof Element)) return;
    const button = event.target.closest<HTMLElement>("[data-play], [data-copy]");
    if (button) {
      if (button.dataset.play) play(button);
      else void copy(button);
      return;
    }
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const href = event.target.closest("a")?.getAttribute("href");
    if (!href?.startsWith("/")) return;
    event.preventDefault();
    void router.navigate({ href });
  }

  return (
    <div class="wrap docs">
      <aside class="docs-side">
        <PageList />
      </aside>
      <details class="docs-menu" key={page.file + "-menu"}>
        <summary>
          {page.nav}
          <svg viewBox="0 0 20 20" aria-hidden="true">
            <path d="M5 8l5 5 5-5" />
          </svg>
        </summary>
        <PageList />
      </details>
      <main key={page.file} bind={stopOnLeave}>
        <h1>{page.title}</h1>
        <article unsafeHTML={html} mix={on("click", onClick)} />
        <div class="docs-end">
          {previous && (
            <div>
              <small>Previous</small>
              <PageLink page={previous} />
            </div>
          )}
          {next && (
            <div class="docs-next">
              <small>Next</small>
              <PageLink page={next} />
            </div>
          )}
        </div>
      </main>
      <aside class="docs-toc">
        <nav aria-label="On this page">
          <h2>On this page</h2>
          {headings.map((heading) => (
            <a key={heading.id} href={"#" + heading.id}>
              {heading.text}
            </a>
          ))}
        </nav>
        <a class="docs-raw" href={page.path + ".md"}>
          View as Markdown
        </a>
      </aside>
    </div>
  );
}
