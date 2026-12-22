import { ensureRouteData, notFound } from "@bgub/fig-tanstack-router";
import { createFileRoute } from "@tanstack/solid-router";
import { article, docsHead, DocsPage, findPage } from "../docs";

function lookup(slug: string) {
  const page = findPage(slug);
  if (!page) throw notFound();
  return page;
}

export const Route = createFileRoute("/docs/$slug")({
  loader: ({ context, params }) => ensureRouteData(context, article, lookup(params.slug).file),
  head: ({ params }) => docsHead(lookup(params.slug)),
  component: Article,
});

function Article() {
  return <DocsPage page={lookup(Route.useParams().slug)} />;
}
