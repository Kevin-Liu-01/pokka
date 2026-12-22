import { ensureRouteData } from "@bgub/fig-tanstack-router";
import { createFileRoute } from "@tanstack/solid-router";
import { article, docsHead, DocsPage, findPage } from "../docs";

const page = findPage("")!;

export const Route = createFileRoute("/docs/")({
  loader: ({ context }) => ensureRouteData(context, article, page.file),
  head: () => docsHead(page),
  component: () => <DocsPage page={page} />,
});
