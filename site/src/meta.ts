const SITE = "https://pokka.bgub.dev";

/** Title, description and link preview tags for a page. */
export function pageMeta(path: string, title: string, description: string) {
  return [
    { title },
    { name: "description", content: description },
    { property: "og:type", content: "website" },
    { property: "og:site_name", content: "Pokka" },
    { property: "og:url", content: SITE + path },
    { property: "og:title", content: title },
    { property: "og:description", content: description },
    { property: "og:image", content: `${SITE}/og.jpg` },
    { property: "og:image:width", content: "1200" },
    { property: "og:image:height", content: "675" },
    { property: "og:image:alt", content: "Pokka: on-device speech in 25 languages" },
    { name: "twitter:card", content: "summary_large_image" },
  ];
}
