// Shared header tabs of the two formal pages: `/formal/` (the Lean dependency graph) and
// `/status/` (what is proved, measured, argued or assumed; docs/formal_site_design.md §8).

export type NavPage = 'graph' | 'status';

/** `Graph | Status` tabs. The current page is a span, the other a link. */
export function navTabs(current: NavPage): HTMLElement {
  const nav = document.createElement('nav');
  nav.className = 'nav-tabs';
  nav.setAttribute('aria-label', 'Formal pages');
  const base = import.meta.env.BASE_URL;
  const tabs: [NavPage, string, string][] = [
    ['graph', 'Graph', `${base}formal/`],
    ['status', 'Status', `${base}status/`],
  ];
  for (const [id, label, href] of tabs) {
    const el = document.createElement(id === current ? 'span' : 'a');
    el.className = `nav-tab${id === current ? ' current' : ''}`;
    el.textContent = label;
    if (id === current) el.setAttribute('aria-current', 'page');
    else (el as HTMLAnchorElement).href = href;
    nav.append(el);
  }
  return nav;
}

/** Link to the graph page focused on a declaration (full name or unique suffix). */
export function graphHref(decl: string): string {
  return `${import.meta.env.BASE_URL}formal/#decl=${encodeURIComponent(decl)}`;
}

/** Link to a claim of the status page. */
export function statusHref(claim: string): string {
  return `${import.meta.env.BASE_URL}status/#${encodeURIComponent(claim)}`;
}
