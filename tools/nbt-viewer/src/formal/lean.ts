// A small Lean 4 highlighter for the code views. It is a tokenizer, not a parser:
// comments, strings, numbers, keywords, a few notation symbols, and identifiers. An
// identifier that names a declaration of this project becomes a link (data-decl).

const KEYWORDS = new Set([
  'theorem', 'lemma', 'def', 'abbrev', 'structure', 'inductive', 'class', 'instance', 'where',
  'deriving', 'namespace', 'section', 'end', 'open', 'variable', 'universe', 'private',
  'protected', 'noncomputable', 'partial', 'unsafe', 'mutual', 'example', 'axiom', 'opaque',
  'import', 'set_option', 'attribute', 'local', 'scoped', 'macro', 'syntax', 'notation',
  'fun', 'let', 'have', 'show', 'from', 'by', 'at', 'with', 'match', 'if', 'then', 'else',
  'do', 'return', 'for', 'in', 'calc', 'termination_by', 'decreasing_by', 'Type', 'Prop', 'Sort',
  // common tactics
  'intro', 'intros', 'exact', 'apply', 'refine', 'rw', 'rewrite', 'simp', 'simp_all', 'simpa',
  'cases', 'rcases', 'obtain', 'induction', 'constructor', 'omega', 'decide', 'rfl', 'unfold',
  'exists', 'use', 'left', 'right', 'contradiction', 'exfalso', 'subst', 'split', 'specialize',
  'generalize', 'revert', 'clear', 'assumption', 'trivial', 'funext', 'ext', 'congr', 'norm_num',
  'by_cases', 'by_contra', 'next', 'case', 'all_goals', 'any_goals', 'first', 'repeat', 'try',
  'exact?', 'nofun', 'nomatch', 'injection', 'change', 'conv', 'refine\'', 'show_term',
]);
const DANGER = new Set(['sorry', 'native_decide', 'admit']);
const SYMBOLS = /^(∀|∃|→|←|↔|∧|∨|¬|⟨|⟩|≠|≤|≥|×|∘|▸|·|λ|⊢|:=|=>|<;>|\|)/;

function esc(s: string): string {
  return s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!));
}

export type Resolver = (ident: string) => number | undefined;

/** Highlighted HTML for `code` (already a plain string; output is escaped). */
export function highlightLean(code: string, resolve: Resolver): string {
  let out = '';
  let i = 0;
  const n = code.length;
  let blockDepth = 0;
  while (i < n) {
    const rest = code.slice(i, i + 3);
    if (blockDepth > 0 || rest.startsWith('/-')) {
      // Block comment (nested), possibly a docstring.
      let j = i;
      let depth = blockDepth;
      if (depth === 0) { depth = 1; j = i + 2; }
      while (j < n && depth > 0) {
        if (code.startsWith('/-', j)) { depth++; j += 2; } else if (code.startsWith('-/', j)) { depth--; j += 2; } else j++;
      }
      blockDepth = depth;
      out += `<span class="tk-cm">${esc(code.slice(i, j))}</span>`;
      i = j;
      continue;
    }
    if (rest.startsWith('--')) {
      const j = code.indexOf('\n', i);
      const e = j < 0 ? n : j;
      out += `<span class="tk-cm">${esc(code.slice(i, e))}</span>`;
      i = e;
      continue;
    }
    const c = code[i];
    if (c === '"') {
      let j = i + 1;
      while (j < n && code[j] !== '"') j += code[j] === '\\' ? 2 : 1;
      out += `<span class="tk-str">${esc(code.slice(i, j + 1))}</span>`;
      i = j + 1;
      continue;
    }
    const num = /^\d+(\.\d+)?/.exec(code.slice(i, i + 24));
    if (num && !/[\w.]/.test(code[i - 1] ?? '')) {
      out += `<span class="tk-num">${num[0]}</span>`;
      i += num[0].length;
      continue;
    }
    const id = /^@?[A-Za-z_α-ωΑ-Ωℓ][\w'!?.₀-₉α-ωΑ-Ωℓ]*/u.exec(code.slice(i, i + 160));
    if (id) {
      let word = id[0];
      // `h.1`, trailing dots: keep the dot out of the identifier.
      while (word.endsWith('.')) word = word.slice(0, -1);
      const bare = word.replace(/^@/, '');
      if (DANGER.has(bare)) out += `<span class="tk-bad">${esc(word)}</span>`;
      else if (KEYWORDS.has(bare)) out += `<span class="tk-kw">${esc(word)}</span>`;
      else {
        const ref = resolve(bare);
        out += ref !== undefined
          ? `<span class="tk-ref" data-decl="${ref}">${esc(word)}</span>`
          : /^[A-Z]/.test(bare) ? `<span class="tk-ty">${esc(word)}</span>` : esc(word);
      }
      i += word.length;
      continue;
    }
    const sym = SYMBOLS.exec(code.slice(i, i + 3));
    if (sym) {
      out += `<span class="tk-sym">${esc(sym[0])}</span>`;
      i += sym[0].length;
      continue;
    }
    out += esc(c);
    i++;
  }
  return out;
}
