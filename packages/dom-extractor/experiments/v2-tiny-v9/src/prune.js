// Skip only complete auxiliary sections. Preserve every JSON-LD script
// outside those sections. Give malformed input back to the ordinary parser.
export function trimPage(s) {
  const re =
    /<(?:!--|(\/?)(script|style|svg|nav|footer|noscript|form|aside)\b(?:[^>"'<]|"[^"]*"|'[^']*')*>)/gi;
  let out = "",
    pos = 0,
    tag = "",
    level = 0,
    begin = 0;
  for (let m; (m = re.exec(s)); ) {
    const t = m[2]?.toLowerCase();
    if (!t || t === "script" || t === "style") {
      if (m[1]) continue;
      const end = t ? "</" + t + ">" : "-->",
        j = s.indexOf(end, re.lastIndex);
      if (j < 0) return s;
      re.lastIndex = j + end.length;
      if (!tag && (!t || !/ld\+json/i.test(m[0]))) {
        out += s.slice(pos, m.index);
        pos = re.lastIndex;
      }
      continue;
    }
    if (!tag) {
      if (m[1] || m[0].endsWith("/>")) continue;
      tag = t;
      level = 1;
      begin = m.index;
      out += s.slice(pos, m.index);
    } else if (t === tag) {
      if (!m[1]) level++;
      else if (!--level) {
        // Some server-rendered sites wrap the entire document in a single form.
        const section = s.slice(begin, re.lastIndex);
        if (
          /<(?:article|main)\b/i.test(section) ||
          (t === "form" && section.length > 12000) ||
          (t === "footer" && /author|byline|ld\+json/i.test(section))
        )
          out += section;
        else out += " ";
        tag = "";
        pos = re.lastIndex;
      }
    }
  }
  return tag ? s : out + s.slice(pos);
}
