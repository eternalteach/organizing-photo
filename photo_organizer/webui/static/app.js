"use strict";
// 사진정리 main screen. Talks only to the local server that served this page (same token path).
(() => {
  const BASE = "/" + location.pathname.split("/")[1] + "/";
  const $ = (s, el = document) => el.querySelector(s);
  const el = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids) if (k !== null && k !== undefined) e.append(k);
    return e;
  };
  const fmt = (n) => Number(n || 0).toLocaleString("ko-KR");

  async function api(name, args = {}) {
    const r = await fetch(BASE + "api/" + name, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "오류");
    return data;
  }

  // ------------------------------------------------------------------ state
  const S = {
    ids: [], groups: [], chips: [], sort: "taken_desc",
    sel: new Set(), anchor: -1, cur: -1,
    size: localStorage.getItem("size") || "m", rev: -1, init: null, loadMs: 0,
    layout: null, rendered: new Map(), viewerAt: -1,
  };
  const SIZES = { s: 120, m: 170, l: 250 };
  const GAP = 6, HEAD = 56;

  // ------------------------------------------------------------------ menu
  const NAV = [
    { key: "photos", label: "사진", d: "M4 5h16v14H4z M8 9.5a1.5 1.5 0 1 0 0.01 0 M20 16l-5-5-9 8" },
    { key: "people", label: "인물", d: "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8z M4 21a8 8 0 0 1 16 0" },
    { key: "trips", label: "여행·지도", d: "M12 21s7-6.2 7-11a7 7 0 0 0-14 0c0 4.8 7 11 7 11z M12 12a2 2 0 1 0 0-4 2 2 0 0 0 0 4z" },
    { key: "objects", label: "음식·사물", d: "M5 3v8a3 3 0 0 0 6 0V3 M8 3v18 M17 3c-2 2-2 6 0 8v10" },
    { key: "organize", label: "정리하기", d: "M3 7h6l2 2h10v10H3z M12 14h6 M15 11l3 3-3 3" },
    { key: "trash", label: "삭제함", d: "M4 7h16 M9 7V4h6v3 M6 7l1 13h10l1-13" },
    { key: "settings", label: "설정", d: "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-2.9 1.2V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-2.9-1.2l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1A1.7 1.7 0 0 0 3 15.1H3a2 2 0 1 1 0-4h.1A1.7 1.7 0 0 0 4.6 9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1A1.7 1.7 0 0 0 9.4 5V5a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 2.9 1.2l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0 1.2 2.9H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" },
  ];
  const SOON = {
    people: "인물", trips: "여행·지도", objects: "음식·사물", organize: "정리하기", trash: "삭제함", settings: "설정",
  };

  function svgIcon(d) {
    const ns = "http://www.w3.org/2000/svg";
    const s = document.createElementNS(ns, "svg");
    s.setAttribute("width", "20"); s.setAttribute("height", "20"); s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("fill", "none"); s.setAttribute("stroke", "currentColor"); s.setAttribute("stroke-width", "1.8");
    s.setAttribute("stroke-linecap", "round"); s.setAttribute("stroke-linejoin", "round"); s.setAttribute("aria-hidden", "true");
    const p = document.createElementNS(ns, "path"); p.setAttribute("d", d); s.append(p);
    return s;
  }

  function drawNav() {
    const c = S.init ? S.init.counts : {};
    const counts = {
      photos: fmt(c.all), people: c.faces_to_name ? `이름 붙일 얼굴 ${fmt(c.faces_to_name)}` : (c.people ? fmt(c.people) + "명" : ""),
      trips: c.trips ? fmt(c.trips) : "", objects: c.suggestions ? `제안 ${fmt(c.suggestions)}` : "",
      organize: "", trash: c.trash ? fmt(c.trash) : "", settings: "",
    };
    const box = $("#nav-items");
    box.replaceChildren(...NAV.map((n) => el("button", {
      class: "nav-item" + (n.key === "photos" ? " on" : ""), "aria-current": n.key === "photos" ? "page" : null,
      onclick: () => (n.key === "photos" ? goTop() : soon(n.key)),
    }, svgIcon(n.d), el("span", { class: "label", text: n.label }), el("span", { class: "count", text: counts[n.key] }))));
  }

  function goTop() { $("#scroller").scrollTop = 0; }

  function soon(key) {
    const name = SOON[key];
    modal((box, close) => {
      box.append(
        el("h2", { text: `${name} 화면은 새로 만드는 중이에요` }),
        el("p", { text: "지금은 사진 화면만 새 화면이에요. 이 화면은 지금까지 쓰던 화면에서 열 수 있어요. 예전 화면을 열면 이 창은 닫혀요." }),
        el("div", { class: "row" },
          el("button", { class: "ghost", text: "닫기", onclick: close }),
          el("button", { class: "primary", text: "예전 화면에서 열기", onclick: () => { close(); api("open_classic", { where: key }); } })),
      );
    });
  }

  // ------------------------------------------------------------------ modal and toast
  function modal(fill) {
    const m = $("#modal"), box = $(".modal-box", m);
    box.replaceChildren();
    const close = () => { m.hidden = true; document.removeEventListener("keydown", esc, true); };
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
    document.addEventListener("keydown", esc, true);
    fill(box, close);
    m.hidden = false;
    const focus = box.querySelector(".primary, .danger-btn, input, button");
    if (focus) focus.focus();
    m.onclick = (e) => { if (e.target === m) close(); };
  }

  let toastTimer = 0;
  function toast(text, action, onAction) {
    const t = $("#toast");
    t.replaceChildren(el("span", { text }));
    if (action) t.append(el("button", { text: action, onclick: () => { t.hidden = true; onAction(); } }));
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 5000);
  }

  // ------------------------------------------------------------------ search
  let hintList = [], hintAt = -1, hintTimer = 0;
  const KIND = { person: "사람", tag: "태그", date: "날짜", trip: "여행", folder: "폴더", text: "글자", location: "위치" };

  function drawChips() {
    $("#chips").replaceChildren(...S.chips.map((c, i) => el("span", { class: "chip" },
      el("b", { text: KIND[c.kind] + " " }), document.createTextNode(c.label || c.value),
      el("button", { class: "x", "aria-label": `${c.label || c.value} 조건 빼기`, text: "✕", onclick: () => { S.chips.splice(i, 1); drawChips(); load(); } }))));
    $("#q").placeholder = S.chips.length ? "조건 더하기" : "사람, 태그, 여행, 날짜로 찾기";
  }

  function addChip(h) {
    if (!S.chips.some((c) => c.kind === h.kind && c.value === h.value)) S.chips.push({ kind: h.kind, value: h.value, label: h.label });
    $("#q").value = "";
    hideHints();
    drawChips();
    load();
  }

  function hideHints() { $("#hints").hidden = true; hintAt = -1; }

  async function showHints() {
    const text = $("#q").value;
    hintList = await api("hints", { text });
    hintAt = text.trim() && hintList.length ? 0 : -1;
    const box = $("#hints");
    if (!hintList.length || document.activeElement !== $("#q")) { hideHints(); return; }
    box.replaceChildren(...hintList.map((h, i) => el("button", {
      class: "opt" + (i === hintAt ? " active" : ""), role: "option",
      onmousedown: (e) => { e.preventDefault(); addChip(h); },
    }, el("span", { text: h.label }), el("small", { text: h.sub }))));
    box.hidden = false;
  }

  function searchKeys(e) {
    const box = $("#hints");
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (box.hidden) return;
      e.preventDefault();
      hintAt = (hintAt + (e.key === "ArrowDown" ? 1 : -1) + hintList.length) % hintList.length;
      [...box.children].forEach((c, i) => c.classList.toggle("active", i === hintAt));
    } else if (e.key === "Enter") {
      e.preventDefault();
      const v = $("#q").value.trim();
      if (hintAt >= 0 && hintList[hintAt]) addChip(hintList[hintAt]);
      else if (v) {
        const exact = hintList.find((h) => h.label === v && h.kind !== "text");
        addChip(exact || { kind: /^(19|20)\d{2}(-\d{1,2}(-\d{1,2})?)?$/.test(v) ? "date" : "text", value: v, label: v });
      }
    } else if (e.key === "Backspace" && !$("#q").value && S.chips.length) {
      S.chips.pop(); drawChips(); load();
    } else if (e.key === "Escape") {
      if (!box.hidden) hideHints(); else { $("#q").blur(); $("#scroller").focus(); }
    }
  }

  // ------------------------------------------------------------------ the photo list
  async function load(keepScroll = false) {
    const t0 = performance.now();
    const res = await api("photos", { chips: S.chips, sort: S.sort });
    S.ids = res.ids; S.groups = res.groups; S.rev = res.rev;
    const keep = new Set(S.ids);
    for (const id of [...S.sel]) if (!keep.has(id)) S.sel.delete(id);
    S.loadMs = Math.round(performance.now() - t0);
    window.__perf = Object.assign(window.__perf || {}, { loadMs: S.loadMs, serverMs: res.ms, count: S.ids.length });
    if (!keepScroll) $("#scroller").scrollTop = 0;
    layout(true);
    drawSummary();
    selectionChanged();
  }

  function drawSummary() {
    const n = S.ids.length;
    const total = S.init ? S.init.counts.all : n;
    let t = S.chips.length ? `${fmt(n)}장 찾았어요` : `사진 ${fmt(total)}장`;
    if (S.groups.length) t += ` · 묶음 ${fmt(S.groups.length)}개`;
    $("#summary").textContent = n || S.chips.length ? t : "";
  }

  function layout(force = false) {
    const sc = $("#scroller");
    const width = sc.clientWidth - 40;
    const target = SIZES[S.size];
    const cols = Math.max(2, Math.floor((width + GAP) / (target + GAP)));
    const tile = (width - GAP * (cols - 1)) / cols;
    if (!force && S.layout && S.layout.width === width && S.layout.cols === cols) return;
    const rows = []; // {top, h, kind:'h'|'r', g, start, end}
    let y = 0;
    S.groups.forEach((g, gi) => {
      rows.push({ top: y, h: HEAD, kind: "h", g: gi });
      y += HEAD;
      for (let i = 0; i < g.count; i += cols) {
        rows.push({ top: y, h: tile + GAP, kind: "r", g: gi, start: g.start + i, end: g.start + Math.min(i + cols, g.count) });
        y += tile + GAP;
      }
    });
    S.layout = { width, cols, tile, rows, height: y + 90 };
    $("#canvas").style.height = S.layout.height + "px";
    for (const node of S.rendered.values()) node.remove();
    S.rendered.clear();
    const empty = $("#empty");
    empty.hidden = S.ids.length > 0;
    if (!S.ids.length) drawEmpty();
    render();
  }

  function drawEmpty() {
    const box = $("#empty");
    const roots = S.init ? S.init.roots : [];
    if (!roots.length) {
      box.replaceChildren(el("div", { class: "dropzone" },
        el("h1", { text: "사진 폴더를 넣으면 나머지는 알아서 해요" }),
        el("p", { text: "탐색기에서 사진 폴더를 이 창에 끌어 놓거나, 아래 버튼으로 고르세요.\n사진은 옮기거나 바꾸지 않고 읽기만 해요." }),
        el("button", { class: "primary", text: "폴더 고르기", onclick: addFolder })));
      $("p", box).style.whiteSpace = "pre-line";
    } else if (S.chips.length) {
      box.replaceChildren(el("div", { class: "dropzone" },
        el("h1", { text: "조건에 맞는 사진이 없어요" }),
        el("p", { text: "위 검색 칸의 조건을 ✕로 빼 보세요." })));
    } else {
      box.replaceChildren(el("div", { class: "dropzone" },
        el("h1", { text: "사진을 찾고 있어요" }),
        el("p", { text: "넣은 폴더에서 사진을 찾는 대로 여기에 보여 드려요." })));
    }
  }

  function firstRow(y) {
    const rows = S.layout.rows;
    let lo = 0, hi = rows.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (rows[mid].top <= y) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  let renderQueued = false;
  function queueRender() {
    if (!renderQueued) { renderQueued = true; requestAnimationFrame(() => { renderQueued = false; render(); }); }
  }

  function render() {
    if (!S.layout) return;
    const t0 = performance.now();
    const sc = $("#scroller");
    const top = sc.scrollTop - 400, bottom = sc.scrollTop + sc.clientHeight + 600;
    const rows = S.layout.rows;
    const want = new Set();
    if (rows.length) {
      for (let r = firstRow(Math.max(0, top)); r < rows.length && rows[r].top < bottom; r++) {
        const row = rows[r];
        if (row.kind === "h") {
          const key = "h" + row.g;
          want.add(key);
          if (!S.rendered.has(key)) S.rendered.set(key, drawHead(row));
        } else {
          for (let i = row.start; i < row.end; i++) {
            const key = "t" + i;
            want.add(key);
            if (!S.rendered.has(key)) S.rendered.set(key, drawTile(i, row));
          }
        }
      }
    }
    const canvas = $("#canvas");
    const frag = document.createDocumentFragment();
    for (const [key, node] of S.rendered) {
      if (!want.has(key)) {
        // a picture still on its way is cancelled, so the ones now on screen come first
        const im = node.querySelector && node.querySelector("img:not(.ld)");
        if (im && im.getAttribute("src")) im.removeAttribute("src");
        node.remove(); S.rendered.delete(key);
      } else if (!node.isConnected) frag.append(node);
    }
    canvas.append(frag);
    const perf = window.__perf || (window.__perf = {});
    const ms = performance.now() - t0;
    perf.renders = (perf.renders || 0) + 1;
    perf.renderMax = Math.max(perf.renderMax || 0, ms);
    perf.renderTotal = (perf.renderTotal || 0) + ms;
    perf.nodes = S.rendered.size;
  }

  function drawHead(row) {
    const g = S.groups[row.g];
    const pick = el("button", { class: "pick link", text: "이 묶음 모두 고르기", onclick: () => {
      for (let i = g.start; i < g.start + g.count; i++) S.sel.add(S.ids[i]);
      S.anchor = g.start; selectionChanged();
    } });
    const h = el("div", { class: "ghead" }, el("span", { class: "t", text: g.title }),
      el("span", { class: "s", text: `${g.sub ? g.sub + " · " : ""}${fmt(g.count)}장` }), pick);
    h.style.top = row.top + "px";
    h.style.height = HEAD + "px";
    return h;
  }

  function drawTile(i, row) {
    const L = S.layout, col = i - row.start;
    const id = S.ids[i];
    const img = el("img", { alt: "", draggable: "false", decoding: "async" });
    img.onload = () => img.classList.add("ld");
    // ask for the picture only if the tile is still on screen a moment later, so a fast scroll
    // past thousands of photos doesn't queue thousands of thumbnails
    setTimeout(() => { if (img.isConnected) img.src = BASE + "t/" + id; }, 70);
    const ck = el("button", { class: "ck", "aria-label": "고르기", tabindex: "-1", text: "✓" });
    const t = el("div", { class: "tile" + (S.sel.has(id) ? " sel" : "") + (i === S.cur ? " cur" : ""), "data-i": i }, img, ck);
    t.style.cssText = `top:${row.top}px;left:${col * (L.tile + GAP)}px;width:${L.tile}px;height:${L.tile}px`;
    return t;
  }

  function refreshTiles() {
    for (const [key, node] of S.rendered) {
      if (key[0] !== "t") continue;
      const i = +key.slice(1);
      node.classList.toggle("sel", S.sel.has(S.ids[i]));
      node.classList.toggle("cur", i === S.cur);
    }
    $("#app").classList.toggle("sel-mode", S.sel.size > 0);
  }

  // ------------------------------------------------------------------ selection
  function onTileClick(e) {
    const t = e.target.closest(".tile");
    if (!t) return;
    const i = +t.dataset.i, id = S.ids[i];
    const toggle = e.ctrlKey || e.metaKey || e.target.classList.contains("ck") || (S.sel.size > 1 && !e.shiftKey && false);
    if (e.shiftKey && S.anchor >= 0) {
      const [a, b] = [Math.min(S.anchor, i), Math.max(S.anchor, i)];
      if (!(e.ctrlKey || e.metaKey)) S.sel.clear();
      for (let k = a; k <= b; k++) S.sel.add(S.ids[k]);
    } else if (toggle) {
      if (S.sel.has(id)) S.sel.delete(id); else S.sel.add(id);
      S.anchor = i;
    } else {
      S.sel.clear(); S.sel.add(id); S.anchor = i;
    }
    S.cur = i;
    selectionChanged();
  }

  let panelFor = "";
  function selectionChanged() {
    refreshTiles();
    const n = S.sel.size;
    $("#actions").hidden = n === 0;
    $("#sel-count").textContent = `${fmt(n)}장 골랐어요`;
    const key = [...S.sel].slice(0, 50).join(",") + "|" + n;
    if (key !== panelFor) { panelFor = key; drawPanel(); }
  }

  // ------------------------------------------------------------------ info panel
  async function drawPanel() {
    const p = $("#panel");
    const ids = [...S.sel];
    if (!ids.length) { drawOverview(); return; }
    const want = panelFor;
    if (ids.length === 1) {
      const info = await api("info", { id: ids[0] });
      if (want !== panelFor) return;
      if (info.missing) { drawOverview(); return; }
      const img = el("img", { class: "pv", alt: info.filename, src: BASE + "t/" + info.id });
      const sub = [info.trip, info.camera, info.width && info.height ? `${info.width}×${info.height}` : "", sizeText(info.size)].filter(Boolean).join(" · ");
      p.replaceChildren(...[img,
        el("div", {}, el("div", { class: "p-title", text: info.when }), el("div", { class: "p-sub", text: sub })),
        el("div", { class: "p-sub", text: info.filename + "\n" + info.folder, style: "white-space:pre-line" }),
        info.persons.length ? el("div", { class: "p-h", text: "나온 사람" }) : null,
        info.persons.length ? el("div", { class: "tags" }, ...info.persons.map((n) => el("span", { class: "person", text: n }))) : null,
        el("div", { class: "p-h", text: "태그" }),
        tagBox([info.id], info.tags.map((t) => ({ name: t, count: 1 })), 1, info.suggestions),
        el("div", { class: "panel-actions" },
          el("button", { class: "ghost", text: "크게 보기", onclick: () => openViewer(S.ids.indexOf(info.id)) }),
          el("button", { class: "ghost", text: "탐색기에서 보기", onclick: () => api("reveal", { id: info.id }) }))].filter(Boolean));
    } else {
      const info = await api("info_many", { ids });
      if (want !== panelFor) return;
      p.replaceChildren(
        el("div", {}, el("div", { class: "p-title", text: `${fmt(ids.length)}장 골랐어요` }),
          el("div", { class: "p-sub", text: "태그를 넣으면 고른 사진 모두에 달려요." })),
        el("div", { class: "p-h", text: "태그" }),
        tagBox(ids, info.tags, ids.length, []));
    }
  }

  // nothing picked: ways to narrow the list, so the panel is never an empty box
  function drawOverview() {
    const p = $("#panel");
    const I = S.init || { roots: [], trips: [], tags: [] };
    const filter = (kind, value, label) => el("button", { class: "tag add", text: label, onclick: () => addChip({ kind, value: String(value), label }) });
    const kids = [el("div", {}, el("div", { class: "p-title", text: "모아 보기" }),
      el("div", { class: "p-sub", text: "누르면 그 사진만 보여요. 사진을 누르면 여기에 정보와 태그가 보여요." }))];
    if (I.roots.length) {
      kids.push(el("div", { class: "p-h", text: "폴더" }), el("div", { class: "tags" },
        ...I.roots.map((r) => filter("folder", r.id, (r.path.split(/[\\/]/).filter(Boolean).pop() || r.path) + ` ${fmt(r.count)}`))));
    }
    if (I.trips.length) {
      kids.push(el("div", { class: "p-h", text: "여행" }), el("div", { class: "tags" },
        ...I.trips.map((t) => filter("trip", t.key, `${t.title} ${fmt(t.count)}`))));
    }
    if (I.tags.length) {
      kids.push(el("div", { class: "p-h", text: "태그" }), el("div", { class: "tags" },
        ...I.tags.map((t) => filter("tag", t.name, `${t.name} ${fmt(t.count)}`))));
    }
    if (I.persons && I.persons.length) {
      kids.push(el("div", { class: "p-h", text: "사람" }), el("div", { class: "tags" },
        ...I.persons.slice(0, 12).map((t) => filter("person", t.name, `${t.name} ${fmt(t.count)}`))));
    }
    p.replaceChildren(...kids);
  }

  function sizeText(n) {
    if (!n) return "";
    return n >= 1048576 ? (n / 1048576).toFixed(1) + "MB" : Math.round(n / 1024) + "KB";
  }

  function tagBox(ids, tags, total, suggestions) {
    const wrap = el("div", { style: "display:flex;flex-direction:column;gap:10px" });
    const chips = el("div", { class: "tags" });
    for (const t of tags) {
      const label = total > 1 && t.count < total ? `${t.name} (${t.count}/${total})` : t.name;
      chips.append(el("span", { class: "tag" }, document.createTextNode(label),
        el("button", { class: "x", "aria-label": `${t.name} 태그 빼기`, text: "✕", onclick: async () => {
          await api("remove_tags", { ids, names: [t.name] }); panelFor = ""; selectionChanged();
        } })));
    }
    for (const s of suggestions || []) {
      chips.append(el("span", { class: "tag sug", title: "음식·사물 분석이 제안한 이름이에요" }, document.createTextNode("제안: " + s.name),
        el("button", { class: "x yes", "aria-label": `${s.name} 맞아요`, text: "✓", onclick: async () => {
          await api("answer_suggestion", { id: ids[0], label_id: s.id, yes: true }); panelFor = ""; selectionChanged();
        } }),
        el("button", { class: "x", "aria-label": `${s.name} 아니에요`, text: "✕", onclick: async () => {
          await api("answer_suggestion", { id: ids[0], label_id: s.id, yes: false }); panelFor = ""; selectionChanged();
        } })));
    }
    if (!tags.length && !(suggestions || []).length) chips.append(el("span", { class: "p-sub", text: "아직 없어요" }));
    const input = el("input", { id: "tag-input", placeholder: "태그 더하기 (Enter, 쉼표로 여러 개)", "aria-label": "태그 더하기" });
    const drop = el("div", { class: "dropdown", hidden: true });
    const box = el("div", { class: "tag-input" }, input, drop);
    const add = async (names) => {
      names = names.map((s) => s.trim()).filter(Boolean);
      if (!names.length) return;
      await api("add_tags", { ids, names }); panelFor = ""; selectionChanged();
      setTimeout(() => { const i = $("#tag-input"); if (i) i.focus(); }, 60);
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); add(input.value.split(",")); }
      if (e.key === "Escape") { input.blur(); $("#scroller").focus(); }
      e.stopPropagation();
    });
    input.addEventListener("input", async () => {
      const names = await api("tag_names", { text: input.value });
      const typed = input.value.trim();
      const list = names.filter((n) => n !== typed);
      drop.replaceChildren(...list.map((n) => el("button", { class: "opt", text: n, onmousedown: (e) => { e.preventDefault(); add([n]); } })));
      drop.hidden = !typed || !list.length;
    });
    input.addEventListener("blur", () => { drop.hidden = true; });
    const recent = el("div", { class: "tags" });
    api("recent_tags").then((names) => {
      const have = new Set(tags.filter((t) => t.count === total).map((t) => t.name.toLowerCase()));
      const rest = names.filter((n) => !have.has(n.toLowerCase())).slice(0, 6);
      if (rest.length) recent.replaceChildren(el("span", { class: "p-sub", text: "최근" }),
        ...rest.map((n) => el("button", { class: "tag add", text: "+ " + n, onclick: () => add([n]) })));
    });
    wrap.append(chips, box, recent);
    return wrap;
  }

  // ------------------------------------------------------------------ actions
  function selectedInOrder() {
    if (S.sel.size === 0) return [];
    return S.ids.filter((id) => S.sel.has(id));
  }

  async function doAction(act) {
    const ids = selectedInOrder();
    if (act === "clear") { S.sel.clear(); selectionChanged(); return; }
    if (!ids.length) return;
    if (act === "tag") { const i = $("#tag-input"); if (i) i.focus(); }
    else if (act === "view") openViewer(S.ids.indexOf(ids[0]));
    else if (act === "reveal") api("reveal", { id: ids[0] });
    else if (act === "organize") soon("organize");
    else if (act === "delete") askDelete(ids);
  }

  function askDelete(ids, after) {
    const go = (noMore) => runDelete(ids, noMore, after);
    if (!S.init.confirm_delete) { go(false); return; }
    modal((box, close) => {
      const what = ids.length === 1 ? "이 사진을" : `사진 ${fmt(ids.length)}장을`;
      const cb = el("input", { type: "checkbox", id: "nomore" });
      box.append(
        el("h2", { text: `${what} 삭제함으로 옮길까요?` }),
        el("p", { text: "지우지 않고 아래 폴더로 옮겨 둬요. 태그와 인물 정보도 그대로 남고, 삭제함에서 원래 자리로 되돌릴 수 있어요." }),
        el("div", { class: "path", text: S.init.trash_folder }),
        el("label", {}, cb, document.createTextNode("다음부터 묻지 않기")),
        el("div", { class: "row" },
          el("button", { class: "ghost", text: "취소", onclick: close }),
          el("button", { class: "danger-btn", text: "삭제함으로 옮기기", onclick: () => { close(); go(cb.checked); } })));
    });
  }

  async function runDelete(ids, noMore, after) {
    toast(`삭제함으로 옮기는 중… ${fmt(ids.length)}장`);
    const res = await api("delete", { ids, no_more_asking: noMore });
    if (!res.ok) { toast(res.error || "옮기지 못했어요."); return; }
    if (noMore) S.init.confirm_delete = false;
    const moved = new Set(res.moved);
    for (const id of moved) S.sel.delete(id);
    const msg = res.problem_count ? `${fmt(moved.size)}장 옮겼어요. ${fmt(res.problem_count)}장은 못 옮겼어요(원본 그대로).` : `삭제함으로 ${fmt(moved.size)}장 옮겼어요`;
    toast(msg, "삭제함 보기", () => soon("trash"));
    S.init = await api("init"); drawNav();
    await load(true);
    if (after) after(moved);
  }

  async function addFolder() {
    const res = await api("add_folder");
    if (res.ok) { toast(`폴더를 넣었어요. 사진을 찾는 중이에요.`); S.init = await api("init"); drawNav(); load(); }
  }

  // ------------------------------------------------------------------ viewer
  function openViewer(i) {
    if (i < 0 || i >= S.ids.length) return;
    S.viewerAt = i;
    $("#viewer").hidden = false;
    showViewer();
  }
  function closeViewer() { $("#viewer").hidden = true; S.viewerAt = -1; $("#scroller").focus(); }
  async function showViewer() {
    const i = S.viewerAt, id = S.ids[i];
    const img = $("#viewer-img");
    img.src = BASE + "t/" + id;
    const full = new Image();
    full.onload = () => { if (S.viewerAt === i) img.src = full.src; };
    full.src = BASE + "p/" + id;
    $("#viewer-text").textContent = `${fmt(i + 1)} / ${fmt(S.ids.length)}`;
    const info = await api("info", { id });
    if (S.viewerAt === i) $("#viewer-text").textContent = `${fmt(i + 1)} / ${fmt(S.ids.length)}   ${info.when}   ${info.filename}   (← → 넘기기 · Del 삭제함으로 · Esc 닫기)`;
    S.cur = i; S.sel.clear(); S.sel.add(id); S.anchor = i; selectionChanged();
  }
  function viewerGo(d) {
    const n = S.viewerAt + d;
    if (n >= 0 && n < S.ids.length) { S.viewerAt = n; showViewer(); }
  }
  function viewerDelete() {
    const i = S.viewerAt, id = S.ids[i];
    askDelete([id], (moved) => {
      if (!moved.has(id)) return;
      if (!S.ids.length) { closeViewer(); return; }
      S.viewerAt = Math.min(i, S.ids.length - 1);
      showViewer();
    });
  }

  // ------------------------------------------------------------------ keys
  function keys(e) {
    if (!$("#modal").hidden) return;
    const typing = e.target.matches("input, textarea, select");
    if (!$("#viewer").hidden) {
      if (e.key === "ArrowRight") viewerGo(1);
      else if (e.key === "ArrowLeft") viewerGo(-1);
      else if (e.key === "Escape") closeViewer();
      else if (e.key === "Delete") viewerDelete();
      else return;
      e.preventDefault();
      return;
    }
    if (typing) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") {
      e.preventDefault(); S.ids.forEach((id) => S.sel.add(id)); selectionChanged();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {
      e.preventDefault(); $("#q").focus();
    } else if (e.key === "Delete" && S.sel.size) {
      e.preventDefault(); askDelete(selectedInOrder());
    } else if (e.key === "Escape" && S.sel.size) {
      S.sel.clear(); selectionChanged();
    } else if (e.key === "Enter" && S.cur >= 0) {
      openViewer(S.cur);
    } else if (e.key.toLowerCase() === "t" && S.sel.size) {
      e.preventDefault(); const i = $("#tag-input"); if (i) i.focus();
    } else if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key) && S.ids.length) {
      e.preventDefault();
      const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -S.layout.cols, ArrowDown: S.layout.cols }[e.key];
      const i = Math.min(Math.max((S.cur < 0 ? 0 : S.cur + step), 0), S.ids.length - 1);
      if (e.shiftKey && S.anchor >= 0) {
        S.sel.clear();
        for (let k = Math.min(S.anchor, i); k <= Math.max(S.anchor, i); k++) S.sel.add(S.ids[k]);
      } else { S.sel.clear(); S.sel.add(S.ids[i]); S.anchor = i; }
      S.cur = i; selectionChanged(); scrollToIndex(i);
    }
  }

  function scrollToIndex(i) {
    const row = S.layout.rows.find((r) => r.kind === "r" && i >= r.start && i < r.end);
    if (!row) return;
    const sc = $("#scroller");
    if (row.top < sc.scrollTop) sc.scrollTop = row.top - HEAD;
    else if (row.top + row.h > sc.scrollTop + sc.clientHeight) sc.scrollTop = row.top + row.h - sc.clientHeight;
  }

  // ------------------------------------------------------------------ background work
  async function poll() {
    try {
      const st = await api("status");
      const busy = st.busy.length > 0;
      $("#task").hidden = !st.task && !busy;
      $("#task-text").textContent = st.task || "";
      $("#task-bar").style.width = st.progress != null ? Math.round(st.progress * 100) + "%" : (busy ? "15%" : "100%");
      $("#task-stop").hidden = !st.busy.includes("scan");
      if (st.rev !== S.rev) {
        S.init = await api("init"); drawNav();
        await load(true);
      }
    } catch (e) { /* the window is closing */ }
    setTimeout(poll, busyPoll ? 700 : 1500);
  }
  let busyPoll = false;

  // ------------------------------------------------------------------ start
  async function start() {
    S.init = await api("init");
    drawNav();
    document.querySelectorAll(".seg button").forEach((b) => {
      b.classList.toggle("on", b.dataset.size === S.size);
      b.setAttribute("aria-checked", b.dataset.size === S.size ? "true" : "false");
      b.setAttribute("role", "radio");
      b.onclick = () => {
        S.size = b.dataset.size; localStorage.setItem("size", S.size);
        document.querySelectorAll(".seg button").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b ? "true" : "false"); });
        layout(true);
      };
    });
    $("#sort").onchange = () => { S.sort = $("#sort").value; load(); };
    $("#add-folder").onclick = addFolder;
    $("#classic").onclick = () => api("open_classic", { where: "" });
    $("#task-stop").onclick = () => api("stop");
    const q = $("#q");
    q.addEventListener("keydown", searchKeys);
    q.addEventListener("input", () => { clearTimeout(hintTimer); hintAt = -1; hintTimer = setTimeout(showHints, 120); });
    q.addEventListener("focus", () => { hintTimer = setTimeout(showHints, 50); });
    q.addEventListener("blur", () => setTimeout(hideHints, 150));
    $("#search").addEventListener("click", () => q.focus());
    const sc = $("#scroller");
    sc.addEventListener("scroll", queueRender, { passive: true });
    $("#canvas").addEventListener("click", onTileClick);
    $("#canvas").addEventListener("dblclick", (e) => { const t = e.target.closest(".tile"); if (t) openViewer(+t.dataset.i); });
    $("#actions").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) doAction(b.dataset.act); });
    $(".v-close").onclick = closeViewer;
    $(".v-prev").onclick = () => viewerGo(-1);
    $(".v-next").onclick = () => viewerGo(1);
    $("#viewer-del").onclick = viewerDelete;
    document.addEventListener("keydown", keys);
    new ResizeObserver(() => layout()).observe(sc);
    // dropping folders: the desktop window hands the real paths to the program; here we only show where to drop
    let dragDepth = 0;
    document.addEventListener("dragenter", (e) => { e.preventDefault(); dragDepth++; $("#drop").hidden = false; });
    document.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $("#drop").hidden = true; });
    document.addEventListener("dragover", (e) => e.preventDefault());
    document.addEventListener("drop", (e) => { e.preventDefault(); dragDepth = 0; $("#drop").hidden = true; });
    await load();
    poll();
    sc.focus();
  }

  window.__app = { S, load, layout, render, api };
  start();
})();
