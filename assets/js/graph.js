// Post graph popup (layouts/single.html): this post in the centre, the posts it links to in a ring around it,
// and, in a series, the previous and next parts (marked with their own colour and a "← Part n" / "Part n →" line).
// Dots can be dragged and spring back. d3 (static/d3/) is fetched the first time the popup opens.
// Colours, dimming and theme switching are all CSS (main.css, "Post graph"), so nothing here redraws on toggle.
(function () {
  "use strict";
  var script = document.currentScript;
  var toggle = document.querySelector(".graph-toggle");
  var dialog = document.getElementById("post-graph");
  var dataEl = document.getElementById("graph-data");
  if (!toggle || !dialog || !dataEl || typeof dialog.showModal !== "function") return;
  var canvas = dialog.querySelector(".graph-canvas");
  var data = JSON.parse(dataEl.textContent);
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  var graph = null;      // set once drawn: { sim, layout }
  var loading = null;    // promise for d3

  toggle.hidden = false;

  toggle.addEventListener("click", function () {
    if (closing) {  // reopened mid-fade-out: cancel the close and fade back in
      clearTimeout(closing); closing = null;
      dialog.classList.remove("is-closing");
      return;
    }
    dialog.showModal();
    if (graph) { graph.layout(); return; }
    canvas.textContent = "Loading…";
    loadD3().then(function () {
      canvas.textContent = "";
      graph = draw();
    }, function () {
      loading = null;
      canvas.textContent = "Couldn't load the graph.";
    });
  });
  // Every way of dismissing (×, Escape, tapping outside) fades the card out first and only then closes it.
  // Fading out after close() would need CSS `overlay` support to stay on top while fading, which
  // Firefox doesn't have; this way works everywhere. FADE matches the transition in main.css.
  var FADE = 120, closing = null;
  function dismiss() {
    if (!dialog.open || closing) return;
    if (reduceMotion.matches) { dialog.close(); return; }
    dialog.classList.add("is-closing");
    closing = setTimeout(function () {
      closing = null;
      dialog.close();
      dialog.classList.remove("is-closing");
    }, FADE);
  }
  dialog.querySelector(".graph-close").addEventListener("click", dismiss);
  dialog.addEventListener("cancel", function (e) { e.preventDefault(); dismiss(); });  // Escape
  dialog.addEventListener("close", function () { if (graph) graph.sim.stop(); });

  // Tap or click outside the card closes it. Both the press and the release must land outside,
  // so a drag that starts on a dot and ends past the edge doesn't count.
  var pressedOutside = false;
  function outside(e) {
    var r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  }
  dialog.addEventListener("pointerdown", function (e) { pressedOutside = outside(e); });
  dialog.addEventListener("click", function (e) {
    if (pressedOutside && outside(e)) dismiss();
    pressedOutside = false;
  });

  function loadD3() {
    if (window.d3) return Promise.resolve();
    if (!loading) loading = new Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = script.dataset.d3;
      s.onload = resolve;
      s.onerror = reject;
      document.head.appendChild(s);
    });
    return loading;
  }

  // Up to three lines of about 22 characters, broken at spaces.
  function wrapTitle(title) {
    var lines = [], line = "";
    title.split(/\s+/).forEach(function (word) {
      if (line && (line + " " + word).length > 22) { lines.push(line); line = word; }
      else line = line ? line + " " + word : word;
    });
    if (line) lines.push(line);
    if (lines.length > 3) {
      lines = lines.slice(0, 3);
      lines[2] = lines[2].replace(/\s*\S*$/, "") + "…";
    }
    return lines;
  }

  function draw() {
    var d3 = window.d3;
    var LINE = 14;  // label line height, px
    var center = Object.assign({ center: true, r: 7 }, data.center);
    var nodes = [center].concat(data.links.map(function (d) { return Object.assign({ r: 5 }, d); }));
    var leaves = nodes.slice(1);
    // Spokes join the centre to each linked post; side links join linked posts that link to each other.
    // Only spokes are springs: side links are drawn but don't pull, so the ring stays even at rest.
    var spokes = leaves.map(function (d) { return { source: center, target: d, series: !!d.series }; });
    var sides = (data.edges || []).map(function (e) { return { source: leaves[e.a], target: leaves[e.b], side: true }; });
    var links = spokes.concat(sides);
    nodes.forEach(function (d) {
      d.lines = wrapTitle(d.title);
      if (d.series === "prev") d.lines.unshift("← Part " + d.part);
      if (d.series === "next") d.lines.unshift("Part " + d.part + " →");
      d.nbrs = new Set();
    });
    sides.forEach(function (l) { l.source.nbrs.add(l.target); l.target.nbrs.add(l.source); });

    // Ring order: walk each group of connected posts depth-first so linked posts sit next to each other
    // and their side links stay short instead of cutting across the centre. The previous part goes first and the
    // next part last, which puts them at the two ends of the ring's bottom (left and right of the centre with
    // nothing else on the ring), so the series reads left to right.
    var ring = [], placed = new Set();
    var nextPart = leaves.filter(function (d) { return d.series === "next"; })[0];
    if (nextPart) placed.add(nextPart);
    function visit(d) {
      if (placed.has(d)) return;
      placed.add(d); ring.push(d);
      leaves.forEach(function (n) { if (d.nbrs.has(n)) visit(n); });
    }
    leaves.forEach(visit);
    if (nextPart) ring.push(nextPart);

    var svg = d3.select(canvas).append("svg").attr("class", "graph-svg");
    var root = svg.append("g");
    var link = root.append("g").selectAll("line").data(links).join("line")
      .attr("class", function (l) {
        return "graph-link" + (l.side ? " graph-link--side" : "") + (l.series ? " graph-link--series" : "");
      });
    var node = root.append("g").selectAll("g").data(nodes).join(function (enter) {
      // Linked posts are real links; the centre is this page, so it isn't.
      return enter.append(function (d) {
        return document.createElementNS("http://www.w3.org/2000/svg", d.center ? "g" : "a");
      });
    })
      .attr("class", function (d) {
        return "graph-node" + (d.center ? " is-current" : "") + (d.group >= 0 ? " graph-g" + (d.group % 5) : "") +
          (d.series ? " is-series" : "");
      })
      .attr("href", function (d) { return d.center ? null : d.url; })
      .attr("aria-current", function (d) { return d.center ? "page" : null; });
    // An invisible box behind each label, so the gaps between words and lines are clickable too
    // (SVG text only catches the pointer on the glyphs themselves). Sized in tick().
    var hit = node.append("rect").attr("class", "graph-hit");
    node.append("circle").attr("r", function (d) { return d.r; });
    var label = node.append("text");
    label.selectAll("tspan").data(function (d) { return d.lines; }).join("tspan")
      .attr("x", 0).attr("dy", function (_, i) { return i ? LINE : 0; }).text(function (l) { return l; })
      .attr("class", function (_, i) { return i === 0 && this.parentNode.__data__.series ? "graph-part" : null; });

    // Springs: each dot is pulled towards its resting place on the ring, and the lines act as springs
    // to the centre, so dragging the centre tugs the ring along. The pull home is applied at full strength
    // rather than fading as the simulation cools (as d3's built-in forces do), so a released dot always
    // makes it all the way back: about half a second, overshooting by ~5% once. Tune with HOME and velocityDecay.
    var HOME = 0.08;
    function home() {
      nodes.forEach(function (d) { d.vx += (d.hx - d.x) * HOME; d.vy += (d.hy - d.y) * HOME; });
    }
    var sim = d3.forceSimulation(nodes)
      .velocityDecay(0.3)
      .force("home", home)
      .force("link", d3.forceLink(spokes).distance(function (l) { return l.len || 1; }).strength(0.2))
      .force("collide", d3.forceCollide(16))
      .on("tick", tick)
      .stop();

    var bounds = { w: 0, h: 0 };
    function clamp(v, lim) { return Math.max(-lim, Math.min(lim, v)); }

    node.call(d3.drag()
      .on("start", function (e, d) {
        if (!e.active) sim.alphaTarget(0.25).restart();
        d.fx = d.x; d.fy = d.y;
        svg.classed("is-dragging", true);
      })
      .on("drag", function (e, d) {
        d.fx = clamp(e.x, bounds.w / 2 - 10);
        d.fy = clamp(e.y, bounds.h / 2 - 10);
      })
      .on("end", function (e, d) {
        if (!e.active) sim.alphaTarget(0);
        d.fx = d.fy = null;
        svg.classed("is-dragging", false);
      }));

    // Hovering or focusing a linked post dims everything except it, the centre, the posts it's
    // side-linked to, and the lines between them.
    function highlight(d) {
      var on = d && !d.center;
      svg.classed("is-focused", on);
      node.classed("is-hi", function (n) { return on && (n === d || n.center || d.nbrs.has(n)); });
      link.classed("is-hi", function (l) { return on && (l.source === d || l.target === d); });
    }
    node.on("pointerenter focus", function (_, d) { highlight(d); })
        .on("pointerleave blur", function () { highlight(null); });

    function tick() {
      link.attr("x1", function (l) { return l.source.x; }).attr("y1", function (l) { return l.source.y; })
          .attr("x2", function (l) { return l.target.x; }).attr("y2", function (l) { return l.target.y; });
      node.attr("transform", function (d) { return "translate(" + d.x + "," + d.y + ")"; });
      // Labels go below a dot, except for dots above the centre, whose labels go above
      // so they don't sit on the line to the centre. Only touch the DOM when a label flips sides.
      label.each(function (d, i) {
        var above = !d.center && d.y < center.y - 1;
        if (above === d.above) return;
        d.above = above;
        this.setAttribute("y", above ? -(d.r + 7) - (d.lines.length - 1) * LINE : d.r + 13);
        var b = this.getBBox(), pad = 4;
        hit.nodes()[i].setAttribute("x", b.x - pad);
        hit.nodes()[i].setAttribute("y", Math.min(b.y, -d.r) - pad);
        hit.nodes()[i].setAttribute("width", b.width + 2 * pad);
        hit.nodes()[i].setAttribute("height", Math.max(b.y + b.height, d.r) - Math.min(b.y, -d.r) + 2 * pad);
      });
    }

    // Resting places: evenly round a ring, rotated so no dot sits straight below the centre (where the centre's
    // own label is). Past 8 posts, every other one moves to an inner ring so the labels have room.
    function layout() {
      var w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) return;
      bounds = { w: w, h: h };
      svg.attr("viewBox", [-w / 2, -h / 2, w, h]);
      var R = Math.max(60, Math.min(w / 2 - 80, h / 2 - 55));
      var n = leaves.length;
      center.hx = center.hy = 0;
      ring.forEach(function (d, i) {
        var a = Math.PI / 2 + (i + 0.5) * 2 * Math.PI / n;
        var r = n > 8 && i % 2 ? R * 0.6 : R;
        d.hx = r * Math.cos(a); d.hy = r * Math.sin(a);
      });
      spokes.forEach(function (l) { l.len = Math.hypot(l.target.hx, l.target.hy); });
      nodes.forEach(function (d) { d.x = d.hx; d.y = d.hy; d.vx = d.vy = 0; });
      sim.force("link").distance(function (l) { return l.len; });
      tick();
      // If the labels still don't fit (very long titles, tiny screens), zoom out just enough to show everything.
      var b = root.node().getBBox(), pad = 12;
      var halfW = Math.max(w / 2, -b.x + pad, b.x + b.width + pad);
      var halfH = Math.max(h / 2, -b.y + pad, b.y + b.height + pad);
      var k = Math.max(halfW / (w / 2), halfH / (h / 2));
      svg.attr("viewBox", [-k * w / 2, -k * h / 2, k * w, k * h]);
      bounds = { w: k * w, h: k * h };
    }

    layout();
    // A small settle as the popup first opens: the ring starts a little tight and eases out.
    if (!reduceMotion.matches) {
      leaves.forEach(function (d) { d.x *= 0.85; d.y *= 0.85; });
      tick();
      sim.alpha(0.6).restart();
    }
    var lastW = canvas.clientWidth, lastH = canvas.clientHeight;
    new ResizeObserver(function () {
      if (canvas.clientWidth === lastW && canvas.clientHeight === lastH) return;
      lastW = canvas.clientWidth; lastH = canvas.clientHeight;
      layout();
    }).observe(canvas);
    return { sim: sim, layout: layout };
  }
})();
