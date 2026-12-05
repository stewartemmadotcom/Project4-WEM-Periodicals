/*
 * Drawing the plots with Plotly
 * =============================
 * Python (site/wem.py) works out every point's x/y position with PCA. These
 * functions only draw them. Clicking a word searches it.
 */

// Shared look for every plot
const GRAY = "#9A9083";
const FONT = { family: "'Work Sans', system-ui, sans-serif", size: 13, color: "#2B2620" };
const PAPER = "#FFFDF8";   // the cards' background (style.css --card)
const GRID = "#EDE6DA";
const MUTED = "#6B6257";

// Axis settings: PCA directions have no meaning, so no numbers on the axes
function plainAxis(title, range) {
  return { title: { text: title, font: { size: 12, color: MUTED } }, range: range,
           showticklabels: false, zeroline: false, showgrid: true, gridcolor: GRID };
}

// Clicking a word: search it on the current page, keeping the other settings
function searchOnClick(div, switchToWordMode) {
  div.on("plotly_click", function (event) {
    const word = event.points[0].customdata;
    if (!word) return;
    const url = new URL(window.location.href);
    url.searchParams.set("word", word);
    if (switchToWordMode) {            // "Several words" / "Add and subtract" -> search the one clicked word
      url.searchParams.set("mode", "word");
      url.searchParams.delete("seeds");
      url.searchParams.delete("add");
      url.searchParams.delete("subtract");
    }
    window.location.href = url.toString();
  });
}

/*
 * One periodical's plot on the Neighbors page: the search word(s) in the
 * periodical's color, the neighbors in gray. xrange/yrange are the same for
 * every periodical, so the plots line up.
 */
function drawNeighborPlot(divId, data, color, xrange, yrange) {
  const query = [], neighbor = [];
  data.labels.forEach(function (label, i) {
    (data.kinds[i] === "query" ? query : neighbor).push(i);
  });
  const pick = function (list, field) { return list.map(function (i) { return data[field][i]; }); };

  const traces = [
    { // neighbors
      x: pick(neighbor, "x"), y: pick(neighbor, "y"), text: pick(neighbor, "labels"),
      customdata: pick(neighbor, "labels"),
      hovertext: neighbor.map(function (i) { return data.labels[i] + " — similarity " + data.scores[i].toFixed(3); }),
      mode: "markers+text", type: "scatter", textposition: "top center",
      marker: { size: 7, color: GRAY }, textfont: { size: 12, color: MUTED },
      hoverinfo: "text", name: "neighbors"
    },
    { // the word(s) searched for
      x: pick(query, "x"), y: pick(query, "y"), text: pick(query, "labels"),
      customdata: pick(query, "labels"),
      hovertext: pick(query, "labels").map(function (w) { return w + " — searched for"; }),
      mode: "markers+text", type: "scatter", textposition: "top center",
      marker: { size: 13, color: color }, textfont: { size: 15, color: color },
      hoverinfo: "text", name: "searched for"
    }
  ];

  const layout = {
    font: FONT, showlegend: false, hovermode: "closest",
    margin: { l: 40, r: 20, t: 10, b: 40 }, height: 420,
    xaxis: plainAxis("PC1", xrange), yaxis: plainAxis("PC2", yrange),
    plot_bgcolor: PAPER, paper_bgcolor: PAPER
  };

  Plotly.newPlot(divId, traces, layout, { responsive: true, displaylogo: false });
  searchOnClick(document.getElementById(divId), true);
}

/*
 * The Compare page's path plot (after script 04): the word in each periodical,
 * joined by arrows in date order, with neighbors in gray.
 */
function drawPathPlot(divId, path, periodicals) {
  const info = {};
  periodicals.forEach(function (p) { info[p.key] = p; });

  const traces = [{ // neighbors, as gray words
    x: path.neighbors.x, y: path.neighbors.y, text: path.neighbors.labels,
    customdata: path.neighbors.labels, mode: "text", type: "scatter",
    textfont: { size: 12, color: GRAY }, hoverinfo: "text", name: "neighbors"
  }];

  path.steps.forEach(function (step) { // the word in each periodical
    const p = info[step.key];
    traces.push({
      x: [step.x], y: [step.y], text: [path.word + " (" + p.name + ")"],
      customdata: [path.word], mode: "markers+text", type: "scatter",
      textposition: "top right", marker: { size: 13, color: p.color },
      textfont: { size: 15, color: p.color }, hoverinfo: "text", name: p.name
    });
  });

  // Arrows from each periodical to the next, in date order
  const arrows = path.steps.slice(1).map(function (step, i) {
    const prev = path.steps[i];
    return { x: step.x, y: step.y, ax: prev.x, ay: prev.y, xref: "x", yref: "y",
             axref: "x", ayref: "y", showarrow: true, arrowhead: 3, arrowsize: 1.2,
             arrowwidth: 2, arrowcolor: "#5A5148", text: "" };
  });

  const layout = {
    font: FONT, showlegend: false, hovermode: "closest", annotations: arrows,
    margin: { l: 20, r: 20, t: 10, b: 20 }, height: 620,
    xaxis: { visible: false }, yaxis: { visible: false },
    plot_bgcolor: PAPER, paper_bgcolor: PAPER
  };

  Plotly.newPlot(divId, traces, layout, { responsive: true, displaylogo: false });
  searchOnClick(document.getElementById(divId), false);
}

/*
 * The Axis page: one row per periodical along the same line. The words you
 * typed are labeled in the periodical's color; the automatic lists' words are
 * gray dots (hover to see them). Clicking a word opens its neighbors.
 */
// The axis title: "← A      score      B →", with the poles' labels.
// Pole A is drawn on the left and pole B on the right, as the boxes are laid out
// on the page. Scores still mean + toward A, so the x axis runs from + to −.
function poleTitle(labels, middle) {
  const escape = function (s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); };
  return "← " + escape(labels.a) + "            " + middle + "            " + escape(labels.b) + " →";
}

function drawAxisPlot(divId, data, periodicals, labels) {
  const present = periodicals.filter(function (p) { return data.toward_a[p.key]; });
  const traces = [];

  present.forEach(function (p) {
    const ends = data.toward_a[p.key].concat(data.toward_b[p.key]);
    traces.push({ // the automatic lists, gray
      x: ends.map(function (e) { return e[1]; }), y: ends.map(function () { return p.name; }),
      customdata: ends.map(function (e) { return [e[0], p.key]; }),
      hovertext: ends.map(function (e) { return e[0] + " " + e[1].toFixed(3); }),
      mode: "markers", type: "scatter", hoverinfo: "text",
      marker: { size: 7, color: GRAY, opacity: 0.6 }, name: "furthest words"
    });
    const placed = (data.placed[p.key] || []).filter(function (e) { return e[1] !== null; });
    traces.push({ // the words you typed, labeled
      x: placed.map(function (e) { return e[1]; }), y: placed.map(function () { return p.name; }),
      text: placed.map(function (e) { return e[0]; }),
      customdata: placed.map(function (e) { return [e[0], p.key]; }),
      hovertext: placed.map(function (e) { return e[0] + " " + e[1].toFixed(3); }),
      mode: "markers+text", type: "scatter", textposition: "top center", hoverinfo: "text",
      marker: { size: 12, color: p.color }, textfont: { size: 13, color: p.color }, name: p.name
    });
  });

  const layout = {
    font: FONT, showlegend: false, hovermode: "closest",
    margin: { l: 150, r: 30, t: 20, b: 50 }, height: 120 + 110 * present.length,
    xaxis: { title: { text: poleTitle(labels, "score"), font: { size: 12, color: MUTED } },
             autorange: "reversed",
             zeroline: true, zerolinecolor: "#B9AE9C", gridcolor: GRID },
    yaxis: { type: "category", categoryorder: "array",
             categoryarray: present.map(function (p) { return p.name; }).reverse(), gridcolor: GRID },
    plot_bgcolor: PAPER, paper_bgcolor: PAPER
  };
  Plotly.newPlot(divId, traces, layout, { responsive: true, displaylogo: false });

  document.getElementById(divId).on("plotly_click", function (event) {
    const [word, key] = event.points[0].customdata;
    const trainingWindow = new URL(window.location.href).searchParams.get("window") || "5";
    window.location.href = "/neighbors?word=" + encodeURIComponent(word) + "&periodical=" + key +
                           "&window=" + trainingWindow;
  });
}

// Axis page with a target word (script 05): one panel per periodical, the target's
// nearest neighbors placed by lean (across) and similarity to the target (up).
const NEAR_LABELS = 12;   // words labeled toward each end

function drawNearPlots(data, periodicals, target, labels) {
  periodicals.filter(function (p) { return data.near[p.key]; }).forEach(function (p) {
    const rows = data.near[p.key];                      // [word, closeness, score]
    const closeness = {};
    rows.forEach(function (r) { closeness[r[0]] = r[1]; });
    const labeled = data.near_a[p.key].slice(0, NEAR_LABELS).concat(data.near_b[p.key].slice(0, NEAR_LABELS));
    const isLabeled = new Set(labeled.map(function (e) { return e[0]; }));
    const others = rows.filter(function (r) { return !isLabeled.has(r[0]); });

    function hover(word, score) {
      return word + "<br>lean " + score.toFixed(3) + "<br>similarity to " + target + " " + closeness[word].toFixed(3);
    }
    const traces = [
      { // the rest of the neighbors, gray
        x: others.map(function (r) { return r[2]; }), y: others.map(function (r) { return r[1]; }),
        customdata: others.map(function (r) { return r[0]; }),
        hovertext: others.map(function (r) { return hover(r[0], r[2]); }),
        mode: "markers", type: "scatter", hoverinfo: "text",
        marker: { size: 7, color: GRAY, opacity: 0.5 }
      },
      { // the words leaning furthest each way, labeled
        x: labeled.map(function (e) { return e[1]; }), y: labeled.map(function (e) { return closeness[e[0]]; }),
        text: labeled.map(function (e) { return e[0]; }),
        customdata: labeled.map(function (e) { return e[0]; }),
        hovertext: labeled.map(function (e) { return hover(e[0], e[1]); }),
        mode: "markers+text", type: "scatter", textposition: "top center", hoverinfo: "text",
        marker: { size: 9, color: p.color }, textfont: { size: 12, color: p.color }
      }
    ];
    const layout = {
      font: FONT, showlegend: false, hovermode: "closest",
      margin: { l: 70, r: 30, t: 20, b: 55 }, height: 460,
      xaxis: { title: { text: poleTitle(labels, "lean"), font: { size: 12, color: MUTED } },
               autorange: "reversed",
               zeroline: true, zerolinecolor: "#B9AE9C", gridcolor: GRID },
      yaxis: { title: { text: "similarity to “" + target + "”", font: { size: 12, color: MUTED } },
               gridcolor: GRID },
      plot_bgcolor: PAPER, paper_bgcolor: PAPER
    };
    const divId = "near-plot-" + p.key;
    Plotly.newPlot(divId, traces, layout, { responsive: true, displaylogo: false });
    document.getElementById(divId).on("plotly_click", function (event) {
      const word = event.points[0].customdata;
      const trainingWindow = new URL(window.location.href).searchParams.get("window") || "5";
      window.location.href = "/neighbors?word=" + encodeURIComponent(word) + "&periodical=" + p.key +
                             "&window=" + trainingWindow;
    });
  });
}
