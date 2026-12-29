import { storefront } from "./art.js";
import { demos, controls, ratingText } from "./catalogs.js";
import { poster } from "./posters.js";

const $ = (s) => document.querySelector(s);
const main = $("main");
const paths = {
  arrow: "M4 12h16m-7-7 7 7-7 7",
  back: "M20 12H4m7-7-7 7 7 7",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6",
  refresh: "M21 10A9 9 0 0 0 5 6L3 9m0-6v6h6m-6 5a9 9 0 0 0 16 4l2-3m0 6v-6h-6",
  down: "m6 9 6 6 6-6",
  database: "M3 6a9 3.5 0 1 0 18 0A9 3.5 0 1 0 3 6v12a9 3.5 0 0 0 18 0V6M3 12a9 3.5 0 0 0 18 0",
  check: "m4 12 5 5L20 6",
  history: "M4 11a8.5 8.5 0 1 1 1 6M4 5v6h6m2-4v6l4 2",
};
const icon = (name) => `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"
  stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
const esc = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const scoreText = (score) => (score > 0 ? "+" + score : String(score).replace("-", "−"));
let route = 0;
let observer, timer, feedbackTimer, noticeTimer;
$("#help").onclick = () => $("#about").showModal();

async function api(app, path, data) {
  const res = await fetch(
    `/api/${app}/${path}`,
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  const result = await res.json();
  if (!res.ok) {
    if (res.status === 401 && path !== "login") location.hash = "/" + app + "/login";
    throw new Error(
      typeof result.detail === "string" ? result.detail : "Check your entries and try again.",
    );
  }
  return result;
}

function showError(error) {
  $("#notice").textContent = error.message;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("#notice").textContent = ""), 4500);
}

function go(path) {
  if (location.hash === "#" + path) render();
  else location.hash = path;
}

function header(app, user) {
  $("#crumb").innerHTML = app ? `<span>/</span><a href="#/${app}">${demos[app].title}</a>` : "";
  $("#account").innerHTML = user
    ? `<details><summary><b>${esc(user[0].toUpperCase())}</b>
      <span>${esc(user)}</span> ${icon("down")}</summary>
      <div><strong>${esc(user)}</strong><a href="#/${app}/preferences">Preferences</a>
      <a href="#/">Switch simulation</a><button id="logout">Sign out</button></div></details>`
    : "";
  if (user)
    $("#logout").onclick = () =>
      api(app, "logout", {})
        .then(() => go("/" + app))
        .catch(showError);
}

document.addEventListener("click", (e) => {
  if (!e.target.closest("#account") && $("#account details")) $("#account details").open = false;
});

async function landing() {
  const response = await fetch("/api/catalogs");
  if (!response.ok) throw new Error("Couldn’t load the simulations. Try again.");
  const available = await response.json();
  const links = await Promise.all(
    Object.entries(demos)
      .filter(([slug]) => Object.hasOwn(available, slug))
      .map(async ([app, demo]) => {
        const { count, name } = await api(app, "session");
        return `<a class="tile ${app}" href="#/${app}">
      <div class="art">${demo.cover}</div>
      <div class="tile-body">
        <div class="source">${icon("database")} ${demo.source} <i></i> ${count.toLocaleString("en-US")} ${demo.unit}</div>
        <h2>${demo.title}</h2><p>${demo.copy}</p>
        <span class="cta">${name ? "Continue as " + esc(name) : "Start simulation"} ${icon("arrow")}</span>
      </div></a>`;
      }),
  );
  return `<section class="landing"><h1>Choose a simulation</h1>
    <p>Step into a sample app and see how Tiny Rec learns your taste.</p>
    <div class="tiles">${links.join("")}</div></section>`;
}

function auth(app, login) {
  const demo = demos[app];
  main.innerHTML = `<section class="narrow">
    <a href="#/" class="back">${icon("back")} All simulations</a>
    <div class="panel"><div class="art">${demo.cover}</div>
    <form id="auth">
      <h1>${login ? "Welcome back" : "Create an account"}</h1>
      <p>${login ? "Return to your " + demo.title + " profile." : "Use a made-up name and password for this local demo."}</p>
      <label>Display name<input name="name" autocomplete="username" maxlength="32" required></label>
      <label>Password<input name="password" type="password" autocomplete="${login ? "current" : "new"}-password"
        minlength="6" maxlength="128" placeholder="At least 6 characters" required></label>
      <button class="primary">${login ? "Sign in" : "Create account"} ${icon("arrow")}</button>
      <small>${
        login
          ? `New here? <a href="#/${app}">Create an account</a>`
          : `Already have an account? <a href="#/${app}/login">Sign in</a>`
      }</small>
    </form></div></section>`;
  $("#auth").onsubmit = async (e) => {
    e.preventDefault();
    const form = e.currentTarget;
    form.querySelector("button").disabled = true;
    try {
      await api(app, login ? "login" : "signup", Object.fromEntries(new FormData(form)));
      go("/" + app);
    } catch (err) {
      form.querySelector("button").disabled = false;
      showError(err);
    }
  };
}

function onboard(app, session) {
  const editing = session.choices.length > 0;
  const choices = new Set(session.choices);
  const groups = Object.entries(session.questions).map(([question, values]) => {
    const chips = values.map(
      (v) => `<button type="button" value="${esc(v)}" class="chip"
      aria-pressed="${choices.has(v)}">${icon("check")}${esc(v)}</button>`,
    );
    return `<fieldset><legend>${esc(question)}</legend>
      <div class="chips">${chips.join("")}</div></fieldset>`;
  });
  main.innerHTML = `<section class="prefs">
    <h1>${editing ? "Your preferences" : "What interests you?"}</h1>
    <p>Pick one or more favorites to shape your recommendations. You can change them anytime.</p>
    <form>${groups.join("")}
      <div class="bar"><button class="primary">${editing ? "Save changes" : "Show my picks"} ${icon("arrow")}</button>
      <span aria-live="polite"></span>${editing ? `<a href="#/${app}">Cancel</a>` : ""}</div>
    </form></section>`;
  const update = () => {
    $(".bar .primary").disabled = !choices.size;
    $(".bar span").textContent = choices.size + " selected";
  };
  update();
  for (const chip of main.querySelectorAll(".chip")) {
    chip.onclick = () => {
      if (!choices.delete(chip.value)) choices.add(chip.value);
      chip.setAttribute("aria-pressed", choices.has(chip.value));
      update();
    };
  }
  $(".prefs form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await api(app, "preferences", { choices: [...choices] });
      go("/" + app);
    } catch (err) {
      showError(err);
    }
  };
}

function image(app, item) {
  if (app === "restaurants") return storefront(Number(item.id));
  const filename = app === "recipes" ? item.id + ".webp" : item.photo;
  if (!filename) return poster(app, item.id);
  return `<img src="/photos/${encodeURIComponent(filename)}" loading="lazy" alt="">`;
}
main.addEventListener(
  "error",
  (e) => {
    if (e.target.matches("img")) {
      const slug = document.body.className;
      e.target.outerHTML = demos[slug].cover + '<span class="badge missing">Image unavailable</span>';
    }
  },
  true,
);

function signal(app, item, action, extra) {
  return api(app, "event", { id: item.id, token: item.token, action, ...extra });
}

function learningPanel(app, stats) {
  const positive = {
    recipes: "4 or 5 stars",
    restaurants: "2 · Great",
    movies: "3½ stars or more",
  }[app] ?? demos[app].ratings[1];
  const phase = stats.active
    ? `VW model ${stats.active} active`
    : stats.trained
      ? "Model ready for review"
      : "Collecting feedback";
  const counts = [
    ["Displayed", stats.displayed],
    ["Pending", stats.pending],
    ["Eligible", stats.labeled],
    ["Positive", stats.positive],
  ];
  return `<section class="learning" aria-label="Recommendation learning">
    <div><strong>Your feedback</strong><span>${phase}</span></div>
    <ul>${counts.map(([label, count]) => `<li><b>${count}</b> ${label}</li>`).join("")}</ul>
    <p>A new rating of <strong>${esc(positive)}</strong> counts as positive if it’s still in place
    five minutes after the pick first appears. Earlier likes and incomplete windows are excluded.</p>
  </section>`;
}

function watchFeedback(app, active, pending) {
  // Refresh just the counts, without disturbing the reader's scroll or search.
  feedbackTimer = setTimeout(async () => {
    if (document.hidden) return watchFeedback(app, active, pending);
    try {
      const { learning } = await api(app, "history");
      if (route !== active) return;
      $(".learning").outerHTML = learningPanel(app, learning);
      // One final refresh lets the host finish checking the last window.
      if (pending || learning.pending) watchFeedback(app, active, learning.pending);
    } catch (err) {
      if (route === active) showError(err);
    }
  }, 30000);
}

function listing(app, items, query, activity, total, learning) {
  const demo = demos[app];
  const title = activity ? "Your activity" : query ? "Search results" : "For you";
  const label = activity
    ? "Recently opened"
    : query
      ? total > items.length
        ? `Top ${items.length} of ${total.toLocaleString()} matches`
        : `${items.length} ${items.length === 1 ? "match" : "matches"}`
      : "";
  const href = activity ? "history" : query ? "search/" + encodeURIComponent(query) : "";
  const cards = items
    .map(
      (item, i) => `<a class="card" data-index="${i}" href="#/${app}/item/${item.token}/${href}">
    <div class="art">${image(app, item)}${query ? `<span class="badge">Match ${scoreText(item.score)}</span>` : ""}</div>
    <div class="meta"><span>${esc(item.labels[0])} · ${esc(item.meta)}</span>
      ${item.rating != null ? `<span class="stars">★ <b>${item.rating}</b> / ${app === "restaurants" ? 2 : 5}</span>` : ""}</div>
    <h3>${esc(item.name)}</h3>${item.location || item.subtitle ? `<p>${esc(item.location || item.subtitle)}</p>` : ""}
    ${!activity && item.via ? `<span class="via">Via ${esc(item.via)}</span>` : ""}
    ${activity ? `<small>${new Date(item.opened * 1000).toLocaleDateString()} · ${ratingText(app, item.value)}</small>` : ""}
  </a>`,
    )
    .join("");
  main.innerHTML = `<section class="listing">
    <div class="tools"><a href="#/${app}" class="${!activity ? "active" : ""}">Discover</a>
      <a href="#/${app}/history" class="${activity ? "active" : ""}">${icon("history")} Activity</a>
      <form role="search"><input aria-label="Search ${demo.unit}" type="search" maxlength="100" value="${esc(query)}" placeholder="${demo.placeholder}">
        <button aria-label="Search">${icon("search")}</button></form>
    </div>
    <div class="heading"><h1>${title}</h1>
      ${label ? `<span>${label}</span>` : `<button id="fresh">${icon("refresh")} New picks</button>`}
    </div>
    ${activity && learning ? learningPanel(app, learning) : ""}
    ${query ? `<a class="back" href="#/${app}">${icon("back")} Back to your picks</a>` : ""}
    ${
      cards
        ? `<div class="grid">${cards}</div>`
        : `<div class="empty">
      <h2>${activity ? "Nothing here yet" : query ? "No matches this time" : "No picks left"}</h2>
      <p>${activity ? "Items you open will appear here." : query ? "Try a different word or one of these searches." : "Find items in search or Activity to change a low rating."}</p>
      <div class="chips">${demo.suggestions.map((q) => `<a class="chip" href="#/${app}/search/${encodeURIComponent(q)}">${q}</a>`).join("")}</div></div>`
    }
    <p class="footnote">${demo.note}</p></section>`;
  if ($("#fresh")) $("#fresh").onclick = render;
  $("main form").onsubmit = (e) => {
    e.preventDefault();
    const q = $("main input").value.trim();
    // Don't leave the preceding query's recommendations actionable in flight.
    $(".grid")?.remove();
    $(".empty")?.remove();
    $(".heading").innerHTML = '<h1 role="status">Searching…</h1>';
    go("/" + app + (q ? "/search/" + encodeURIComponent(q) : ""));
  };
  if (activity) {
    if (learning?.pending) watchFeedback(app, route, learning.pending);
    return;
  }
  const visible = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.intersectionRatio >= 0.35 && !document.hidden && visible === observer) {
          visible.unobserve(entry.target);
          entry.target.dataset.seen = "yes";
          signal(app, items[entry.target.dataset.index], "$visible").catch(showError);
        }
      }
    },
    { threshold: 0.35 },
  );
  observer = visible;
  // A hidden tab can already have intersecting cards when it becomes visible.
  document.onvisibilitychange = () => {
    visible.disconnect();
    if (!document.hidden)
      main.querySelectorAll(".card:not([data-seen])").forEach((el) => visible.observe(el));
  };
  document.onvisibilitychange();
}

function detail(app, item, back, activeRoute) {
  const demo = demos[app];
  const info = item.details;
  const facts = Object.entries(info.facts)
    .map(([key, val]) => `<div><dt>${esc(key)}</dt><dd>${esc(val)}</dd></div>`)
    .join("");
  const sections = Object.entries(info)
    .filter(([, v]) => Array.isArray(v) && v.length)
    .map(([key, values]) => {
      const tag = key === "Directions" ? "ol" : "ul";
      return `<section class="${key === "Examples" ? "examples" : ""}"><h2>${esc(key)}</h2><${tag}>${values.map((v) => `<li>${esc(v)}</li>`).join("")}</${tag}></section>`;
    });
  main.innerHTML = `<article>
    <a href="#/${app}/${esc(back)}" class="back">${icon("back")} ${back.startsWith("search") ? "Search results" : back ? "Activity" : "For you"}</a>
    <div class="hero">
      <div class="art">${image(app, item)}</div>
      <div class="overview">
        <div class="source">${esc(item.labels.filter((label) => label !== item.meta).join(" · "))} <i></i> ${esc(item.meta)}</div>
        <h1>${esc(item.name)}</h1>
        ${item.subtitle && !item.labels.includes(item.subtitle) ? `<p class="subtitle">${esc(item.subtitle)}</p>` : ""}
        ${item.rating != null ? `<div class="community"><span class="stars">★</span> ${item.rating} / ${app === "restaurants" ? 2 : 5} · ${item.reviews} community ratings</div>` : ""}
        ${item.via ? `<div class="via-detail">Connected via <strong>${esc(item.via)}</strong></div>` : ""}
        <details class="score"><summary><strong>${scoreText(item.score)}</strong> Personalization score ${icon("down")}</summary>
          <p>Your match when recommended, from −100 to +100. It reflects your preferences and earlier activity. Your next picks will reflect new feedback.</p></details>
        <div id="rating"></div><small aria-live="polite" id="saved"></small>
      </div>
    </div>
    <dl>${facts}</dl>
    <div class="contents">${sections.join("")}</div>
    <p class="footnote">${app === "recipes" ? "Recipe by user " + esc(info.author) + " · " : ""}${demo.note}</p>
  </article>`;
  function rating() {
    $("#rating").innerHTML =
      `<h3>${app === "movies" ? "Your rating out of 5" : "Your rating"}</h3><div class="ratings">
      ${controls(app, item.value)}
      ${item.value != null ? '<button class="clear">Clear</button>' : ""}</div>`;
    for (const b of main.querySelectorAll(".ratings button")) {
      b.onclick = async () => {
        const value = b.value === "" ? null : Number(b.value);
        main.querySelectorAll(".ratings button").forEach((el) => (el.disabled = true));
        try {
          const result = await signal(app, item, "rate", {
            value,
            revision: item.revision + 1,
            from_history: back === "history",
          });
          if (route !== activeRoute) return;
          Object.assign(item, result);
          $("#saved").textContent = item.value == null ? "Rating cleared" : "Rating saved";
        } catch (err) {
          showError(err);
        }
        if (route === activeRoute) rating();
      };
    }
  }
  rating();
  if (back === "history") return;
  signal(app, item, "open").catch(showError);
  let seconds = 0;
  timer = setInterval(() => {
    if (!document.hidden && ++seconds === 8) {
      clearInterval(timer);
      signal(app, item, "read").catch(showError);
    }
  }, 1000);
}

async function render() {
  const active = ++route;
  observer?.disconnect();
  document.onvisibilitychange = null;
  clearInterval(timer);
  clearTimeout(feedbackTimer);
  $("#notice").textContent = "";
  const [, app, page, arg, ...rest] = location.hash.split("/");
  try {
    if (!Object.hasOwn(demos, app)) {
      header();
      document.body.className = "";
      document.title = "Simulations · Tiny Rec";
      const content = await landing();
      if (route === active) main.innerHTML = content;
      return;
    }
    const session = await api(app, "session");
    if (route !== active) return;
    document.body.className = app;
    document.title = demos[app].title + " · Tiny Rec";
    header(app, session.name);
    if (!session.name) return auth(app, page === "login");
    if (!session.choices.length || page === "preferences") return onboard(app, session);
    if (page === "item") {
      const item = await api(app, "items/" + encodeURIComponent(arg));
      if (route === active) detail(app, item, rest.join("/"), active);
      return;
    }
    const query = page === "search" ? decodeURIComponent(arg || "") : "";
    const activity = page === "history";
    const result = activity
      ? await api(app, "history")
      : await api(app, "feed", { query, request_id: crypto.randomUUID() });
    if (route === active) listing(app, result.items, query, activity, result.total, result.learning);
  } catch (err) {
    if (route === active)
      main.innerHTML = `<section class="empty"><h2>${esc(err.message)}</h2><a href="#/">All simulations</a></section>`;
  } finally {
    if (route === active) {
      window.scrollTo(0, 0);
      main.focus({ preventScroll: true });
    }
  }
}
addEventListener("hashchange", render);
render();
