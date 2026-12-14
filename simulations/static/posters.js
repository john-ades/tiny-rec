// Original illustrations for catalogs that have no pictures of their own.
const ink = "#202f36",
  cream = "#fff1cc",
  gold = "#ffc243",
  coral = "#f7603c";
const palettes = [
  ["#12584f", "#84c2ac", "#ffc448"],
  ["#393558", "#c6a9ea", "#f47c53"],
  ["#b03120", "#ff9461", "#ffe073"],
  ["#225a8c", "#80c5db", "#fb7943"],
  ["#814158", "#f5b1ac", "#f7d675"],
  ["#936122", "#ffcf6e", "#328474"],
];
const repeat = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
const rect = (x, y, w, h, fill, r = 0) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}"/>`;
const dot = (x, y, r, fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
const path = (d, fill) => `<path d="${d}" fill="${fill}"/>`;
const line = (d, stroke, w) =>
  `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${w}" stroke-linecap="round"/>`;
const ring = (x, y, r, stroke, w) =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="none" stroke="${stroke}" stroke-width="${w}"/>`;
const scenery = (dark, accent) =>
  dot(424, 84, 55, accent) +
  path("M0 150L138 56L310 190L480 100L600 172V300H0Z", cream) +
  path("M0 183L175 105L286 179L398 143L600 180V300H0Z", dark) +
  path("M0 219L192 150L426 196L600 149V300H0Z", ink);
const themes = {
  guides(dark, light, accent, seed) {
    return (
      rect(96, 43, 380, 232, dark, 14) +
      rect(110, 30, 380, 230, ink, 14) +
      rect(110, 30, 380, 42, cream, 12) +
      rect(110, 55, 380, 17, cream) +
      [coral, gold, "#1a9177"].map((c, i) => dot(137 + i * 23, 52, 7, c)).join("") +
      line("M152 104L177 124L152 144 M195 144H230", accent, 11) +
      repeat(3, (i) =>
        rect(150, 169 + i * 25, 130 + ((i * 89 + seed) % 160), 10, [light, cream, dark][i], 4),
      ) +
      path("M421 142L421 231L445 209L466 247L484 236L461 199L494 195Z", accent)
    );
  },
  music(dark, light, accent, seed) {
    return (
      rect(62, 32, 468, 248, dark, 20) +
      rect(74, 20, 468, 248, cream, 20) +
      rect(89, 34, 348, 218, light, 14) +
      dot(264, 144, 126, ink) +
      repeat(6, (i) => ring(264, 144, 65 + i * 10, "#53616a", 2)) +
      dot(264, 144, 55, accent) +
      dot(264, 144, 12, cream) +
      dot(264, 144, 5, ink) +
      dot(476, 82, 33, dark) +
      line("M476 82V151L393 214", ink, 14) +
      line("M476 82V151L393 214", cream, 5) +
      line("M412 201L386 221", coral, 19) +
      rect(462, 212, 48, 18, accent, 8) +
      repeat(3, (i) => dot(137 + i * 30, 221 - (seed % 16), 7, cream))
    );
  },
  cars(dark, light, accent, seed) {
    const h = 85 + (seed % 22);
    return (
      scenery(dark, gold) +
      rect(0, 216, 600, 84, dark) +
      line("M0 261H127 M172 261H284 M426 261H594", light, 5) +
      path(`M83 201L109 143L158 140L212 ${h}L348 ${h}L434 148L505 162L526 206L494 217H97Z`, accent) +
      path(`M186 141L222 ${h + 10}H276V141ZM291 ${h + 10}H343L409 143H291Z`, ink) +
      line("M93 189H514", cream, 5) +
      rect(70, 198, 55, 13, cream, 4) +
      rect(469, 198, 65, 13, cream, 4) +
      [167, 431]
        .map((x) => dot(x, 210, 37, ink) + dot(x, 210, 23, cream) + dot(x, 210, 14, dark))
        .join("") +
      rect(310, 156, 22, 5, ink, 2) +
      rect(480, 165, 28, 13, cream, 5)
    );
  },
  art(dark, light, accent) {
    return (
      repeat(15, (i) => rect(i * 44, 0, 9, 300, dark)) +
      rect(122, 30, 338, 263, ink) +
      rect(135, 15, 338, 263, gold) +
      rect(149, 29, 310, 235, "#9d4c25") +
      rect(155, 35, 298, 223, cream) +
      `<g transform="translate(176 53) scale(.43 .61)">${rect(0, 0, 600, 300, "#f99569") + scenery("#368578", cream)}</g>` +
      dot(189, 43, 5, cream)
    );
  },
  boutique(dark, light, accent) {
    return [dark, cream, accent]
      .map((c, i) => {
        const y = [-12, 20, 1][i];
        return `<g transform="translate(${70 + i * 146} ${y})">${line("M44 118V76a39 39 0 0 1 78 0v42", ink, 9)}
        ${path("M15 97H156L173 252H0Z", c)}${path("M156 97L190 234L173 252Z", ink)}
        ${ring(85, 169, 29, i === 1 ? coral : cream, 12)}${dot(85, 169, 8, i === 1 ? coral : cream)}</g>`;
      })
      .join("");
  },
  careers(dark, light, accent) {
    return (
      repeat(8, (i) => line(`M0 ${i * 46}L600 ${i * 46 - 130}`, cream, 4)) +
      line("M236 90V44Q236 33 251 33H347Q362 33 362 44V90", ink, 19) +
      rect(117, 92, 359, 189, ink, 20) +
      rect(126, 80, 359, 189, dark, 20) +
      rect(126, 71, 359, 100, accent, 20) +
      rect(166, 71, 24, 198, ink) +
      rect(421, 71, 24, 198, ink) +
      rect(275, 146, 61, 43, gold, 6) +
      dot(305, 162, 7, ink) +
      rect(302, 164, 6, 14, ink)
    );
  },
  web(dark, light, accent) {
    return (
      rect(88, 46, 372, 243, dark, 9) +
      rect(121, 19, 372, 245, ink, 9) +
      rect(129, 28, 356, 226, cream) +
      rect(129, 28, 356, 34, dark) +
      repeat(3, (i) => rect(408 + i * 25, 36, 16, 16, cream)) +
      dot(292, 155, 84, light) +
      ring(292, 155, 84, dark, 6) +
      `<ellipse cx="292" cy="155" rx="40" ry="84" fill="none" stroke="${dark}" stroke-width="6"/>` +
      line("M292 72V239M220 114H364M220 196H364M208 155H376", dark, 6) +
      path("M341 146L372 245L395 212L438 258L456 239L412 195L455 180Z", ink) +
      path("M356 160L377 224L393 200L438 246L444 239L396 192L427 182Z", accent)
    );
  },
  retail(dark, light, accent) {
    return (
      rect(0, 230, 600, 70, dark) +
      rect(100, 254, 380, 16, ink, 8) +
      path("M135 97L306 32L469 97L298 155Z", cream) +
      path("M135 97L298 155V275L135 217Z", accent) +
      path("M298 155L469 97V217L298 275Z", "#b85a32") +
      path("M195 74L254 52L420 113V172L361 192V134Z", dark) +
      path("M167 137L251 167V224L167 194Z", cream) +
      line("M179 157L237 178M179 172L210 183", ink, 5)
    );
  },
  movies(dark, light, accent) {
    return (
      rect(146, 95, 310, 174, ink, 9) +
      `<g transform="rotate(-13 146 102)">${rect(146, 66, 310, 39, ink)}${repeat(6, (i) => path(`M${157 + i * 50} 66h25l20 39h-25Z`, cream))}</g>` +
      rect(146, 102, 310, 38, cream) +
      repeat(6, (i) => path(`M${178 + i * 50} 102h25l-20 38h-25Z`, ink)) +
      line("M171 184H430M171 222H430M253 184V253M355 184V253", cream, 3) +
      path("M300 149L316 184L356 189L327 213L334 252L300 233L265 252L273 213L243 189L284 184Z", accent)
    );
  },
  news(dark, light, accent) {
    return (
      rect(135, 37, 340, 244, dark) +
      rect(117, 22, 340, 244, cream) +
      rect(137, 43, 300, 32, ink) +
      rect(137, 92, 148, 114, accent) +
      repeat(7, (i) => rect(300, 92 + i * 17, 137, 7, dark)) +
      rect(137, 219, 300, 8, ink) +
      rect(137, 238, 300, 8, ink)
    );
  },
};

export function poster(app, id = "") {
  const seed = Array.from(id).reduce((v, c) => (v * 31 + c.charCodeAt(0)) >>> 0, 0);
  const [dark, light, accent] =
    palettes[id ? seed % 6 : [0, 1, 2, 3, 4, 5, 3, 0, 1, 2][Object.keys(themes).indexOf(app)]];
  return `<svg viewBox="0 0 600 300" preserveAspectRatio="xMidYMid slice" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
    ${rect(0, 0, 600, 300, light)}${dot(0, 0, 175, dark)}${dot(613, 299, 148, dark)}
    ${themes[app](dark, light, accent, seed)}
  </svg>`;
}
