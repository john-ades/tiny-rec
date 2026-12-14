// Shared screen-print illustrations. UCI has no photos, so its listings use
// a small family of facades with repeatable variations by place ID.
const repeat = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join("");
const svg = (content) => `<svg viewBox="0 0 600 300" preserveAspectRatio="xMidYMid slice"
    aria-hidden="true" xmlns="http://www.w3.org/2000/svg">${content}</svg>`;
const leaf = (x, y, angle, scale = 1, color = "#2d713b") =>
  `<g transform="translate(${x} ${y}) rotate(${angle}) scale(${scale})">
    <path fill="${color}" d="M0 0Q-43-15-5-62Q31-31 0 0"/>
    <path d="M0 0L-4-48" fill="none" stroke="#f9d975" stroke-width="1.8"/>
  </g>`;
const basil = (x, y, a, s = 1) => `<g transform="translate(${x} ${y}) rotate(${a}) scale(${s})">
    ${leaf(0, 0, -63, 0.92, "#174c36")}${leaf(0, 0, 25, 1.08)}${leaf(0, 0, 126, 0.72, "#618831")}
  </g>`;
const tomato = (x, y, s, a) => `<g transform="translate(${x} ${y}) rotate(${a}) scale(${s})">
  <ellipse cy="5" rx="33" ry="31" fill="#af3223"/>
  <ellipse cy="-2" rx="32" ry="29" fill="#f74722"/>
  <path d="M-24 5Q-30-10-14-17Q-20-7-24 5" fill="#ffae61"/>
  <path fill="#234931" d="M2-16L-14-26L1-21L4-36L7-22L22-26L10-17L17-10L6-14L0-5L1-14L-12-11Z"/>
</g>`;

export function pasta() {
  const noodles = repeat(23, (i) => {
    const d = `M${-95 + i * 3},${i % 2 ? 31 : -24} C-113 -105, ${74 - i * 3} -130,90 -28 S-22 118,-66 49 Q-110 8,-23 -49 T81 14`;
    return `<g transform="rotate(${i * 47}) scale(${1.12 - i * 0.032})">
        <path d="${d}" stroke="#bc4913" stroke-width="16"/>
        <path d="${d}" stroke="${["#ffbc34", "#f9961d", "#ffcf4a"][i % 3]}" stroke-width="11"/>
        <path d="${d}" stroke="#ffe078" stroke-width="2.8"/>
      </g>`;
  });
  return svg(`
    <rect width="600" height="300" fill="#ffb584"/>
    <g transform="rotate(-14 300 150)">
      ${repeat(14, (i) => `<path d="M${i * 60 - 90} -170v650 M-80 ${i * 60 - 150}h800" stroke="#d7401e" stroke-width="30" opacity=".29"/>`)}
    </g>
    <path fill="#d63519" d="M-20 70L140 24L220 330H-20Z"/>
    <path d="M114 32L193 326M106 34L185 326" stroke="#ffdeae" stroke-width="3"/>
    <g transform="translate(85 150) rotate(-17)">
      <path fill="#662818" opacity=".45" transform="translate(-9 8)" d="M-17-114H17V-37L6-20L12 174H-12L-6-20L-17-37Z"/>
      <path fill="#fff3ce" d="M-17-114H-13L-11-56H-7V-114H-3L-1-56H3V-114H7L9-56H13V-114H18V-46Q18-29 6-25L12 155Q12 176 0 176Q-12 176-12 155L-6-25Q-17-29-17-46Z"/>
    </g>
    <g transform="translate(304 147)">
      <circle cx="-14" cy="13" r="174" fill="#933421" opacity=".65"/>
      <circle r="174" fill="#fff4d3"/><circle r="161" fill="none" stroke="#175045" stroke-width="4"/>
      ${repeat(36, (i) => `<path d="M-3-154Q2-161 3-146Q0-140-3-154" fill="#175045" transform="rotate(${i * 10})"/>`)}
      <circle r="139" fill="#f4d798"/><circle r="131" fill="#fffced"/>
      <path fill="#e04c11" d="M-111-19Q-137-43-81-78T-6-115Q41-130 89-77T107 22Q149 81 35 107T-101 64Z"/>
      <g fill="none" stroke-linecap="round">${noodles}</g>
      ${tomato(71, 43, 0.7, 33)}${tomato(-67, -49, 0.65, 95)}${tomato(-62, 66, 0.47, -61)}
      ${basil(0, 3, -22, 1.3)}${leaf(-22, 73, 241, 0.49)}${leaf(87, -48, 21, 0.59)}
      ${repeat(57, (i) => `<rect x="${(i % 2) * 34 + 30 + ((i * 71) % 49)}" y="1" width="${i % 3 ? 4 : 12}" height="4" rx="1" fill="${i % 3 ? "#71361c" : "#fff4d3"}" transform="rotate(${i * 137})"/>`)}
    </g>
    ${tomato(518, 51, 1.18, -34)}${tomato(581, 99, 1, 35)}${tomato(595, 4, 1.14, 130)}
    ${basil(517, 251, 25, 1.45)}${leaf(502, 259, 230, 0.94)}
    <path stroke="#ffedbb" stroke-width="7" d="M88 18l19-7M541 153l13 9M573 175l17-6M131 221l7 15"/>
  `);
}

const palettes = [
  ["#ffc565", "#de4121", "#0c4940", "#83b4a2"],
  ["#f39c66", "#116460", "#233e45", "#90bec7"],
  ["#89b8aa", "#f59537", "#174b52", "#ffeac0"],
  ["#e5a5a1", "#993833", "#522b34", "#e6a95c"],
  ["#f5cd8f", "#435e89", "#1a3551", "#a0bdc7"],
  ["#e7835a", "#8c3725", "#194833", "#f6bf64"],
];

function plant(x, y, size, pot) {
  return `<g transform="translate(${x} ${y}) scale(${size})">
    ${repeat(9, (i) => leaf(0, -23, i * 17 - 65, 0.66 + ((i * 7) % 5) * 0.15, ["#456f32", "#114a3a", "#719135"][i % 3]))}
    <path fill="${pot}" d="M-24-30H24L17 4H-17Z"/><path stroke="#8b3725" stroke-width="4" d="M-23-26H23"/>
  </g>`;
}

function table(x, y, color) {
  return `<g transform="translate(${x} ${y})">
    <ellipse cx="-16" rx="72" ry="6" fill="#b65931" opacity=".5"/>
    <g fill="none" stroke="${color}" stroke-width="4" stroke-linejoin="round">
      ${[-1, 1].map((side) => `<path transform="scale(${side} 1)" d="M27 0L57-33L61-63H38L32-32L54 0M37-55H60M24-32H57"/>`).join("")}
      <path d="M0-50V-8L-19 0M0-8L19 0"/>
    </g>
    <path d="M-36-50H36" stroke="#fff5c9" stroke-width="8"/>
    <path d="M-4-54L-7-67H7L4-54" fill="#e54722"/>
    <path d="M0-67L-6-79L1-74L6-82L5-67" fill="#709331"/>
  </g>`;
}

export function storefront(id = 0) {
  const [wall, stripe, trim, glass] = palettes[id % palettes.length];
  const arch = Math.floor(id / 6) % 2 === 0;
  const entrance = id ? Math.floor(id / 12) % 3 : 1;
  return svg(`
    <rect width="600" height="300" fill="${wall}"/>
    <path fill="#a44622" opacity=".23" d="M0 0h530L297 300H0Z"/>
    <path fill="${trim}" d="M0 252H600V268H0Z"/>
    <path fill="#f8b666" d="M0 265H600V300H0Z"/>
    <path d="M0 14H600M0 33H600" stroke="#ae5835" stroke-width="3" opacity=".5"/>
    ${repeat(
      3,
      (i) => `<g transform="translate(${167 + i * 132})">
      <path fill="${trim}" d="M-57 266V147${arch ? "a57 57 0 0 1 114 0" : "v-44h114v44"}V266Z"/>
      <path fill="${glass}" d="M-47 220V151${arch ? "a47 47 0 0 1 94 0" : "v-40h94v40"}V220Z"/>
      <path fill="${trim}" d="M-47 220L47 131V220Z" opacity=".61"/>
      <path stroke="${trim}" stroke-width="7" d="M0 106V239M-51 157H51"/>
      ${
        entrance === i
          ? `<path d="M-48 253V160H48V253Z" fill="#092f2a"/><path stroke="${wall}" stroke-width="4" d="M25 197v23"/>`
          : `<path fill="#fff0b0" d="M-47 220V186L-34 202L-20 186L-5 201V220M47 220V186L34 202L20 186L5 201V220"/>`
      }
      <path stroke="${trim}" stroke-width="2" d="M-24 104v27"/><path fill="#ffdb75" d="M-38 140l11-14h6l11 14z"/>
    </g>`,
    )}
    <path fill="#542d1c" d="M95 61H516L448 128H48Z" opacity=".28"/>
    ${repeat(
      17,
      (i) => `<path d="M${108 + i * 22.5} 25h23L${79 + (i + 1) * 26} 79v10q-13 24-26 0V79Z"
        fill="${i % 2 ? "#fff4cf" : stripe}"/>`,
    )}
    <path stroke="#732b1c" stroke-width="3" opacity=".25" d="M79 80H521"/>
    ${repeat(3, (i) => (i === entrance ? "" : table(166 + i * 132, 286, trim)))}
    ${plant(68, 276, 1.32, stripe)}${plant(529, 272, 1.44, stripe)}
    <path d="M507 0H600V34Q581 27 563 51Q517 57 524 22Z" fill="#275e41"/>
    <path d="M0 0H84Q68 41 22 62L0 146Z" fill="#174e34"/>
    ${repeat(14, (i) => leaf(600 - i * 6, 6, i * 33 + 117, 0.8 + (i % 3) * 0.27, ["#648a37", "#184e34", "#387340"][i % 3]))}
    ${repeat(14, (i) => leaf(0, 8 + i * 9, i * 42 + 38, 0.87, ["#407630", "#1b513b"][i % 2]))}
    ${repeat(7, (i) => `<circle cx="${528 + ((i * 37) % 74)}" cy="${9 + ((i * 31) % 48)}" r="6" fill="#ff8d23"/>`)}
    ${plant(598, 290, 1.08, "#b84229")}${plant(-7, 293, 1.18, "#b84229")}
  `);
}
