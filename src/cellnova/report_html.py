"""Research dashboard. The page is self-contained so the evidence file opens offline."""

from __future__ import annotations

import json


def render_dashboard(report: dict) -> str:
    payload = json.dumps(report, ensure_ascii=False).replace("<", "\\u003c")
    return _PAGE.replace("__REPORT_JSON__", payload)


_PAGE = """<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CellNova Adaptive — اعتبارسنجی TRL</title>
<style>
  :root {
    --paper: #f4f0e6;
    --ink: #1c2826;
    --muted: #5c675f;
    --line: #ddd4c4;
    --teal: #0f5f5a;
    --teal-soft: #e5f1ef;
    --clay: #8d3b32;
    --clay-soft: #f8ebe6;
    --good: #1d6b45;
    --card: #fffdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Segoe UI", Tahoma, sans-serif;
    line-height: 1.55;
  }
  header, main { width: min(1120px, calc(100% - 32px)); margin: 0 auto; }
  header { padding: 28px 0 8px; }
  .kicker { color: var(--teal); font-weight: 650; letter-spacing: 0.02em; }
  h1 { font-size: 1.8rem; line-height: 1.35; margin: 6px 0; }
  h2 { font-size: 1.15rem; margin: 0 0 12px; }
  .lede { max-width: 68ch; color: var(--muted); }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .chip, .scenario, .pass, .fail {
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 0.86rem;
  }
  .chip { background: var(--teal); color: white; }
  .chip.alt { background: transparent; color: var(--ink); border: 1px solid var(--line); }
  .banner {
    background: var(--clay-soft);
    border: 1px solid #e4c7c0;
    color: #6d2e28;
    border-radius: 12px;
    padding: 12px 14px;
    margin: 16px 0;
  }
  section {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 16px;
    margin: 14px 0;
  }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
  .sub, .criterion, .hero-card {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 10px 12px;
    background: #fff;
  }
  .sub span, .muted { color: var(--muted); font-size: 0.84rem; }
  .scenario {
    background: white;
    border: 1px solid var(--line);
    cursor: pointer;
    font: inherit;
  }
  .scenario[aria-pressed="true"] { background: var(--teal); color: white; border-color: var(--teal); }
  table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
  th, td { padding: 8px 6px; border-bottom: 1px solid var(--line); text-align: right; vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  tr.selected { background: var(--teal-soft); }
  tr[data-method] { cursor: pointer; }
  .num { direction: ltr; unicode-bidi: isolate; display: inline-block; font-variant-numeric: tabular-nums; }
  .pass { background: #e5f5ec; color: var(--good); }
  .fail { background: var(--clay-soft); color: var(--clay); }
  .hero { display: grid; grid-template-columns: 1.4fr 1fr 1fr; gap: 10px; }
  .hero strong { display: block; font-size: 1.45rem; }
  svg { width: 100%; height: auto; }
  .split { display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 12px; }
  ol { margin: 0; padding-right: 18px; }
  .note { color: var(--muted); font-size: 0.88rem; }
  button:focus-visible, tr:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
  @media (max-width: 860px) {
    .grid, .hero, .split { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <div class="kicker">پتروپالاتوس · CellNova Adaptive</div>
  <h1>کالیبراسیون تطبیقی پاسخ دارویی با تفکیک رانش فنی و زیستی</h1>
  <p class="lede" id="trl-label"></p>
  <div class="row" id="meta"></div>
</header>
<main>
  <div class="banner" id="boundary"></div>
  <section>
    <h2>هشت زیرسیستم نان‌بورد</h2>
    <div class="grid" id="subsystems"></div>
  </section>
  <section>
    <h2>معیارهای از پیش ثبت‌شده</h2>
    <div class="grid" id="criteria"></div>
  </section>
  <section>
    <div class="row" id="scenarios" role="tablist"></div>
    <p id="question"></p>
    <p class="note" id="flow"></p>
    <div class="hero" id="hero"></div>
  </section>
  <section>
    <h2>مقایسه روی برچسب‌های مهرشده</h2>
    <p class="note">RMSE و اریبی روی پیش‌بینی داخلی همهٔ سلول‌هاست تا خودداریِ درگاه به‌اشتباه به‌عنوان دقت حساب نشود. پذیرش سلول، سهمی است که محصول واقعاً منتشر می‌کند. نماینده‌ها درگاه ندارند و همهٔ سلول‌ها را منتشر می‌کنند.</p>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>روش</th><th>RMSE</th><th>اریبی</th><th>اسپیرمن</th><th>AUROC</th><th>پوشش ۹۰٪</th><th>بازیابی شیفت</th><th>پذیرش سلول</th>
          </tr>
        </thead>
        <tbody id="methods"></tbody>
      </table>
    </div>
    <div class="split" style="margin-top:14px">
      <div>
        <h2>RMSE اجباری</h2>
        <svg id="rmse-chart" viewBox="0 0 640 220" role="img"></svg>
      </div>
      <div>
        <h2>قدرمطلق اریبی</h2>
        <svg id="bias-chart" viewBox="0 0 640 220" role="img"></svg>
      </div>
    </div>
  </section>
  <section class="split">
    <div>
      <h2>درگاه پذیرش — دانهٔ نمونه</h2>
      <div id="gate"></div>
      <h2 style="margin-top:16px">ترتیب اجرا</h2>
      <ol id="steps"></ol>
    </div>
    <div>
      <h2>تابع هدف بلوکی</h2>
      <div id="objective"></div>
      <p class="note" id="proxy"></p>
    </div>
  </section>
  <section>
    <h2>مرز این سطح از بلوغ</h2>
    <p>این اجرا، نان‌بورد یکپارچه را در یک محیط مرتبطِ شبیه‌سازی‌شده می‌سنجد: چهار سناریوی آینده‌نگر با منشأ آزمایشگاهی، شیفت فنی، تغییر زیستی، زیرجمعیت ناآشنا و پلتفرم خارج از پوشش. برچسب پاسخِ کوهورت ارزیابی تا بعد از پیش‌بینی مهر می‌ماند.</p>
    <p>دادهٔ بایگانی‌شدهٔ بیمار یا ارگانوئید واقعی هنوز وارد نشده است. آن سنجش، دروازهٔ بلوغ بعدی است. این صفحه توصیهٔ درمانی صادر نمی‌کند.</p>
  </section>
</main>
<script>
const REPORT = __REPORT_JSON__;
const state = { scenario: REPORT.scenarios[0].id, method: "camlc" };

function num(value, digits=3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toFixed(digits);
}
function esc(value) {
  return String(value).replace(/[&<>]/g, ch => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;" }[ch]));
}

document.getElementById("trl-label").textContent = REPORT.trl_label_fa;
document.getElementById("boundary").textContent = REPORT.boundary_fa;
document.getElementById("proxy").textContent = REPORT.proxy_note_fa;
document.getElementById("meta").innerHTML = [
  `<span class="chip">${esc(REPORT.trl_claim === "5" ? "معیارها پاس شدند" : "معیارها ناقص‌اند")}</span>`,
  `<span class="chip alt">${esc(REPORT.criteria_passed)} / ${esc(REPORT.criteria_total)} معیار</span>`,
  `<span class="chip alt">دانه‌ها: ${esc(REPORT.seeds.join("، "))}</span>`,
  `<span class="chip alt">${esc(REPORT.generated_at)}</span>`
].join("");

document.getElementById("subsystems").innerHTML = REPORT.subsystems.map(item =>
  `<article class="sub"><strong>${esc(item.id)}. ${esc(item.name_fa)}</strong><span>${esc(item.name)}</span></article>`
).join("");

document.getElementById("criteria").innerHTML = REPORT.criteria.map(item =>
  `<article class="criterion"><span class="${item.passed ? "pass" : "fail"}">${item.passed ? "پاس" : "رد"} · ${esc(item.id)}</span>
   <p>${esc(item.statement)}</p>
   <span class="num">مقدار ${num(item.value)} · آستانه ${esc(Array.isArray(item.threshold) ? item.threshold.join(" تا ") : item.threshold)}</span></article>`
).join("");

const switcher = document.getElementById("scenarios");
REPORT.scenarios.forEach(scenario => {
  const button = document.createElement("button");
  button.className = "scenario";
  button.type = "button";
  button.textContent = scenario.id + " — " + scenario.title_fa;
  button.setAttribute("aria-pressed", String(scenario.id === state.scenario));
  button.addEventListener("click", () => {
    state.scenario = scenario.id;
    state.method = "camlc";
    draw();
  });
  switcher.appendChild(button);
});

function current() {
  return REPORT.scenarios.find(item => item.id === state.scenario);
}

function bars(svg, key, absolute) {
  const scenario = current();
  const rows = REPORT.methods.map(meta => scenario.methods[meta.id]);
  const values = rows.map(row => {
    const raw = row[key];
    if (raw === null || raw === undefined) return 0;
    return absolute ? Math.abs(raw) : raw;
  });
  const max = Math.max(...values, 1e-6);
  const width = 640, height = 220, left = 150, barH = 26;
  const parts = rows.map((row, index) => {
    const y = 16 + index * 34;
    const w = (values[index] / max) * (width - left - 70);
    const fill = row.id === "camlc" ? "#0f5f5a" : "#c3b8a4";
    return `<text x="140" y="${y + 17}" text-anchor="end" font-size="13" fill="#1c2826">${esc(row.label_fa)}</text>
      <rect x="${left}" y="${y}" width="${w.toFixed(1)}" height="${barH}" rx="6" fill="${fill}"></rect>
      <text x="${left + w + 8}" y="${y + 17}" font-size="12" fill="#5c675f">${num(absolute ? values[index] : row[key])}</text>`;
  });
  svg.innerHTML = parts.join("");
}

function draw() {
  const scenario = current();
  document.querySelectorAll(".scenario").forEach(button => {
    button.setAttribute("aria-pressed", String(button.textContent.startsWith(scenario.id)));
  });
  document.getElementById("question").textContent = scenario.question_fa;
  document.getElementById("flow").textContent = scenario.source_fa + "  ←  " + scenario.target_fa + "  ·  " + scenario.goal_fa;
  const camlc = scenario.methods.camlc;
  const abstain = (camlc.cohort_accept_rate || 0) === 0;
  const novelLine = camlc.novel_abstain_mean == null
    ? `انتشار سلول ${num(camlc.cell_accept_rate_mean, 2)}`
    : `خودداری ناآشنا ${num(camlc.novel_abstain_mean, 2)} · آشنا ${num(camlc.known_abstain_mean, 2)} · RMSE آشنا ${num(camlc.rmse_known_mean)}`;
  document.getElementById("hero").innerHTML = abstain
    ? `<article class="hero-card"><span>خروجی محصول</span><strong>خودداری از پیش‌بینی</strong><span>هیچ دانه‌ای پیش‌بینی معتبر منتشر نکرد.</span></article>
       <article class="hero-card"><span>نرخ انتشار کوهورت</span><strong class="num">${num(camlc.cohort_accept_rate, 2)}</strong></article>
       <article class="hero-card"><span>RMSE داخلی، منتشرنشده</span><strong class="num">${num(camlc.rmse_mean)}</strong><span>فقط برای ممیزی درگاه</span></article>`
    : `<article class="hero-card"><span>RMSE اجباری CAMLC</span><strong class="num">${num(camlc.rmse_mean)}</strong><span>± ${num(camlc.rmse_std)} · RMSE آشنا ${num(camlc.rmse_known_mean)}</span></article>
       <article class="hero-card"><span>اریبی</span><strong class="num">${num(camlc.bias_mean)}</strong><span>منفی یعنی مقاومت دست‌کم گرفته شده</span></article>
       <article class="hero-card"><span>پوشش بازه</span><strong class="num">${num(camlc.coverage_mean, 2)}</strong><span>${novelLine}</span></article>`;

  document.getElementById("methods").innerHTML = REPORT.methods.map(meta => {
    const row = scenario.methods[meta.id];
    const release = meta.id === "camlc" ? num(row.cell_accept_rate_mean, 2) : num(1, 2);
    return `<tr data-method="${esc(meta.id)}" class="${meta.id === state.method ? "selected" : ""}">
      <td><strong>${esc(row.label_fa)}</strong><div class="note">${esc(row.family_fa)}</div></td>
      <td class="num">${num(row.rmse_mean)}</td>
      <td class="num">${num(row.bias_mean)}</td>
      <td class="num">${num(row.spearman_mean)}</td>
      <td class="num">${num(row.auroc_mean)}</td>
      <td class="num">${num(row.coverage_mean, 2)}</td>
      <td class="num">${num(row.shift_recovery_mean)}</td>
      <td class="num">${release}</td>
    </tr>`;
  }).join("");
  document.querySelectorAll("#methods tr").forEach(tr => {
    tr.addEventListener("click", () => {
      state.method = tr.dataset.method;
      draw();
    });
  });
  bars(document.getElementById("rmse-chart"), "rmse_mean", false);
  bars(document.getElementById("bias-chart"), "bias_mean", true);

  const example = scenario.example;
  const reasons = example.reasons.length ? example.reasons.map(esc).join("<br>") : "مانعی برای انتشار کوهورت ثبت نشد.";
  const diag = Object.entries(example.diagnostics).map(([key, value]) =>
    `<div><span class="muted">${esc(key)}</span> <span class="num">${num(value)}</span></div>`
  ).join("");
  const seedStrip = scenario.per_seed.map(item =>
    `<span class="chip alt">دانه ${esc(item.seed)}: ${esc(item.n_released)}/${esc(item.n_eval)}</span>`
  ).join(" ");
  document.getElementById("gate").innerHTML = `<p>${reasons}</p><p class="note">دانهٔ نمونه ${esc(example.seed)} · آفست مقصد <span class="num">${num(example.destination_offset)}</span></p><div class="row">${seedStrip}</div>${diag}`;
  document.getElementById("steps").innerHTML = example.execution_log.map(step => `<li>${esc(step)}</li>`).join("");
  document.getElementById("objective").innerHTML = Object.entries(example.objective).map(([key, value]) =>
    `<div class="sub"><strong>${esc(key)}</strong><div class="num">${num(value, 1)}</div></div>`
  ).join("");
}
draw();
</script>
</body>
</html>
"""
