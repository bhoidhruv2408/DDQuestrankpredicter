/* DDCET College Predictor AI — script.js */

document.addEventListener('DOMContentLoaded', () => {

  // ── Marks slider / input sync ─────────────────────────────────────────
  const slider  = document.getElementById('marksSlider');
  const input   = document.getElementById('marksInput');
  const display = document.getElementById('marksDisplay');

  if (slider && input && display) {
    function syncMarks(val) {
      const n = parseFloat(val) || 0;
      if (input.value !== String(n)) input.value = n;
      if (slider.value !== String(n)) slider.value = n;
      display.textContent = n.toFixed(1);

      // Update range-slider gradient
      const pct = (n / 200) * 100;
      slider.style.background =
        `linear-gradient(to right, #6366f1 ${pct}%, rgba(255,255,255,.08) ${pct}%)`;
    }

    slider.addEventListener('input', () => syncMarks(slider.value));
    input.addEventListener('input', () => {
      let v = parseFloat(input.value);
      if (isNaN(v)) v = 0;
      v = Math.min(200, Math.max(0, v));
      syncMarks(v);
    });

    // Init
    syncMarks(slider.value);
  }

  // ── Form submit loader ─────────────────────────────────────────────────
  const form     = document.querySelector('.predict-form');
  const btnText  = document.querySelector('.btn-text');
  const btnLoad  = document.querySelector('.btn-loader');
  const btnArrow = document.querySelector('.btn-arrow');

  if (form) {
    form.addEventListener('submit', () => {
      if (btnText)  btnText.classList.add('hidden');
      if (btnLoad)  btnLoad.classList.remove('hidden');
      if (btnArrow) btnArrow.classList.add('hidden');
    });
  }

  // ── Animate cards on scroll (result page) ─────────────────────────────
  const cards = document.querySelectorAll('.college-card, .feature-card');
  if ('IntersectionObserver' in window && cards.length) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((e, i) => {
        if (e.isIntersecting) {
          e.target.style.animationDelay = `${i * 0.04}s`;
          e.target.classList.add('fade-in');
          observer.unobserve(e.target);
        }
      });
    }, { threshold: 0.1 });

    cards.forEach(c => observer.observe(c));
  }

});
